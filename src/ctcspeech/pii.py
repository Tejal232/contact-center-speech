"""PII detection and redaction applied *before* anything is persisted.

Three rules that shape this module:

* Redaction runs on the turn, not on the stored row: once a phone number is in
  Postgres it is already a finding. `Sink.write` only ever receives
  already-redacted turns, and `fail_closed` drops the turn instead of storing an
  unchecked one when the detector raises.
* Text redaction alone is not enough for a speech product. The original recording
  keeps the digits, so `mask_audio_frames` blanks the same time span in the
  waveform and the masked audio is what gets stored.
* Callers *speak* their identifiers ("four one five nine..."). `spoken_number_runs`
  collapses those runs, classifies the resulting digit string, and reports the hit
  against the **original** character span so offsets never drift.

`NAME` has the worst precision/recall trade-off of the set; the vocative detector
is a recall-oriented tripwire for the review queue, and real name redaction waits
for Presidio/spaCy NER (`use_presidio=true`).
"""

from __future__ import annotations

import math
import re
from array import array
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from ctcspeech.types import Redaction, Turn, Word

PHONE = re.compile(r"(?<![\dA-Za-z])(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3}[\s.-]?\d{3,4}(?![\dA-Za-z])")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<![\dA-Za-z])(?:\d[ -]?){15,19}(?![\dA-Za-z])")
NATIONAL_ID = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}(?!\d)")
SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}[A-Z0-9]{11,30}(?![A-Za-z0-9])")
ADDRESS = re.compile(
    r"\b\d{1,6}[A-Za-z]?\s+[A-Za-z][A-Za-z0-9.'-]*\s+"
    r"(?:street|st|avenue|ave|road|rd|lane|ln|blvd|drive|dr|court|ct)\b"
    r"(?:\s+(?:apt|apartment|unit|floor)\s+[A-Za-z0-9-]+)?",
    re.IGNORECASE,
)
VOCATIVE = re.compile(
    r"(?:hey|thanks|thank you|ok|okay|yes|no|sir|ma'am|miss|doctor),?\s+([A-Za-z][a-z]{2,15})\b",
    re.IGNORECASE,
)
DATE_LIKE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
MONEY_LIKE = re.compile(r"^\d{1,3}(?:[ ,]\d{3})+\.\d{2}$")

_DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "oh": "0", "nought": "0", "double": "DUP", "doublet": "DUP",
}


@dataclass(frozen=True, slots=True)
class Detection:
    category: str
    start: int
    end: int
    text: str
    confidence: float = 0.9


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _collapse(run: Sequence[str]) -> str:
    digits: list[str] = []
    idx = 0
    while idx < len(run):
        mapped = _DIGIT_WORDS[run[idx]]
        if mapped == "DUP":
            if idx + 1 < len(run) and run[idx + 1] in _DIGIT_WORDS:
                again = _DIGIT_WORDS[run[idx + 1]]
                if again != "DUP":
                    digits.extend([again, again])
                    idx += 2
                    continue
            idx += 1
            continue
        digits.append(mapped)
        idx += 1
    return "".join(digits)


def spoken_runs(text: str) -> list[tuple[int, int, str]]:
    """All maximal runs of spoken-digit tokens: (orig_start, orig_end, digits)."""
    out: list[tuple[int, int, str]] = []
    run: list[tuple[int, int, str]] = []

    def flush() -> None:
        if run:
            out.append((run[0][0], run[-1][1], _collapse([k for _, _, k in run])))
            run.clear()

    for m in re.finditer(r"\S+", text):
        key = re.sub(r"[^a-z]", "", m.group(0).casefold())
        if key in _DIGIT_WORDS:
            run.append((m.start(), m.end(), key))
        else:
            flush()
    flush()
    return out


def spoken_digits_to_text(text: str, *, min_run: int = 6) -> str:
    """Spelled-out digit runs of `min_run`+ tokens become digits, in place.

    Short runs ("one of the") are left alone, which is why the default is 6 and
    not 2: precision matters more than coverage for the number patterns.
    """
    pieces: list[str] = []
    cursor = 0
    for start, end, digits in spoken_runs(text):
        token_count = len(text[start:end].split())
        if token_count < min_run:
            continue
        pieces.append(text[cursor:start])
        pieces.append(digits)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _classify_digits(value: str) -> str | None:
    digits = re.sub(r"\D", "", value)
    if DATE_LIKE.match(value.strip()) or MONEY_LIKE.match(value.strip()):
        return None
    if len(digits) in (15, 16) and luhn_ok(digits):
        return "CREDIT_CARD"
    if len(digits) in (10, 12) and not re.search(r"[()]", value):
        # 12 = Aadhaar-sized, 10 = Indian mobile / US number when unpunctuated.
        return "NATIONAL_ID" if len(digits) == 12 else "PHONE_NUMBER"
    if 7 <= len(digits) <= 15:
        return "PHONE_NUMBER"
    return None


def iban_ok(value: str) -> bool:
    """ISO 13616 mod-97 check: moves the country prefix to the end and requires
    remainder 1. Without it every uppercase reference code looks like an IBAN."""
    s = value.replace(" ", "").upper()
    if not (15 <= len(s) <= 34) or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    moved = s[4:] + s[:4]
    digits = "".join(str(ord(c) - 55) if c.isalpha() else c for c in moved)
    return int(digits) % 97 == 1


def detect(text: str, categories: Sequence[str] = ()) -> list[Detection]:
    """Regex + spoken-number detectors. `categories` empty means all of them."""
    wanted = set(categories) or {
        "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD", "NATIONAL_ID", "IBAN", "ADDRESS"
    }
    found: list[Detection] = []

    def add(cat: str, pattern: re.Pattern[str], *, validate=None) -> None:
        if cat not in wanted:
            return
        for m in pattern.finditer(text):
            value = m.group(0)
            if validate is not None and not validate(value):
                continue
            found.append(Detection(cat, m.start(), m.end(), value))

    add("EMAIL_ADDRESS", EMAIL)
    add("IBAN", IBAN, validate=iban_ok)
    add("NATIONAL_ID", SSN)
    add("ADDRESS", ADDRESS)
    add("CREDIT_CARD", CARD, validate=lambda v: len(re.sub(r"\D", "", v)) in (15, 16)
        and luhn_ok(re.sub(r"\D", "", v)))
    add("NATIONAL_ID", NATIONAL_ID, validate=lambda v: len(re.sub(r"\D", "", v)) == 12)

    # punctuated phone numbers (the plain-digit case is covered by the runs below)
    if "PHONE_NUMBER" in wanted:
        seen = {(d.start, d.end) for d in found}
        for m in PHONE.finditer(text):
            if any(m.start() >= s and m.end() <= e for s, e in seen):
                continue
            category = _classify_digits(m.group(0))
            if category == "PHONE_NUMBER":
                found.append(Detection("PHONE_NUMBER", m.start(), m.end(), m.group(0)))

    # spoken digit runs, reported against the original offsets
    for start, end, digits in spoken_runs(text):
        if len(digits) < 7:
            continue
        category = _classify_digits(digits)
        if category is None or category not in wanted:
            continue
        found.append(Detection(category, start, end, text[start:end], 0.85))
    return _drop_nested(found)


def _drop_nested(dets: Sequence[Detection]) -> list[Detection]:
    """Keep the widest span when categories overlap (a card is not an Aadhaar)."""
    ordered = sorted(dets, key=lambda d: (d.start, -(d.end - d.start), d.category))
    kept: list[Detection] = []
    for det in ordered:
        if any(det.start >= k.start and det.end <= k.end for k in kept):
            continue
        kept.append(det)
    return sorted(kept, key=lambda d: d.start)


def _word_indexes(words: Sequence[Word], start: int, end: int) -> tuple[int, ...]:
    """Which ASR tokens cover a character offset range (for audio masking)."""
    hits: list[int] = []
    cursor = 0
    for i, word in enumerate(words):
        lo, hi = cursor, cursor + len(word.text)
        if hi > start and lo < end:
            hits.append(i)
        cursor = hi + 1
    return tuple(hits)


def redact_turn(turn: Turn, categories: Sequence[str] = (),
                replacement: str = "<{category}>") -> tuple[Turn, tuple[Redaction, ...]]:
    """Return a turn safe to persist plus the audit trail of what was hidden."""
    dets = detect(turn.text, categories)
    redactions: list[Redaction] = []
    text = turn.text
    shift = 0
    covered: set[int] = set()
    tokens: list[tuple[int, Word]] = []
    for det in dets:
        token = replacement.format(category=det.category)
        s, e = det.start + shift, det.end + shift
        text = text[:s] + token + text[e:]
        shift += len(token) - (det.end - det.start)
        hits = _word_indexes(turn.words, det.start, det.end)
        redactions.append(Redaction(
            category=det.category,
            text_start=det.start,
            text_end=det.end,
            replacement=token,
            word_indexes=hits,
            detector="regex",
            confidence=det.confidence,
        ))
        if hits and hits[0] not in covered:
            first = turn.words[hits[0]]
            tokens.append((first.span.start, Word(first.span, token)))
        covered.update(hits)
    if covered:
        # word timings are persisted for the audio-masking path, so they must be
        # scrubbed too; otherwise the raw value survives inside the turn.
        kept = [w for i, w in enumerate(turn.words) if i not in covered]
        kept.sort(key=lambda w: w.span.start)
        for _, word in sorted(tokens, key=lambda t: t[0]):
            kept.insert(bisect_left([w.span.start for w in kept], word.span.start), word)
        return turn.with_text(text, kept), tuple(redactions)
    return turn.with_text(text), tuple(redactions)


def mask_audio_frames(pcm: bytes, sample_rate: int, spans: Sequence[tuple[float, float]],
                      *, mode: str = "silence") -> bytes:
    """Blank the waveform where the value was spoken.

    `silence` is safest for compliance; `beep` keeps the removal audible so an
    auditor can see something was redacted, with a 5 ms ramp to avoid a click.
    """
    if mode not in {"silence", "beep"}:
        raise ValueError(f"unknown mask mode {mode!r}")
    samples = array("h", pcm)
    fade = max(1, int(0.005 * sample_rate))
    for start, end in spans:
        lo = max(0, int(start * sample_rate))
        hi = min(len(samples), int(end * sample_rate))
        for i in range(lo, hi):
            if mode == "silence":
                samples[i] = 0
                continue
            t = (i - lo) / sample_rate
            ramp = min(1.0, (i - lo) / fade, (hi - i) / fade)
            samples[i] = int(3000 * ramp * math.sin(2 * math.pi * 350 * t))
    return samples.tobytes()


def vocative_names(text: str) -> list[Detection]:
    """Cheap recall-oriented name tripwire (second-person address only)."""
    return [Detection("NAME", m.start(1), m.end(1), m.group(1), 0.4)
            for m in VOCATIVE.finditer(text)]


def presidio_detect(text: str) -> list[Detection]:
    """Optional NER-backed detector (Names, Addresses). Needs `make install-extra`."""
    try:
        from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional extra
        raise NotImplementedError(
            "presidio-analyzer is not installed; run `make install-extra` (it pulls "
            "spaCy) or keep use_presidio=false. NAME redaction then falls back to "
            "vocative_names(), which is recall-only."
        ) from exc
    engine = AnalyzerEngine()  # pragma: no cover - requires spaCy model download
    results = engine.analyze(text=text, languages=["en"])
    return [Detection(r.entity_type, r.start, r.end, text[r.start:r.end], r.score)
            for r in results]
