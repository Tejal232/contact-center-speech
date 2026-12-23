"""Per-stage evaluation metrics, pure Python/NumPy, no model weights needed.

Why these three and not one end-to-end number: a speaker-attributed transcript
can be wrong for three independent reasons (missed speech, wrong words, wrong
label) and a single blended score hides which stage to fix.

* DER  - pyannote-style frame counting, (missed + false alarm + confusion) / ref
         speech time, with an optional exclusion collar around reference
         boundaries. Overlapping frames are matched greedily per frame.
* WER / CER - Levenshtein over normalised token/character streams.
* cpWER - speaker-attributed WER (recommended by the Earnings-22 / SC-PWS
          literature) which is what actually decides whether an agent sees the
          right words next to the right person.
* factuality - deterministic number/keyword faithfulness proxy for summary
          hallucination; complements (does not replace) SummaC/QAGEval-style
          model-based scoring in docs/evaluation-plan.md.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations

from ctcspeech.types import Segment, TimeRange

_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine",
}
_TEENS = {
    "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen",
    "15": "fifteen", "16": "sixteen", "17": "seventeen", "18": "eighteen",
    "19": "nineteen",
}
_TENS = {
    "2": "twenty", "3": "thirty", "4": "forty", "5": "fifty", "6": "sixty",
    "7": "seventy", "8": "eighty", "9": "ninety",
}
_SCALES = {100: "hundred", 1000: "thousand", 1_000_000: "million",
           1_000_000_000: "billion"}


def _small(n: int) -> str | None:
    if n < 10:
        return _DIGITS[str(n)]
    if n < 20:
        return _TEENS[str(n)]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[str(tens)] + (f" {_small(ones)}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_small(hundreds)} hundred" + (f" {_small(rest)}" if rest else "")
    return None


def _spell(rest: int) -> str:
    direct = _small(rest)
    if direct is not None:
        return direct
    for scale in (1_000_000, 1_000):
        if rest >= scale:
            head, tail = divmod(rest, scale)
            head_str = _small(head) or str(head)
            return head_str + " " + _SCALES[scale] + (f" {_spell(tail)}" if tail else "")
    return str(rest)


def expand_number(token: str) -> str:
    """Spelled-out form for plain integers below one trillion, else unchanged.

    ASR emits "3,400" while human transcripts often write "three thousand four
    hundred"; without this, WER punishes a correct hypothesis (and a correct
    summary looks unfaithful for the same reason).
    """
    raw = token.replace(",", "")
    if not raw.isdigit():
        return token
    value = int(raw)
    if value >= 1_000_000_000_000:
        return token
    for scale in (1_000_000_000, 1_000_000, 1_000):
        if value >= scale:
            head, rest = divmod(value, scale)
            if head >= 1000:
                return token
            return f"{_small(head)} {_SCALES[scale]}" + (f" {_spell(rest)}" if rest else "")
    return _small(value) or token


_WORD_PUNCT = re.compile(r"[^\w' ]+", flags=re.UNICODE)


def normalize(text: str, *, spelled_numbers: bool = True, fillers: tuple[str, ...] = ()) -> str:
    """Casefold, strip punctuation, drop disfluencies, unify unicode."""
    out = unicodedata.normalize("NFKC", text).casefold()
    out = _WORD_PUNCT.sub(" ", out)
    tokens = [t for t in out.split() if t and t not in fillers]
    if spelled_numbers:
        tokens = [expand_number(t) for t in tokens]
    return " ".join(tokens)


def tokenize(text: str, *, level: str = "word", **kw: object) -> list[str]:
    norm = normalize(text, **kw)  # type: ignore[arg-type]
    if level == "char":
        return list(norm.replace(" ", ""))
    if level not in {"word", "w"}:
        raise ValueError(f"unknown token level {level!r}")
    return norm.split()


@dataclass(frozen=True, slots=True)
class EditOps:
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def edit_ops(reference: Sequence[str], hypothesis: Sequence[str]) -> EditOps:
    """Classic Levenshtein DP with traceback, O(nm) time and rows."""
    n, m = len(reference), len(hypothesis)
    prev = list(range(m + 1))
    back: list[list[tuple[int, int, str]]] = []
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        row: list[tuple[int, int, str]] = []
        for j in range(1, m + 1):
            diag = prev[j - 1] + (0 if reference[i - 1] == hypothesis[j - 1] else 1)
            up = prev[j] + 1          # deletion from reference
            left = cur[j - 1] + 1     # insertion against reference
            cost, move = min((diag, "sub"), (up, "del"), (left, "ins"))
            cur[j] = cost
            row.append((i - 1, j - 1, move) if move == "sub"
                       else ((i - 1, j, move) if move == "del" else (i, j - 1, move)))
        back.append(row)
        prev = cur
    # traceback
    i, j, s, d, ins = n, m, 0, 0, 0
    while i or j:
        if i == 0:
            ins += 1
            j -= 1
        elif j == 0:
            d += 1
            i -= 1
        else:
            move = back[i - 1][j - 1][2]
            same = reference[i - 1] == hypothesis[j - 1]
            if move == "sub" and same:
                i, j = i - 1, j - 1
            elif move == "sub":
                s += 1
                i, j = i - 1, j - 1
            elif move == "del":
                d += 1
                i -= 1
            else:
                ins += 1
                j -= 1
    return EditOps(s, d, ins)


@dataclass(frozen=True, slots=True)
class ErrorRate:
    rate: float
    reference_count: int
    substitutions: int
    deletions: int
    insertions: int

    def as_dict(self) -> dict[str, float]:
        return {
            "rate": self.rate,
            "reference_count": float(self.reference_count),
            "substitutions": float(self.substitutions),
            "deletions": float(self.deletions),
            "insertions": float(self.insertions),
        }


def word_error_rate(reference: str, hypothesis: str, *, fillers: tuple[str, ...] = ()) -> ErrorRate:
    return _error_rate(reference, hypothesis, level="word", fillers=fillers)


def char_error_rate(reference: str, hypothesis: str, *, fillers: tuple[str, ...] = ()) -> ErrorRate:
    return _error_rate(reference, hypothesis, level="char", fillers=fillers)


def _error_rate(reference: str, hypothesis: str, *, level: str, fillers: tuple[str, ...]) -> ErrorRate:
    ref = tokenize(reference, level=level, fillers=fillers)
    hyp = tokenize(hypothesis, level=level, fillers=fillers)
    ops = edit_ops(ref, hyp)
    rate = 1.0 if not ref and hyp else (0.0 if not ref else ops.errors / len(ref))
    return ErrorRate(rate, len(ref), ops.substitutions, ops.deletions, ops.insertions)


# ---------------------------------------------------------------- diarization


@dataclass(frozen=True, slots=True)
class DerResult:
    der: float
    missed: float
    false_alarm: float
    confusion: float
    reference_speech: float
    frames_used: int
    frames_excluded: int

    def as_dict(self) -> dict[str, float]:
        return {
            "der": self.der,
            "missed": self.missed,
            "false_alarm": self.false_alarm,
            "speaker_confusion": self.confusion,
            "reference_speech": self.reference_speech,
        }


def _frame_labels(segments: Sequence[Segment], n_frames: int, frame_s: float,
                  resolution: int = 1) -> list[Counter[str]]:
    """`resolution` > 1 lets overlaps contribute multiple speakers per frame."""
    grid: list[Counter[str]] = [Counter() for _ in range(n_frames)]
    for seg in segments:
        lo = max(0, int(seg.span.start / frame_s))
        hi = min(n_frames, int(round(seg.span.end / frame_s)))
        for f in range(lo, hi):
            grid[f][seg.speaker] += resolution
    return grid


def diarization_error_rate(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    *,
    collar: float = 0.25,
    frame_ms: float = 10.0,
    skip_overlapping: bool = False,
) -> DerResult:
    """Frame-counted DER.

    `collar` removes frames within +/- collar/2 of any *reference* boundary
    (pyannote convention, 0.25 s is the published default). `skip_overlapping`
    drops frames where the reference has >1 active speaker, matching the
    "ignore overlap" report mode used when a diarizer is not overlap-aware.
    """
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    horizon = max([s.end for s in reference] + [s.end for s in hypothesis] + [0.0])
    frame_s = frame_ms / 1000.0
    n = int(horizon / frame_s) + 1
    ref_grid = _frame_labels(reference, n, frame_s)
    hyp_grid = _frame_labels(hypothesis, n, frame_s)

    boundaries = [b for s in reference for b in (s.span.start, s.span.end)]
    half = collar / 2.0
    ref_speech = missed = fa = conf = 0.0
    used = excluded = 0
    for i in range(n):
        t = (i + 0.5) * frame_s
        refs, hypos = ref_grid[i], hyp_grid[i]
        if half and any(abs(t - b) <= half for b in boundaries):
            excluded += 1
            continue
        if skip_overlapping and len(refs) > 1:
            excluded += 1
            continue
        ref_speech += sum(refs.values())
        if not refs and not hypos:
            continue
        if not hypos:
            missed += sum(refs.values())
            continue
        if not refs:
            fa += sum(hypos.values())
            continue
        # greedy best match on this frame: identical labels first
        remaining_h = dict(hypos)
        for label, count in refs.items():
            take = min(count, remaining_h.get(label, 0))
            remaining_h[label] = remaining_h.get(label, 0) - take
            matched = take
            leftover = count - matched
            if leftover:
                # a different speaker occupies this frame -> confusion, else miss
                if any(v > 0 for v in remaining_h.values()):
                    conf += leftover
                    # consume from the other speakers
                    for other in list(remaining_h):
                        if remaining_h[other] <= 0 or other == label:
                            continue
                        use = min(leftover, remaining_h[other])
                        remaining_h[other] -= use
                        leftover -= use
                        if not leftover:
                            break
                    missed += leftover
                else:
                    missed += leftover
        fa += sum(v for v in remaining_h.values() if v > 0)
        used += 1
    if ref_speech == 0:
        return DerResult(0.0, 0.0, fa, 0.0, 0.0, used, excluded)
    der = (missed + fa + conf) / ref_speech
    return DerResult(der, missed / ref_speech, fa / ref_speech, conf / ref_speech,
                     ref_speech, used, excluded)


def speaker_label_mapping(
    reference: Sequence[Segment], hypothesis: Sequence[Segment]
) -> dict[str, str]:
    """Overlap-maximising 1-1 map from hypothesis cluster ids to reference ids.

    A diarizer emits anonymous clusters (`S1`, `spk_2`); the reference uses
    `A`/`cust`. DER and SAA are only meaningful after that mapping, which is what
    `md-eval`/pyannote do too. Greedy on total overlap seconds: exact for the
    2-4 speaker case that dominates a call, and it never invents a match for a
    cluster with no reference overlap (that stays a real confusion error).
    """
    ref_labels = {s.speaker for s in reference}
    overlap: dict[tuple[str, str], float] = {}
    for h in hypothesis:
        for r in reference:
            ov = h.span.overlap_seconds(r.span)
            if ov:
                key = (h.speaker, r.speaker)
                overlap[key] = overlap.get(key, 0.0) + ov
    mapping: dict[str, str] = {}
    taken_ref: set[str] = set()
    for (h, r), _ in sorted(overlap.items(), key=lambda kv: (-kv[1], kv[0])):
        if h in mapping or r in taken_ref or h in ref_labels:
            continue
        mapping[h] = r
        taken_ref.add(r)
    return mapping  # unmapped clusters keep their own id


def relabel(hypothesis: Sequence[Segment], mapping: dict[str, str]) -> list[Segment]:
    return [Segment(s.span, mapping.get(s.speaker, s.speaker)) for s in hypothesis]


def speaker_attribution_accuracy(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    *,
    frame_ms: float = 10.0,
) -> float:
    """Fraction of reference speech seconds whose dominant hypothesis label agrees.

    Stricter than DER for our purposes: a turn that is 0.3 s late but labelled
    correctly is a small DER hit and a big attribution risk.

    Counted per frame on the same grid as DER, so the two cannot disagree about
    who is speaking when. Scoring the *dominant* label of each frame instead of
    the single best-overlapping segment is what makes the number about
    attribution: a reference turn the diarizer emitted as three contiguous
    correctly-labelled pieces used to be credited for one of them (a perfect
    call scored 0.5556 while DER reported zero error), and a frame claimed by
    every speaker at once used to be credited to whichever matched by luck.
    A frame with no hypothesis claim (missed speech) and a frame whose labels tie
    (a hedged output) are both unattributed.
    """
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    horizon = max([s.end for s in reference] + [s.end for s in hypothesis] + [0.0])
    frame_s = frame_ms / 1000.0
    n = int(horizon / frame_s) + 1
    ref_grid = _frame_labels(reference, n, frame_s)
    hyp_grid = _frame_labels(hypothesis, n, frame_s)

    total = hit = 0.0
    for refs, hypos in zip(ref_grid, hyp_grid, strict=True):
        if not refs:
            continue
        total += sum(refs.values())
        if not hypos:
            continue
        top = max(hypos.values())
        winners = [lab for lab, weight in hypos.items() if weight == top]
        if len(winners) == 1 and winners[0] in refs:
            hit += refs[winners[0]]
    return 0.0 if total == 0 else hit / total


# ------------------------------------------------------- speaker-attributed ASR


def speaker_text_pairs(turns: Sequence[Segment], texts: Sequence[str]) -> dict[str, str]:
    """Concatenate all words per speaker label, i.e. the cpWER input streams."""
    ordered = sorted(zip(turns, texts, strict=False), key=lambda p: p[0].start)
    joined: dict[str, list[str]] = {}
    for seg, text in ordered:
        joined.setdefault(seg.speaker, []).append(normalize(text))
    return {spk: " ".join(parts) for spk, parts in joined.items()}


def concatenated_minimum_speaker_error_rate(
    reference: Sequence[Segment], ref_texts: Sequence[str],
    hypothesis: Sequence[Segment], hyp_texts: Sequence[str],
) -> float:
    """cpWER: reference-concatenated-per-speaker WER minimised over every
    bijective mapping of hypothesis speaker ids onto reference speaker ids.

    Exact for <= 6 speakers (720 permutations, microseconds); beyond that a
    documented greedy assignment is used instead.
    """
    refs = speaker_text_pairs(reference, ref_texts)
    hyps = speaker_text_pairs(hypothesis, hyp_texts)
    ref_tokens = {k: tokenize(v) for k, v in refs.items()}
    hyp_tokens = {k: tokenize(v) for k, v in hyps.items()}
    total_ref = sum(len(t) for t in ref_tokens.values())
    if total_ref == 0:
        return 0.0
    ref_keys = sorted(ref_tokens)
    hyp_keys = sorted(hyp_tokens)

    def errors_for(mapping: dict[str, str | None]) -> int:
        return sum(
            edit_ops(ref_tokens[rk], hyp_tokens.get(hk, [])).errors
            if hk is not None else len(ref_tokens[rk])
            for rk, hk in mapping.items()
        )

    if len(ref_keys) == len(hyp_keys) and len(ref_keys) <= 6:
        best = min(
            errors_for(dict(zip(ref_keys, perm, strict=False))) for perm in permutations(hyp_keys)
        )
        return best / total_ref

    # Greedy fallback: pair each reference speaker with its closest hypothesis
    # stream, then charge unmatched reference speakers in full.
    pool = list(hyp_keys)
    mapping: dict[str, str | None] = {}
    for rk in sorted(ref_keys, key=lambda k: -len(ref_tokens[k])):
        if not pool:
            mapping[rk] = None
            continue
        pick = min(pool, key=lambda hk: edit_ops(ref_tokens[rk], hyp_tokens[hk]).errors)
        mapping[rk] = pick
        pool.remove(pick)
    # Hypothesis channels the mapping never reached are speech the reference
    # does not contain, so they are insertions. Ignoring them made an
    # over-segmented diarization score better than a correct one, which pushed
    # cascade_cost below zero.
    insertions = sum(len(hyp_tokens[hk]) for hk in pool)
    return (errors_for(mapping) + insertions) / total_ref


@dataclass(frozen=True)
class FactualityResult:
    score: float
    numbers_supported: float
    entities_supported: float
    unsupported: tuple[str, ...] = field(default_factory=tuple)


_NUMBER = re.compile(r"\b\d[\d,]*\.?\d*\b")
# Mid-sentence capitalised words only: sentence-initial capitals are orthography,
# not entities, and flagging them makes every faithful summary look wrong.
_MID_CAPITAL = re.compile(r"(?<=[.?!]\s|\w\s)([A-Z][a-zA-Z]{2,})\b")


def summary_factuality(summary: str, source: str) -> FactualityResult:
    """Faithfulness proxy: every number and every in-sentence entity in the
    summary must be traceable to the source turn(s).

    Intentionally cheap and deterministic so it can run on every call and in CI.
    It is a *tripwire*, not a replacement for model-based scoring (SummaC-style
    NLI or QAGS-style question answering); see docs/evaluation-plan.md.
    """
    src_norm = normalize(source, spelled_numbers=True)
    src_raw = source.casefold()
    unsupported: list[str] = []
    nums = _NUMBER.findall(summary)
    supported_nums = 0
    for value in nums:
        variants = {value, value.replace(",", ""), expand_number(value.replace(",", ""))}
        if any(v and (v.casefold() in src_norm or v.casefold() in src_raw) for v in variants):
            supported_nums += 1
        else:
            unsupported.append(value)
    entities = [e for e in _MID_CAPITAL.findall(summary)
                if e.lower() not in src_raw
                and e.lower() not in {"summary", "agent", "customer"}]
    unsupported.extend(entities)
    denom = len(nums) + len(entities)
    score = 1.0 if denom == 0 else (len(nums) + len(entities) - len(unsupported)) / denom
    return FactualityResult(round(max(0.0, min(1.0, score)), 4),
                            (supported_nums / len(nums)) if nums else 1.0,
                            (1.0 - len([e for e in entities if e in unsupported]) / denom)
                            if denom else 1.0,
                            tuple(dict.fromkeys(unsupported)))


def time_weighted_error(turns: Sequence[TimeRange], weights: Sequence[float]) -> float:
    total = sum(turn.duration for turn in turns)
    if total == 0:
        return 0.0
    return sum(w * turn.duration for turn, w in zip(turns, weights, strict=False)) / total
