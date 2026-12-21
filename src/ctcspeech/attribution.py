"""Diarization -> ASR attribution, and the guard against the error cascade.

The core design rule of this repo: **the diarizer owns labels, the ASR owns
text.** Whisper-class models emit 30 s segments that straddle speaker changes,
so a turn's text must be re-cut at the speaker boundaries and, conversely, a
wrong boundary must not silently move a customer's sentence into the agent's
column. Three mechanisms:

1. `assign_words`      - word timestamps (not segment ids) vote for a speaker.
2. `resegment`         - rebuild turns from attributed words, so a diarization
                         boundary error truncates one turn instead of corrupting
                         every later turn.
3. `CascadeReport`     - measures the damage directly: raw WER vs speaker-
                         attributed cpWER, and how much of the gap comes from
                         labels rather than acoustics. Low-confidence labels are
                         demoted to `speaker="review"` rather than guessed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ctcspeech.metrics import (
    concatenated_minimum_speaker_error_rate,
    word_error_rate,
)
from ctcspeech.types import (
    AttributedWord,
    Role,
    Segment,
    TimeRange,
    Turn,
    Word,
    merge_spans,
)

UNKNOWN_SPEAKER = "review"


class SpeakerLabelPolicy(Protocol):
    """Lets the pipeline swap in a stricter policy without touching attribution."""

    def accept(self, turn: Segment, confidence: float) -> bool: ...


class ConfidenceThreshold:
    """Reject labels the diarizer itself is unsure about (default 0.5).

    A rejected label becomes `review`: the text is still searchable and the
    summary still runs, but no agent/customer attribution is claimed. This is
    the difference between a wrong answer and an honest abstention.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold

    def accept(self, turn: Segment, confidence: float) -> bool:
        return confidence >= self.threshold


def assign_words(
    words: Sequence[Word],
    turns: Sequence[Turn | Segment],
    *,
    max_gap: float = 0.4,
    policy: SpeakerLabelPolicy | None = None,
    confidences: dict[str, float] | None = None,
) -> list[AttributedWord]:
    """Attach a speaker to every ASR token.

    Overlap voting wins; a word that falls in no turn (diarization miss) is
    pulled into the nearest turn when the gap is <= `max_gap`, otherwise it is
    marked `unresolved` so nothing is attributed by accident.
    """
    ordered = sorted(turns, key=lambda t: t.span.start)
    out: list[AttributedWord] = []
    for word in words:
        best: tuple[float, int] | None = None  # (overlap, index)
        for idx, turn in enumerate(ordered):
            ov = word.span.overlap_seconds(turn.span)
            if ov > 0 and (best is None or ov > best[0] or
                           (ov == best[0] and turn.span.start < ordered[best[1]].span.start)):
                best = (ov, idx)
        method = "exact"
        if best is None:
            nearest = min(
                ((abs(word.span.start - t.span.end) if word.span.start >= t.span.end
                  else abs(t.span.start - word.span.end), idx)
                 for idx, t in enumerate(ordered)),
                default=None,
            )
            if nearest is None or nearest[0] > max_gap:
                out.append(AttributedWord(word.span, word.text, word.confidence,
                                          UNKNOWN_SPEAKER, Role.UNKNOWN, "unresolved"))
                continue
            best = (0.0, nearest[1])
            method = "nearest"
        assert best is not None
        turn = ordered[best[1]]
        speaker = turn.speaker
        role = getattr(turn, "role", Role.UNKNOWN)
        if policy is not None:
            conf = (confidences or {}).get(turn.speaker, getattr(turn, "speaker_confidence", 1.0))
            if not policy.accept(Segment(turn.span, speaker), conf):
                speaker, role, method = UNKNOWN_SPEAKER, Role.UNKNOWN, "rejected"
        out.append(AttributedWord(word.span, word.text, word.confidence, speaker, role, method))
    return out


def resegment(
    attributed: Sequence[AttributedWord],
    *,
    merge_gap: float = 0.35,
    max_turn_s: float = 20.0,
    start_index: int = 0,
) -> list[Turn]:
    """Rebuild speaker turns from word-level labels.

    Cuts on speaker change, pause > `merge_gap`, or length > `max_turn_s`, so a
    single bad boundary is contained instead of shifting every downstream turn.
    """
    turns: list[Turn] = []
    bucket: list[AttributedWord] = []
    ordered_words = sorted(attributed, key=lambda w: (w.span.start, w.span.end))

    def flush() -> None:
        if not bucket:
            return
        span = TimeRange(bucket[0].span.start, bucket[-1].span.end)
        turns.append(Turn(
            index=start_index + len(turns),
            span=span,
            speaker=bucket[0].speaker,
            role=bucket[0].role,
            text=" ".join(w.text for w in bucket),
            words=tuple(Word(w.span, w.text, w.confidence) for w in bucket),
            speaker_confidence=min((w.confidence for w in bucket), default=1.0),
        ))

    for word in ordered_words:
        if not bucket:
            bucket = [word]
            continue
        prev = bucket[-1]
        gap = word.span.start - prev.span.end
        same_speaker = word.speaker == bucket[0].speaker
        too_long = word.span.end - bucket[0].span.start > max_turn_s
        if same_speaker and gap <= merge_gap and not too_long:
            bucket.append(word)
        else:
            flush()
            bucket = [word]
    flush()
    return turns


@dataclass(frozen=True, slots=True)
class CascadeReport:
    raw_wer: float
    attributed_wer: float
    cascade_cost: float          # attributed_wer - raw_wer
    unresolved_words: int
    rejected_words: int
    review_seconds: float

    def as_dict(self) -> dict[str, float]:
        return {
            "raw_wer": self.raw_wer,
            "cpwer": self.attributed_wer,
            "cascade_cost": self.cascade_cost,
            "unresolved_words": float(self.unresolved_words),
            "rejected_words": float(self.rejected_words),
            "review_seconds": self.review_seconds,
        }


def cascade_report(
    reference: Sequence[Turn],
    hypothesis: Sequence[Turn],
    *,
    max_permutation_note: bool = False,
) -> CascadeReport:
    """Quantify how much of the end-user error came from labels, not acoustics.

    `reference`/`hypothesis` are turns carrying text. A large `cascade_cost` at
    low raw WER says "fix the diarizer"; the reverse says "fix the ASR".
    """
    ref_segs = [Segment(t.span, t.speaker) for t in reference]
    hyp_segs = [Segment(t.span, t.speaker) for t in hypothesis]
    ref_texts = [t.text for t in reference]
    hyp_texts = [t.text for t in hypothesis]
    raw = word_error_rate(" ".join(ref_texts), " ".join(hyp_texts)).rate
    attributed = concatenated_minimum_speaker_error_rate(ref_segs, ref_texts, hyp_segs, hyp_texts)
    unresolved = sum(1 for t in hypothesis if t.speaker == UNKNOWN_SPEAKER)
    review = sum(t.duration for t in hypothesis if t.speaker == UNKNOWN_SPEAKER)
    return CascadeReport(
        raw_wer=raw,
        attributed_wer=attributed,
        cascade_cost=attributed - raw,
        unresolved_words=unresolved,
        rejected_words=unresolved,
        review_seconds=review,
    )


def map_roles(turns: Sequence[Turn], agent_speakers: Sequence[str]) -> list[Turn]:
    """Bind diarization cluster ids to agent/customer roles for one call.

    Heuristic default when the telephony channel is not separable: the speaker
    with the longest cumulative talk time minus hold music is the agent. Real
    role binding (channel mapping, IVR detection) is week-3 work.
    """
    durations: dict[str, float] = {}
    for turn in turns:
        durations[turn.speaker] = durations.get(turn.speaker, 0.0) + turn.duration
    agents = set(agent_speakers)
    if not agents and durations:
        agents = {max(durations, key=lambda s: durations[s])}
    return [
        Turn(
            index=turn.index, span=turn.span, speaker=turn.speaker,
            role=Role.UNKNOWN if turn.speaker == UNKNOWN_SPEAKER else (
                Role.AGENT if turn.speaker in agents else Role.CUSTOMER),
            text=turn.text, words=turn.words,
            speaker_confidence=turn.speaker_confidence, language=turn.language,
        )
        for turn in turns
    ]


def review_queue(turns: Sequence[Turn], *, threshold: float = 0.5) -> list[Turn]:
    """Turns a human must confirm: label below confidence or unresolved."""
    return [t for t in turns if t.speaker == UNKNOWN_SPEAKER or t.speaker_confidence < threshold]


def coalesce_speaker_spans(turns: Sequence[Turn], *, max_gap: float = 1.0) -> dict[str, list[TimeRange]]:
    """Per-speaker timeline after merging short gaps; feeds the summarizer."""
    by_speaker: dict[str, list[TimeRange]] = {}
    for turn in turns:
        by_speaker.setdefault(turn.speaker, []).append(turn.span)
    return {spk: merge_spans(spans, max_gap=max_gap) for spk, spans in by_speaker.items()}
