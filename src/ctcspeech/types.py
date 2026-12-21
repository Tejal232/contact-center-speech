"""Typed value objects shared by every stage of the pipeline.

Timestamps are seconds from the start of the call, float32 precision is enough.
All geometry helpers are pure so diarization/ASR alignment bugs can be tested
without any model weights in memory.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class TimeRange:
    """Half-open interval [start, end) in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0.0:
            raise ValueError(f"start must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"empty range {self.start}..{self.end}")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, other: TimeRange) -> bool:
        return self.start < other.end and other.start < self.end

    def intersection(self, other: TimeRange) -> TimeRange | None:
        lo = max(self.start, other.start)
        hi = min(self.end, other.end)
        return TimeRange(lo, hi) if hi > lo else None

    def overlap_seconds(self, other: TimeRange) -> float:
        hit = self.intersection(other)
        return 0.0 if hit is None else hit.duration


@dataclass(frozen=True, slots=True)
class Segment:
    """A speaker turn as produced by the diarizer."""

    span: TimeRange
    speaker: str

    @property
    def start(self) -> float:
        return self.span.start

    @property
    def end(self) -> float:
        return self.span.end

    @property
    def duration(self) -> float:
        return self.span.duration


@dataclass(frozen=True, slots=True)
class Word:
    """One ASR token with acoustic timing, before speaker attribution."""

    span: TimeRange
    text: str
    confidence: float = 1.0


class Role(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"
    OTHER = "other"
    UNKNOWN = "unknown"


class Stage(StrEnum):
    INGEST = "ingest"
    DIARIZE = "diarize"
    ASR = "asr"
    ATTRIBUTE = "attribute"
    SUMMARIZE = "summarize"
    REDACT = "redact"
    PERSIST = "persist"


class EventKind(StrEnum):
    PARTIAL = "partial"
    FINAL = "final"
    CONTROL = "control"


@dataclass(frozen=True, slots=True)
class AttributedWord(Word):
    """An ASR token after the speaker has been attached (or refused)."""

    speaker: str = "UNKNOWN"
    role: Role = Role.UNKNOWN
    attribution: str = "exact"  # exact | nearest | rejected | unresolved


@dataclass(frozen=True, slots=True)
class Turn:
    """A per-speaker utterance: the unit that downstream attribution and
    summarization act on. `speaker_confidence` is the diarizer's own opinion of
    the label and drives the cascade guard in attribution.py."""

    index: int
    span: TimeRange
    speaker: str
    role: Role = Role.UNKNOWN
    text: str = ""
    words: tuple[Word, ...] = ()
    speaker_confidence: float = 1.0
    language: str = "en"

    @property
    def start(self) -> float:
        return self.span.start

    @property
    def end(self) -> float:
        return self.span.end

    @property
    def duration(self) -> float:
        return self.span.duration

    def with_text(self, text: str, words: Sequence[Word] | None = None) -> Turn:
        return Turn(
            index=self.index,
            span=self.span,
            speaker=self.speaker,
            role=self.role,
            text=text,
            words=self.words if words is None else tuple(words),
            speaker_confidence=self.speaker_confidence,
            language=self.language,
        )


@dataclass(frozen=True, slots=True)
class Redaction:
    """A PII hit. Character offsets refer to `Turn.text`; word offsets let the
    audio masker blank exactly the span that uttered the value."""

    category: str
    text_start: int
    text_end: int
    replacement: str
    word_indexes: tuple[int, ...] = ()
    detector: str = "regex"
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class Summary:
    speaker: str
    role: Role
    text: str
    turn_indexes: tuple[int, ...]
    model: str
    factuality: float | None = None
    unsupported_claims: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    """What the WebSocket ships to the agent desktop."""

    kind: EventKind
    call_id: str
    turn: Turn
    summary: Summary | None = None
    redactions: tuple[Redaction, ...] = ()
    stage_ms: dict[str, float] = field(default_factory=dict)
    audio_time_s: float = 0.0

    @property
    def e2e_within_budget(self, budget_s: float) -> bool:
        return (self.audio_time_s - self.turn.end) <= budget_s


@dataclass(frozen=True, slots=True)
class CallRecord:
    """The stored artefact. It must only ever be built from redacted turns."""

    call_id: str
    turns: tuple[Turn, ...] = ()
    summaries: tuple[Summary, ...] = ()
    redactions: tuple[Redaction, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)


def merge_spans(spans: Iterable[TimeRange], max_gap: float = 0.0) -> list[TimeRange]:
    """Merge touching/near-contiguous spans; used to coalesce VAD and turns."""
    out: list[TimeRange] = []
    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        if out and span.start - out[-1].end <= max_gap:
            prev = out[-1]
            out[-1] = TimeRange(prev.start, max(prev.end, span.end))
        else:
            out.append(span)
    return out
