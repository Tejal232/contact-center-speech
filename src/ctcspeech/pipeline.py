"""Pipeline orchestration: chunk clock -> settled turns -> redaction -> sink.

Ordering constraints that the tests encode:

1. Nothing reaches a `Sink` before `redact_turn` has run on it (`fail_closed`
   drops the turn rather than storing an unchecked one).
2. PARTIAL events precede the FINAL event for the same span, and FINAL carries
   the committed word list, so a client can render live without rewriting.
3. Turns are re-derived from *word* timestamps every cycle, never mutated in
   place: that is what contains a diarization boundary error to one turn instead
   of shifting every downstream turn.
4. When the measured real-time factor exceeds the configured limit the summarizer
   is shed first; the diarizer and the redactor are never shed because they define
   correctness and compliance.

ASR windowing: the decoder is handed a bounded lookback (`left_context_s` + one
chunk) anchored at `window_origin`, and the words it commits are merged into a
call-level absolute-timed list with timestamp+text dedupe. This mirrors how
windowed Whisper streaming actually behaves, and it keeps memory flat for a
30-minute call instead of re-decoding the whole buffer.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ctcspeech.asr import AsrResult, PartialTracker, Transcriber
from ctcspeech.attribution import (
    UNKNOWN_SPEAKER,
    ConfidenceThreshold,
    SpeakerLabelPolicy,
    assign_words,
    cascade_report,
    map_roles,
    resegment,
    review_queue,
)
from ctcspeech.config import Settings
from ctcspeech.diarization import DiarizationUpdate, Diarizer
from ctcspeech.metrics import ErrorRate, word_error_rate
from ctcspeech.pii import mask_audio_frames, redact_turn
from ctcspeech.summarizer import ExtractiveSummarizer, Summarizer, group_by_speaker
from ctcspeech.types import (
    CallRecord,
    EventKind,
    PipelineEvent,
    Role,
    Segment,
    Stage,
    Summary,
    TimeRange,
    Turn,
    Word,
)


class Sink(Protocol):
    """Persistence boundary. Implementations may assume the record is already
    redacted; they must not assume it is complete."""

    def write(self, record: CallRecord) -> None: ...


@dataclass(slots=True)
class InMemorySink(Sink):
    """Dev/CI sink, and the stand-in for Postgres in the docker-compose default."""

    records: list[CallRecord] = field(default_factory=list)

    def write(self, record: CallRecord) -> None:
        self.records.append(record)


@dataclass(slots=True)
class LatencyMeter:
    """Per-stage wall clock in ms plus the audio clock the budget is judged on.

    `turn_latency_p95` (audio time of a turn end minus the moment its FINAL event
    was produced) is the near-utterance number the SLA story rests on.

    `compute_s` is the whole call's compute, so the RTF the shed decision reads
    covers the stages the shed would remove; a meter that only counts diarize+ASR
    reports RTF <= limit forever.
    """

    stage_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    turn_latency_s: list[float] = field(default_factory=list)
    audio_s: float = 0.0
    compute_s: float = 0.0
    degraded_count: int = 0

    def record(self, stage: Stage | str, ms: float) -> None:
        self.stage_ms[stage.value if isinstance(stage, Stage) else stage].append(max(0.0, ms))

    @staticmethod
    def percentile(samples: Sequence[float], q: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        idx = min(len(ordered) - 1, max(0, int(round(q / 100 * (len(ordered) - 1)))))
        return ordered[idx]

    def p50(self, stage: str) -> float:
        return self.percentile(self.stage_ms[stage], 50)

    def p95(self, stage: str) -> float:
        return self.percentile(self.stage_ms[stage], 95)

    @property
    def real_time_factor(self) -> float:
        return 0.0 if self.audio_s <= 0 else self.compute_s / self.audio_s

    @property
    def turn_latency_p95(self) -> float:
        return self.percentile(self.turn_latency_s, 95)

    def snapshot(self) -> dict[str, float]:
        out: dict[str, float] = {
            "rtf": round(self.real_time_factor, 4),
            "audio_s": round(self.audio_s, 3),
            "turn_latency_p95_s": round(self.turn_latency_p95, 3),
            "degraded": float(self.degraded_count),
        }
        for stage, values in self.stage_ms.items():
            out[f"{stage}_p50_ms"] = round(self.percentile(values, 50), 3)
            out[f"{stage}_p95_ms"] = round(self.percentile(values, 95), 3)
        return out


class SpeechPipeline:
    def __init__(
        self,
        diarizer: Diarizer,
        transcriber: Transcriber,
        summarizer: Summarizer | None = None,
        *,
        settings: Settings | None = None,
        sinks: Sequence[Sink] = (),
        label_policy: SpeakerLabelPolicy | None = None,
        agent_speakers: Sequence[str] = (),
    ) -> None:
        self.settings = settings or Settings()
        self.diarizer = diarizer
        self.transcriber = transcriber
        self.summarizer: Summarizer = summarizer or ExtractiveSummarizer()
        self.sinks = list(sinks)
        self.policy = label_policy or ConfidenceThreshold(0.5)
        self.agent_speakers = list(agent_speakers)
        self.meter = LatencyMeter()
        self.events: list[PipelineEvent] = []
        self.dropped_turns = 0
        self._call_id = "call"
        self._reset_state()

    # ----------------------------------------------------------------- lifecycle
    def _reset_state(self) -> None:
        self._clock = 0.0
        self._segments: list[Segment] = []
        self._confidences: dict[str, float] = {}
        self._closed_turns: list[Turn] = []
        self._published_until = 0.0
        self._first_speaker: str | None = None
        self._all_words: list[Word] = []
        self._hypothesis: list[Word] = []
        self.unstable_words = 0
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_origin = 0.0
        self._segment_origin = 0.0
        self._window_origin = 0.0
        self._live = self._new_tracker()

    def _new_tracker(self) -> PartialTracker:
        return PartialTracker(holdback=2, require_repeat=1)

    def reset(self, call_id: str = "call") -> None:
        self._call_id = call_id
        self.events = []
        self.dropped_turns = 0
        self.meter = LatencyMeter()
        self._reset_state()
        self.diarizer.reset()

    # ----------------------------------------------------------------- streaming
    def stream(
        self,
        pcm: np.ndarray,
        sample_rate: int | None = None,
        *,
        call_id: str = "call",
        on_event=None,
    ) -> CallRecord:
        """Feed an already-loaded buffer chunk by chunk (file-upload path and the
        test harness). Live sockets call `feed` per frame instead."""
        rate = sample_rate or self.settings.sample_rate
        self.reset(call_id)
        step = self.settings.chunk_samples
        for start in range(0, pcm.size, step):
            self.feed(pcm[start:start + step], rate, on_event=on_event)
        return self.finalize(rate, on_event=on_event)

    def feed(self, chunk: np.ndarray, sample_rate: int | None = None, *, on_event=None):
        rate = sample_rate or self.settings.sample_rate
        t0 = time.perf_counter()
        self._clock += chunk.size / rate
        self.meter.audio_s = self._clock
        self._buffer = np.concatenate([self._buffer, chunk.astype(np.float32, copy=False)])

        upd: DiarizationUpdate = self.diarizer.update(chunk, rate)
        self.meter.record(Stage.DIARIZE, (time.perf_counter() - t0) * 1000.0)
        # In-flight (active) segments are upserted too: waiting for a speaker to
        # stop talking before labelling them is what makes naive streaming
        # diarization feel 3 seconds late. They are never *published* until the
        # endpoint silence has passed, so a growing turn cannot leak a final.
        for seg in list(upd.settled) + list(upd.active):
            self._upsert_segment(seg)
        self._confidences.update(upd.confidences)

        t1 = time.perf_counter()
        result: AsrResult = self._decode_window(rate)
        self._live.observe(result.words)
        self._hypothesis = list(result.words)
        self.meter.record(Stage.ASR, (time.perf_counter() - t1) * 1000.0)
        self._merge_window(result)
        self.meter.compute_s += time.perf_counter() - t0

        closed_upto = self._clock - self.settings.latency.endpoint_silence_s
        emitted = self._flush_closed(closed_upto=closed_upto, rate=rate)
        if on_event is not None:
            for event in emitted:
                on_event(event)
        return emitted

    def _upsert_segment(self, seg: Segment) -> None:
        """Merge a diarization span into the working timeline.

        A segment whose end keeps growing is the *same* turn, not a new one; a
        settled span already in the list is never shortened or relabelled (a label
        that flips every window is a bug, not a refinement).
        """
        for i, known in enumerate(self._segments):
            if known.speaker == seg.speaker and abs(known.start - seg.start) < 0.15:
                if seg.end > known.end:
                    self._segments[i] = Segment(TimeRange(known.start, seg.end), seg.speaker)
                return
            if known.speaker == seg.speaker and seg.end <= known.end:
                return  # already covered
        self._segments.append(seg)
        self._segments.sort(key=lambda s: s.start)

    def _decode_window(self, rate: int) -> AsrResult:
        """Re-decode the *open* turn.

        The window origin only moves when a turn is published (or when the open
        turn exceeds `max_open_turn_s`, which is itself a diarization failure
        worth alerting on). Keeping the origin stable between publishes is what
        lets `PartialTracker` compare consecutive hypotheses token by token; if it
        drifted every chunk nothing would ever commit.
        """
        keep = int(self.settings.latency.max_open_turn_s * rate)
        if self._buffer.size > keep:
            drop = self._buffer.size - keep
            self._buffer = self._buffer[drop:]
            self._buffer_origin += drop / rate
        origin = max(self._buffer_origin, self._segment_origin)
        lo = int((origin - self._buffer_origin) * rate)
        if origin != self._window_origin:
            self._window_origin = origin
            self._live = self._new_tracker()
            self._hypothesis = []
        return self.transcriber.transcribe(self._buffer[max(0, lo):], rate, t0=origin)

    def _merge_window(self, result: AsrResult) -> None:
        """Fold window commits into the call-level word list.

        Timestamps from a re-decoded window drift by tens of milliseconds, so the
        merge keeps the list strictly increasing in start time and counts what it
        skipped. A rising `unstable_words` number is the early warning that the
        decoder is fighting the endpointer (typical on accented or code-switched
        audio, well before WER moves).
        """
        del result
        for word in self._live.committed:
            if word.span.end > self._clock - self.settings.latency.endpoint_silence_s:
                continue  # provisional tail, may still be rewritten
            if self._all_words and word.span.start < self._all_words[-1].span.start + 0.05:
                self.unstable_words += 1
                continue
            if any(prev.span.start == word.span.start and prev.text == word.text
                   for prev in self._all_words[-3:]):
                continue  # same token re-emitted after a window restart
            self._all_words.append(word)

    def _flush_closed(self, *, closed_upto: float, rate: int) -> list[PipelineEvent]:
        attributed = assign_words(
            self._all_words, self._segments,
            max_gap=self.settings.latency.endpoint_silence_s,
            policy=self.policy, confidences=self._confidences,
        )
        turns = resegment(attributed, merge_gap=0.35)
        # The segment being spoken right now: a turn whose words fall inside it is
        # not finished, however quiet the last 0.7 s looked. Without this the
        # pipeline publishes one word at a time and every downstream summary is
        # shredded; with it, turn latency is ~endpoint_silence instead of ~turn
        # length, which is the whole point of streaming diarization.
        open_seg = next((s for s in reversed(self._segments)
                         if s.end > self._clock - self.settings.latency.endpoint_silence_s),
                        None)

        def is_open(turn: Turn) -> bool:
            if turn.end > closed_upto:
                return True
            return bool(open_seg is not None and open_seg.speaker == turn.speaker
                        and turn.end >= open_seg.start)

        out: list[PipelineEvent] = []
        open_turn: Turn | None = None
        for turn in turns:
            if turn.end <= self._published_until:
                continue
            if is_open(turn):
                open_turn = turn
                break
            if turn.start < self._published_until:
                words = [w for w in self._all_words
                         if w.span.start >= self._published_until and w.span.end <= turn.end]
                if not words:
                    continue
                turn = resegment(assign_words(words, self._segments,
                                              max_gap=self.settings.latency.endpoint_silence_s,
                                              policy=self.policy,
                                              confidences=self._confidences),
                                 merge_gap=0.35)[0]
            self._published_until = max(self._published_until, turn.end)
            # the open ASR window restarts here: everything before it is published
            self._segment_origin = self._published_until
            out.extend(self._publish(turn, rate))
        # PARTIAL: committed words plus the still-provisional tail of the current
        # hypothesis, so the agent sees text ~0.6 s in rather than at the endpoint.
        tail_words = self._all_words + [w for w in self._hypothesis
                                        if not self._all_words
                                        or w.span.start > self._all_words[-1].span.start + 0.05]
        prov = resegment(assign_words(tail_words, self._segments,
                                      max_gap=self.settings.latency.endpoint_silence_s,
                                      policy=self.policy, confidences=self._confidences),
                         merge_gap=0.35)
        candidate = open_turn if open_turn is not None else (prov[-1] if prov else None)
        if candidate is not None and candidate.start >= self._published_until \
                and candidate.text:
            last_partial = next((e for e in reversed(self.events)
                                 if e.kind is EventKind.PARTIAL), None)
            if last_partial is None or last_partial.turn.text != candidate.text:
                event = self._make_event(candidate, kind=EventKind.PARTIAL)
                self.events.append(event)
                out.append(event)
        del rate
        return out

    def _role_for(self, speaker: str) -> Role:
        """Live role binding. Explicit channel->speaker mapping wins; otherwise the
        standard contact-centre prior applies (whoever speaks first is the agent)."""
        if self.agent_speakers:
            return Role.AGENT if speaker in self.agent_speakers else Role.CUSTOMER
        if speaker == UNKNOWN_SPEAKER:
            return Role.UNKNOWN
        if self._first_speaker is None:
            self._first_speaker = speaker
        return Role.AGENT if speaker == self._first_speaker else Role.CUSTOMER

    def _publish(self, turn: Turn, rate: int) -> list[PipelineEvent]:
        del rate
        # Publish-path wall clock belongs to the RTF too. `feed` stops its own
        # measurement before flushing, so without this the redactor and the LLM --
        # the two most expensive stages, and the one the budget sheds -- were never
        # charged, and `_maybe_summarize` compared a diarize+ASR-only ratio against
        # `realtime_factor_limit`.
        started = time.perf_counter()
        if self.settings.redaction.enabled:
            t0 = time.perf_counter()
            try:
                redacted, redactions = redact_turn(turn, self.settings.redaction.categories)
            except Exception:
                if self.settings.redaction.fail_closed:
                    # Compliance beats coverage: an unverified turn is never stored.
                    self.dropped_turns += 1
                    self.meter.compute_s += time.perf_counter() - started
                    return []
                raise
            self.meter.record(Stage.REDACT, (time.perf_counter() - t0) * 1000.0)
        else:  # dev-only escape hatch; the record says so via metrics
            redacted, redactions = turn, ()
        stored = Turn(
            index=len(self._closed_turns), span=redacted.span, speaker=redacted.speaker,
            role=self._role_for(redacted.speaker), text=redacted.text, words=redacted.words,
            speaker_confidence=redacted.speaker_confidence, language=redacted.language,
        )
        t1 = time.perf_counter()
        summary = self._maybe_summarize(stored)
        self.meter.record(Stage.SUMMARIZE, (time.perf_counter() - t1) * 1000.0)

        self._closed_turns.append(stored)
        event = self._make_event(stored, kind=EventKind.FINAL, summary=summary,
                                 redactions=redactions)
        self.events.append(event)
        self.meter.turn_latency_s.append(max(0.0, self._clock - stored.end))
        self.meter.compute_s += time.perf_counter() - started
        record = CallRecord(call_id=self._call_id, turns=(stored,),
                            summaries=(summary,) if summary else (),
                            redactions=redactions, metrics=self.meter.snapshot())
        for sink in self.sinks:
            sink.write(record)
        return [event]

    def _maybe_summarize(self, turn: Turn) -> Summary | None:
        if self.meter.real_time_factor > self.settings.latency.realtime_factor_limit:
            self.meter.degraded_count += 1
            return None  # shed the LLM, keep the transcript
        groups = group_by_speaker([*self._closed_turns, turn])
        current = groups[-1] if groups and groups[-1][0].speaker == turn.speaker else [turn]
        if not current:
            return None
        return self.summarizer.summarize(current, speaker=turn.speaker, role=turn.role)

    def _make_event(self, turn: Turn, *, kind: EventKind, summary: Summary | None = None,
                    redactions: tuple = ()) -> PipelineEvent:
        return PipelineEvent(
            kind=kind, call_id=self._call_id, turn=turn, summary=summary,
            redactions=redactions, stage_ms=dict(self.meter.snapshot()),
            audio_time_s=self._clock,
        )

    # --------------------------------------------------------------------- batch
    def finalize(self, rate: int | None = None, *, on_event=None) -> CallRecord:
        """Commit the provisional tail, let the diarizer close its last segments,
        publish every remaining turn, then re-bind roles with whole-call evidence."""
        rate = rate or self.settings.sample_rate
        lo = int((self._window_origin - self._buffer_origin) * rate)
        tail = self.transcriber.transcribe(self._buffer[max(0, lo):], rate,
                                           t0=self._window_origin, final=True)
        self._live.finalize(tail.words)
        self._merge_window(tail)
        for seg in self.diarizer.flush():
            if not any(s.speaker == seg.speaker and abs(s.start - seg.start) < 0.05
                       for s in self._segments):
                self._segments.append(seg)
        # merge anything the tracker still holds so no committed word is lost
        for word in self._live.committed:
            if self._all_words and word.span.start < self._all_words[-1].span.start + 0.05:
                continue
            self._all_words.append(word)
        self._flush_closed(closed_upto=float("inf"), rate=rate)
        # End of call: nothing can grow any more, so publish whatever is left even
        # if the diarizer still considers the last speaker active.
        attributed = assign_words(self._all_words, self._segments,
                                  max_gap=self.settings.latency.endpoint_silence_s,
                                  policy=self.policy, confidences=self._confidences)
        for turn in resegment(attributed, merge_gap=0.35):
            if turn.end <= self._published_until:
                continue
            self._published_until = max(self._published_until, turn.end)
            self._publish(turn, rate)
        if self.agent_speakers or len(self._closed_turns) > 1:
            self._closed_turns = map_roles(self._closed_turns, self.agent_speakers)
        record = CallRecord(
            call_id=self._call_id,
            turns=tuple(self._closed_turns),
            summaries=tuple(e.summary for e in self.events if e.summary),
            redactions=tuple(r for e in self.events for r in e.redactions),
            metrics=self.meter.snapshot(),
        )
        for sink in self.sinks:
            sink.write(record)
        if on_event is not None:
            for event in self.events:
                on_event(event)
        return record

    # ----------------------------------------------------------------- reporting
    def cascade(self, reference: Sequence[Turn], hypothesis: Sequence[Turn] | None = None):
        return cascade_report(reference, list(hypothesis or self._closed_turns))

    def review(self, turns: Sequence[Turn] | None = None) -> list[Turn]:
        return review_queue(list(turns or self._closed_turns))

    def wer(self, reference_text: str, hypothesis_text: str | None = None) -> ErrorRate:
        hyp = hypothesis_text if hypothesis_text is not None else \
            " ".join(t.text for t in self._closed_turns)
        return word_error_rate(reference_text, hyp)

    def masked_audio(self, pcm: np.ndarray, sample_rate: int, turns: Sequence[Turn],
                     *, mode: str = "silence") -> bytes:
        """Blank the waveform wherever a redacted value was spoken."""
        spans: list[tuple[float, float]] = []
        for turn in turns:
            for red in redact_turn(turn, self.settings.redaction.categories)[1]:
                indexes = [i for i in red.word_indexes if i < len(turn.words)]
                if indexes:
                    spans.append((turn.words[min(indexes)].start,
                                  turn.words[max(indexes)].end))
        raw = pcm.astype("<i2").tobytes() if pcm.dtype != np.int16 else pcm.tobytes()
        return mask_audio_frames(raw, sample_rate, spans, mode=mode)


def transcript_text(turns: Sequence[Turn]) -> str:
    return " ".join(t.text for t in turns if t.text)


def speaker_labels(turns: Sequence[Turn]) -> set[str]:
    return {t.speaker for t in turns} - {UNKNOWN_SPEAKER}


def budget_ok(pipeline: SpeechPipeline) -> bool:
    """Health check: are published turns still inside the near-utterance budget?"""
    return pipeline.meter.turn_latency_p95 <= pipeline.settings.latency.finalize_budget_s


__all__ = [
    "CallRecord", "ConfidenceThreshold", "InMemorySink", "LatencyMeter", "Sink",
    "SpeechPipeline", "budget_ok", "speaker_labels", "transcript_text",
]
