"""Streaming behaviour: partials, endpointing, turn latency, degradation."""

from __future__ import annotations

import numpy as np
import pytest

from ctcspeech.asr import PartialTracker, looks_code_switched, script_mix
from ctcspeech.audio import ChunkClock, iter_chunks, resample_linear, rms
from ctcspeech.config import Settings
from ctcspeech.diarization import OracleDiarizer, SortformerDiarizer
from ctcspeech.pipeline import InMemorySink
from ctcspeech.summarizer import ExtractiveSummarizer, group_by_speaker
from ctcspeech.types import EventKind, Role, Segment, TimeRange, Turn, Word


def test_partial_turns_reach_the_client_before_the_final_one(pipeline, tone_audio):
    events = pipeline.stream(tone_audio, 16000, call_id="c1")
    partials = [e for e in pipeline.events if e.kind is EventKind.PARTIAL]
    finals = [e for e in pipeline.events if e.kind is EventKind.FINAL]
    assert partials, "agent UI would show nothing until the call ends"
    assert len(finals) >= 3
    assert finals[0].audio_time_s > partials[0].audio_time_s
    assert events.turns  # CallRecord returned
    assert any("refund" in e.turn.text for e in finals)


def test_published_turn_latency_stays_inside_the_near_utterance_budget(pipeline, tone_audio):
    record = pipeline.stream(tone_audio, 16000, call_id="c1")
    assert record.metrics["turn_latency_p95_s"] <= pipeline.settings.latency.finalize_budget_s
    assert record.metrics["rtf"] < 1.0  # the fake backend keeps up trivially


def test_speaker_runs_become_agent_and_customer_columns(pipeline, tone_audio):
    record = pipeline.stream(tone_audio, 16000, call_id="c1")
    roles = {t.role for t in record.turns}
    assert Role.AGENT in roles and Role.CUSTOMER in roles
    groups = group_by_speaker(record.turns)
    assert [g[0].speaker for g in groups] == ["S1", "S2", "S1"]
    assert record.summaries and all(s.text for s in record.summaries)


def test_nothing_is_written_to_a_sink_before_redaction(pipeline, tone_audio):
    sink: InMemorySink = pipeline.sinks[0]
    pipeline.stream(tone_audio, 16000, call_id="c1")
    stored = " ".join(r.turns[0].text for r in sink.records if r.turns)
    assert "nine nine nine" not in stored.lower()
    assert "<PHONE_NUMBER>" in stored
    assert all(r.redactions for r in sink.records if "PHONE" in r.turns[0].text.upper())


def test_the_summarizer_is_the_first_stage_shed_when_the_gpu_is_saturated(pipeline):
    pipeline.meter.audio_s = 10.0
    pipeline.meter.compute_s = 9.0  # rtf 0.9 against a 0.5 limit
    turn = Turn(0, TimeRange(0.0, 1.0), "S1", Role.AGENT, "I will refund today")
    assert pipeline._maybe_summarize(turn) is None
    assert pipeline.meter.degraded_count == 1


def test_a_streaming_hypothesis_only_commits_once_it_stops_moving():
    tracker = PartialTracker(holdback=2, require_repeat=1)

    def w(text):
        return [Word(TimeRange(i * 0.3, i * 0.3 + 0.25), t) for i, t in enumerate(text)]

    assert tracker.observe(w(["the", "customer"])) == []          # too short to commit
    assert [x.text for x in tracker.observe(w(["the", "customer", "wants"]))] == ["the"]
    before = list(tracker.committed)
    assert tracker.observe(w(["the", "customer", "wants"])) == []     # append-only
    assert tracker.committed[:len(before)] == before


def test_finalize_releases_the_provisional_tail_exactly_once():
    tracker = PartialTracker(holdback=2, require_repeat=1)
    words = [Word(TimeRange(i * 0.3, i * 0.3 + 0.25), f"w{i}") for i in range(6)]
    tracker.observe(words)
    tracker.observe(words)
    held = len(words) - len(tracker.committed)
    assert held == 2
    released = tracker.finalize(words)
    assert [w.text for w in released] == ["w4", "w5"]
    assert tracker.finalize(words) == []


def test_oracle_diarization_isol_the_asr_only_baseline():
    segments = [Segment(TimeRange(0.0, 2.0), "A")]
    oracle = OracleDiarizer(segments)
    upd = oracle.update(np.zeros(16000 * 3, dtype=np.float32), 16000)
    assert [s.speaker for s in upd.settled] == ["A"]


def test_script_mix_flags_code_switched_audio():
    assert script_mix("main nahi mil raha")["latin"] == 1.0
    assert looks_code_switched("payment failed but the amount is 500") is False
    assert looks_code_switched("mujhe apna refund \u091a\u093e\u0939\u0930\u093fe today") is True


def test_chunks_cover_the_whole_buffer_including_a_short_tail():
    pcm = np.arange(100, dtype=np.float32)
    chunks = list(iter_chunks(pcm, 16000, 1000))  # 1 s frames: one chunk for 100 samples
    assert len(chunks) == 1 and chunks[0].size == 100
    chunks = list(iter_chunks(pcm, 16000, 1000 // 40))  # 25 ms = 400 samples, still 1 chunk
    assert sum(c.size for c in chunks) == 100
    chunks = list(iter_chunks(pcm, 16000, 1))  # 1 ms = 16 samples, short tail kept
    assert sum(c.size for c in chunks) == 100
    assert len(chunks) == 7 and chunks[-1].size < chunks[0].size


def test_resample_is_length_correct_and_energy_preserving():
    src = np.ones(8000, dtype=np.float32)
    out = resample_linear(src, 8000, 16000)
    assert out.size == 16000
    assert abs(rms(out) - rms(src)) < 1e-6


def test_chunk_clock_reports_real_time_factor_and_percentiles():
    clock = ChunkClock(sample_rate=16000)
    for _ in range(10):
        clock.push(1600, 60.0)  # 0.1 s audio per 60 ms of work
    assert clock.audio_s == pytest.approx(1.0)
    assert clock.real_time_factor == pytest.approx(0.6)
    assert clock.percentile(50) == 60.0


def test_settings_refuse_a_chunk_grid_that_cannot_meet_the_partial_budget():
    with pytest.raises(ValueError, match="chunk_ms"):
        Settings(latency={"chunk_ms": 500, "partial_after_s": 0.6})


def test_sortformer_adapter_is_an_explicit_build_gap():
    backend = SortformerDiarizer()
    with pytest.raises(NotImplementedError, match="week-2"):
        backend.update(np.zeros(1600, dtype=np.float32), 16000)


def test_extractive_baseline_prefers_the_commitment_sentence():
    turns = [
        Turn(0, TimeRange(0.0, 3.0), "C", Role.CUSTOMER,
             "I called three times already. Nobody fixed it."),
        Turn(1, TimeRange(3.0, 6.0), "A", Role.AGENT,
             "I will refund the duplicate charge of 250 today."),
    ]
    summary = ExtractiveSummarizer(1).summarize(turns, speaker="A", role=Role.AGENT)
    assert "refund" in summary.text
    assert summary.factuality == 1.0
