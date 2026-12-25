"""The shed trigger reads RTF, so RTF has to include what shedding removes.

README's degradation graph ("RTF over limit -> shed summarizer, keep transcript")
and "Degradation is ordered -- the summariser sheds first" both rest on
`LatencyMeter.real_time_factor`. `feed` stopped its wall-clock accumulation before
flushing the turn, so the redactor and the summariser -- ~96% of the compute of a
call with a hosted LLM -- were never charged. Measured on a 9 s scripted call whose
summariser sleeps 20 ms per turn and whose redactor costs 150 ms total: reported rtf
0.0020 against 0.0161 of actual compute, and with a 900 ms summariser, 0.0017
against 0.7033 -- past the documented 0.5 limit with `degraded` still 0.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from ctcspeech.asr import FakeTranscriber
from ctcspeech.config import Settings
from ctcspeech.diarization import FakeDiarizer
from ctcspeech.pipeline import InMemorySink, SpeechPipeline
from ctcspeech.summarizer import ExtractiveSummarizer
from ctcspeech.types import Segment, TimeRange

SR = 16000
SEGMENTS = [
    Segment(TimeRange(0.2, 2.8), "S1"),
    Segment(TimeRange(3.0, 6.4), "S2"),
    Segment(TimeRange(6.6, 9.0), "S1"),
]
TEXT = [
    (0.2, 2.8, "Thanks for calling support how can I help"),
    (3.0, 6.4, "My bill shows nine nine nine one two three four five six seven charged twice"),
    (6.6, 9.0, "I will refund the duplicate charge today"),
]
SLOW_MS = 0.020


class SlowSummarizer(ExtractiveSummarizer):
    """Stand-in for a hosted LLM call: same output, real latency."""

    name = "qwen2.5-slow"

    def __init__(self, max_sentences: int = 1, delay_s: float = SLOW_MS) -> None:
        super().__init__(max_sentences)
        self.delay_s = delay_s

    def summarize(self, turns, *, speaker, role):
        time.sleep(self.delay_s)
        return super().summarize(turns, speaker=speaker, role=role)


def audio() -> np.ndarray:
    t = np.arange(int(SR * 9.0)) / SR
    return (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def run(settings: Settings) -> SpeechPipeline:
    pipe = SpeechPipeline(
        FakeDiarizer(SEGMENTS, settings.latency.chunk_ms / 1000.0),
        FakeTranscriber(TEXT),
        SlowSummarizer(),
        settings=settings,
        sinks=[InMemorySink()],
    )
    pipe.stream(audio())
    return pipe


@pytest.fixture()
def settings() -> Settings:
    s = Settings(sample_rate=SR)
    s.redaction.enabled = True
    return s


def stage_total_s(pipe: SpeechPipeline, *stages: str) -> float:
    return sum(sum(pipe.meter.stage_ms[st]) for st in stages) / 1000.0


def finals(pipe: SpeechPipeline):
    return [e for e in pipe.events if e.kind.value == "final"]


def test_compute_includes_the_publish_path(settings):
    """Scale-free version of the bug: the RTF numerator cannot ignore stages."""
    pipe = run(settings)
    assert pipe.meter.compute_s >= stage_total_s(pipe, "summarize", "redact")


def test_the_meter_counts_every_stage_the_pipeline_times(settings):
    """The unattributed stages are the ones the shed decision exists to price."""
    pipe = run(settings)
    assert pipe.meter.compute_s >= stage_total_s(pipe, "summarize", "redact")
    assert pipe.meter.snapshot()["rtf"] > 0.0


def test_an_unreachable_limit_becomes_reachable(settings):
    """0.010 sits between what diarize+ASR cost and what the whole call costs.

    A budget no deployment can breach is the same defect as a missing trigger: the
    pre-fix meter reported rtf 0.0020 here, so it stayed under 0.010 at any LLM
    latency and the ordering "the summariser sheds first" never engaged.
    """
    settings.latency.realtime_factor_limit = 0.010
    pipe = run(settings)
    assert pipe.meter.real_time_factor > 0.010
    assert pipe.meter.degraded_count > 0, "over budget but nothing shed"
    assert all(e.turn.text for e in finals(pipe)), "transcript must survive the shed"
    assert any(e.summary is None for e in finals(pipe))


def test_a_pipeline_inside_budget_keeps_every_summary(settings):
    pipe = run(settings)
    assert pipe.meter.degraded_count == 0
    assert finals(pipe) and all(e.summary is not None for e in finals(pipe))
