"""Shared fixtures: a scripted two-speaker call with a phone number in it.

Everything runs on CPU with no weights: the diarizer and ASR are the scripted
fakes, which is also what makes the cascade tests reproducible (a mislabelled
speaker is a fixed input, not a random model output).
"""

from __future__ import annotations

import numpy as np
import pytest

from ctcspeech.asr import FakeTranscriber
from ctcspeech.config import Settings
from ctcspeech.diarization import FakeDiarizer
from ctcspeech.pipeline import InMemorySink, SpeechPipeline
from ctcspeech.summarizer import ExtractiveSummarizer
from ctcspeech.types import Role, Segment, TimeRange, Turn, Word

SAMPLE_RATE = 16000


@pytest.fixture()
def settings() -> Settings:
    return Settings(sample_rate=SAMPLE_RATE)


@pytest.fixture()
def script_segments() -> list[Segment]:
    """Agent speaks 0.2-2.8 s, customer 3.0-6.4 s, agent 6.6-9.0 s."""
    return [
        Segment(TimeRange(0.2, 2.8), "S1"),
        Segment(TimeRange(3.0, 6.4), "S2"),
        Segment(TimeRange(6.6, 9.0), "S1"),
    ]


@pytest.fixture()
def script_text() -> list[tuple[float, float, str]]:
    return [
        (0.2, 2.8, "Thanks for calling support how can I help"),
        (3.0, 6.4, "My bill shows nine nine nine one two three four five six seven charged twice"),
        (6.6, 9.0, "I will refund the duplicate charge today"),
    ]


@pytest.fixture()
def tone_audio() -> np.ndarray:
    """9 s of quiet-ish 16 kHz float audio, long enough to drive the chunk clock."""
    t = np.arange(int(SAMPLE_RATE * 9.0)) / SAMPLE_RATE
    return (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.fixture()
def pipeline(settings, script_segments, script_text) -> SpeechPipeline:
    diar = FakeDiarizer(script_segments, settings.latency.chunk_ms / 1000.0)
    asr = FakeTranscriber(script_text)
    return SpeechPipeline(diar, asr, ExtractiveSummarizer(1), settings=settings,
                          sinks=[InMemorySink()])


@pytest.fixture()
def reference_turns() -> list[Turn]:
    return [
        Turn(0, TimeRange(0.2, 2.8), "A", Role.AGENT, "Thanks for calling support how can I help"),
        Turn(1, TimeRange(3.0, 6.4), "C", Role.CUSTOMER,
             "My bill shows 9991234567 charged twice"),
        Turn(2, TimeRange(6.6, 9.0), "A", Role.AGENT, "I will refund the duplicate charge today"),
    ]


@pytest.fixture()
def word_stream() -> list[Word]:
    return [
        Word(TimeRange(0.4, 0.8), "thanks"),
        Word(TimeRange(0.9, 1.3), "for", 0.9),
        Word(TimeRange(3.1, 3.5), "my", 0.8),
        Word(TimeRange(3.6, 4.0), "bill"),
        Word(TimeRange(6.7, 7.1), "refund"),
    ]
