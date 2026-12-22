"""Over-segmentation cannot be free in cpWER.

The greedy mapping charged unmatched *reference* speakers in full but never
charged the hypothesis streams it left over, so every word a diarizer emitted on
a surplus channel was invisible: transcribing three words nobody said on a second
channel scored cpWER 0.0, and an over-segmented call scored 0.25 against a raw
WER of 1.0.

That inversion is what `cascade_report` publishes as `cascade_cost = attributed
- raw`, the README's "large cascade_cost at low raw WER says fix the diarizer"
diagnostic with a <= 15% target. A negative cost claims the diarizer *removed*
ASR error, so the metric the whole attribution story rests on could not fire.

Fix: leftover hypothesis channels contribute their words as insertions, which is
what the cpWER definition in docs does.
"""
from __future__ import annotations

import pytest

from ctcspeech.attribution import CascadeReport, cascade_report
from ctcspeech.types import Role, Segment, TimeRange, Turn

pytest.importorskip("numpy")


def _segs(labels: list[str]) -> list[Segment]:
    return [Segment(TimeRange(10.0 * i, 10.0 * i + 9.0), s) for i, s in enumerate(labels)]


def _turns(labels: list[str], texts: list[str]) -> list[Turn]:
    return [
        Turn(index=i, span=TimeRange(10.0 * i, 10.0 * i + 9.0), speaker=s, role=Role.UNKNOWN, text=t)
        for i, (s, t) in enumerate(zip(labels, texts, strict=True))
    ]


def _cpwer(ref_labels, ref_texts, hyp_labels, hyp_texts) -> float:
    from ctcspeech.metrics import concatenated_minimum_speaker_error_rate

    return concatenated_minimum_speaker_error_rate(
        _segs(ref_labels), ref_texts, _segs(hyp_labels), hyp_texts
    )


def test_phantom_channel_words_are_charged_as_insertions() -> None:
    """2 reference words, both transcribed right, plus 3 words nobody said."""
    score = _cpwer(["S1"], ["hello world"], ["A", "B"], ["hello world", "one two three"])
    assert score == pytest.approx(3 / 2)


def test_over_segmentation_costs_more_than_the_clean_diarization() -> None:
    clean = _cpwer(["S1"], ["please help me today"], ["A"], ["please help me today"])
    split = _cpwer(["S1"], ["please help me today"], ["A", "B"], ["please help me", "today"])
    assert clean == pytest.approx(0.0)
    assert split > clean


def test_attributed_error_never_beats_the_speaker_blind_wer() -> None:
    """cpWER constrains the alignment to speaker channels, so it can only be worse."""
    cases = [
        (["S1"], ["please help me today"], ["A", "B"], ["please help me", "today i am a phantom"]),
        (["S1", "S2"], ["i need a refund", "one moment please"], ["A", "B"], ["i need a refund", "one moment"]),
        (["S1"], ["alpha beta"], ["A"], ["alpha beta gamma delta"]),
    ]
    for ref_labels, ref_texts, hyp_labels, hyp_texts in cases:
        raw = _raw_wer(ref_texts, hyp_texts)
        attributed = _cpwer(ref_labels, ref_texts, hyp_labels, hyp_texts)
        assert attributed >= raw - 1e-9, (ref_texts, hyp_texts, attributed, raw)


def _raw_wer(ref_texts: list[str], hyp_texts: list[str]) -> float:
    from ctcspeech.metrics import word_error_rate

    return word_error_rate(" ".join(ref_texts), " ".join(hyp_texts)).rate


def test_cascade_cost_is_never_negative() -> None:
    """The README's diagnostic: label error can only add to ASR error."""
    report: CascadeReport = cascade_report(
        _turns(["S1"], ["please help me today"]),
        _turns(["A", "B"], ["please help me", "today i am a phantom"]),
    )
    assert report.attributed_wer >= report.raw_wer
    assert report.cascade_cost >= 0.0


def test_a_clean_transcript_still_scores_zero() -> None:
    assert _cpwer(["S1", "S2"], ["one two", "three"], ["A", "B"], ["one two", "three"]) == 0.0
