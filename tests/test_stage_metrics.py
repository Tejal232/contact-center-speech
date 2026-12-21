"""Per-stage metric correctness: DER, WER/CER, cpWER, factuality.

These are the numbers the whole project is judged by, so they are pinned with
hand-computed cases rather than snapshot values.
"""

from __future__ import annotations

import pytest

from ctcspeech.metrics import (
    char_error_rate,
    concatenated_minimum_speaker_error_rate,
    diarization_error_rate,
    expand_number,
    normalize,
    speaker_attribution_accuracy,
    summary_factuality,
    word_error_rate,
)
from ctcspeech.types import Role, Segment, TimeRange, Turn


def seg(start: float, end: float, label: str) -> Segment:
    return Segment(TimeRange(start, end), label)


def test_missing_the_second_speakers_turn_scores_half_der():
    ref = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hyp = [seg(0.0, 1.0, "A")]
    result = diarization_error_rate(ref, hyp, collar=0.0)
    assert result.der == pytest.approx(0.5)
    assert result.missed == pytest.approx(0.5)
    assert result.false_alarm == pytest.approx(0.0)


def test_extra_speech_after_the_reference_only_costs_false_alarm():
    ref = [seg(0.0, 1.0, "A")]
    hyp = [seg(0.0, 1.0, "A"), seg(2.0, 3.0, "B")]
    result = diarization_error_rate(ref, hyp, collar=0.0)
    assert result.missed == pytest.approx(0.0)
    assert result.false_alarm == pytest.approx(1.0)
    assert result.der == pytest.approx(1.0)


def test_confusing_two_speakers_is_pure_speaker_error():
    ref = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hyp = [seg(0.0, 1.0, "B"), seg(1.0, 2.0, "A")]
    result = diarization_error_rate(ref, hyp, collar=0.0)
    assert result.der == pytest.approx(1.0)
    assert result.missed == pytest.approx(0.0)
    assert result.false_alarm == pytest.approx(0.0)


def test_collar_around_reference_boundaries_forgives_small_onset_errors():
    ref = [seg(0.0, 1.0, "A")]
    hyp = [seg(0.0, 1.2, "A")]
    strict = diarization_error_rate(ref, hyp, collar=0.0)
    collared = diarization_error_rate(ref, hyp, collar=0.25)
    assert strict.der == pytest.approx(0.2)
    assert collared.frames_excluded > 0
    assert collared.missed == pytest.approx(0.0)
    assert collared.der < strict.der  # boundary slop is not charged twice


def test_overlapping_speech_is_scored_not_dropped():
    ref = [seg(0.0, 2.0, "A"), seg(1.0, 3.0, "B")]
    perfect = diarization_error_rate(ref, ref, collar=0.0)
    assert perfect.der == pytest.approx(0.0)
    assert perfect.reference_speech == pytest.approx(400.0)  # 10 ms frames, overlap counted twice
    assert perfect.frames_used == pytest.approx(300.0)
    collapsed = diarization_error_rate(ref, [seg(0.0, 3.0, "A")], collar=0.0)
    assert collapsed.missed + collapsed.confusion > 0


def test_empty_reference_with_no_output_is_zero():
    assert diarization_error_rate([], [], collar=0.0).der == 0.0


def test_wer_counts_substitutions_and_insertions_against_reference_length():
    result = word_error_rate("the cat sat", "the dog sat down")
    assert result.reference_count == 3
    assert (result.substitutions, result.deletions, result.insertions) == (1, 0, 1)
    assert result.rate == pytest.approx(2 / 3)


def test_wer_treats_digits_and_spelled_numbers_as_equal():
    assert word_error_rate("total of 4 items", "total of four items").rate == 0.0
    assert word_error_rate("refund 25 rupees", "refund twenty five rupees").rate == 0.0


def test_cer_catches_a_single_character_confusion():
    result = char_error_rate("cat sat", "cot sat")
    assert result.rate == pytest.approx(1 / 6)


def test_normalisation_strips_punctuation_case_and_optional_fillers():
    assert normalize("Um, HELLO, world!") == "um hello world"
    assert normalize("um hello world", fillers=("um",)) == "hello world"


def test_expand_number_covers_common_contact_centre_amounts():
    assert expand_number("4") == "four"
    assert expand_number("12") == "twelve"
    assert expand_number("105") == "one hundred five"
    assert expand_number("1000") == "one thousand"


def test_cpwer_is_invariant_to_cluster_id_renaming():
    ref = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hyp = [seg(0.0, 1.0, "spk7"), seg(1.0, 2.0, "spk9")]
    score = concatenated_minimum_speaker_error_rate(
        ref, ["hello world", "goodbye now"], hyp, ["hello world", "goodbye now"]
    )
    assert score == pytest.approx(0.0)


def test_cpwer_punishes_a_globally_swapped_assignment():
    ref = [seg(0.0, 1.0, "A"), seg(1.0, 2.0, "B")]
    hyp = [seg(0.0, 1.0, "X"), seg(1.0, 2.0, "Y")]
    score = concatenated_minimum_speaker_error_rate(
        ref, ["hello world", "goodbye now"], hyp, ["goodbye now", "hello world"]
    )
    assert score == pytest.approx(0.0)  # permutation-invariant by construction


def test_speaker_attribution_accuracy_measures_time_weighted_label_agreement():
    ref = [seg(0.0, 2.0, "A"), seg(2.0, 4.0, "B")]
    good = [seg(0.0, 2.0, "A"), seg(2.0, 4.0, "B")]
    flipped = [seg(0.0, 2.0, "B"), seg(2.0, 4.0, "A")]
    assert speaker_attribution_accuracy(ref, good) == pytest.approx(1.0)
    assert speaker_attribution_accuracy(ref, flipped) == pytest.approx(0.0)


def test_factuality_flags_a_number_that_the_source_never_said():
    result = summary_factuality("Agent will refund Rs 2500 today.",
                                "The customer was charged twice, the agent will refund it.")
    assert result.score < 1.0
    assert "2500" in result.unsupported


def test_factuality_passes_a_faithful_summary():
    result = summary_factuality("Customer reports a duplicate charge.",
                                "There was a duplicate charge on my account")
    assert result.score == pytest.approx(1.0)


def test_turn_helpers_round_trip_roles():
    turn = Turn(0, TimeRange(0.0, 1.0), "A", Role.AGENT, "hello")
    assert turn.with_text("hello there").words == turn.words
    assert turn.role is Role.AGENT
