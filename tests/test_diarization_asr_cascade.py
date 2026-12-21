"""Diarization -> ASR cascade behaviour.

The property under test is the one that separates a speaker-attributed
transcript from a plain one: a wrong or missing speaker label must not silently
move a customer's sentence into the agent's column, and when it does happen the
metrics have to show it.
"""

from __future__ import annotations

from ctcspeech.attribution import (
    UNKNOWN_SPEAKER,
    ConfidenceThreshold,
    assign_words,
    cascade_report,
    coalesce_speaker_spans,
    map_roles,
    resegment,
    review_queue,
)
from ctcspeech.types import Role, Segment, TimeRange, Turn, Word


def seg(start: float, end: float, label: str) -> Segment:
    return Segment(TimeRange(start, end), label)


def word(start: float, end: float, text: str) -> Word:
    return Word(TimeRange(start, end), text)


def test_a_word_is_labelled_by_the_turn_it_acoustically_falls_in(word_stream):
    turns = [seg(0.2, 2.8, "S1"), seg(3.0, 6.4, "S2")]
    attributed = assign_words(word_stream, turns)
    assert [a.speaker for a in attributed] == ["S1", "S1", "S2", "S2", "S2"]
    # the last word spills past the diarized segment, so it is snapshotted rather
    # than claimed as an exact overlap
    assert [a.attribution for a in attributed] == ["exact"] * 4 + ["nearest"]


def test_a_word_in_a_diarization_gap_is_never_attributed_by_guessing(word_stream):
    attributed = assign_words([word(20.0, 20.4, "hello")], [seg(0.2, 2.8, "S1")])
    assert attributed[0].speaker == UNKNOWN_SPEAKER
    assert attributed[0].attribution == "unresolved"


def test_a_word_just_outside_a_turn_is_snapshotted_and_marked_nearest():
    attributed = assign_words([word(6.2, 6.4, "refund")],
                              [seg(0.2, 2.8, "S1"), seg(6.6, 9.0, "S1")], max_gap=0.4)
    assert attributed[0].speaker == "S1"
    assert attributed[0].attribution == "nearest"


def test_a_word_beyond_the_snapshots_window_stays_unresolved():
    attributed = assign_words([word(5.0, 5.2, "refund")],
                              [seg(0.2, 2.8, "S1"), seg(6.6, 9.0, "S1")], max_gap=0.4)
    assert attributed[0].attribution == "unresolved"
    assert attributed[0].speaker == UNKNOWN_SPEAKER


def test_an_unstable_speaker_label_is_demoted_instead_of_committed(word_stream):
    turns = [seg(0.2, 2.8, "S1"), seg(3.0, 6.4, "S2")]
    attributed = assign_words(word_stream, turns, policy=ConfidenceThreshold(0.5),
                              confidences={"S1": 0.2, "S2": 0.9})
    assert [a.speaker for a in attributed] == [
        UNKNOWN_SPEAKER, UNKNOWN_SPEAKER, "S2", "S2", "S2"]
    assert all(a.attribution == "rejected" for a in attributed if a.speaker == UNKNOWN_SPEAKER)


def test_resegment_splits_one_asr_segment_at_the_speaker_change():
    words = [word(0.5, 0.9, "i"), word(1.0, 1.4, "need"), word(1.5, 1.9, "a"),
             word(3.1, 3.5, "refund"), word(3.6, 4.0, "today")]
    turns = resegment(assign_words(words, [seg(0.2, 2.0, "S1"), seg(3.0, 4.5, "S2")]))
    assert [(t.speaker, t.text) for t in turns] == [
        ("S1", "i need a"), ("S2", "refund today")]
    assert turns[1].start == 3.1 and turns[1].end == 4.0


def test_resegment_cuts_a_long_monologue_so_latency_stays_bounded():
    words = [word(i * 1.0, i * 1.0 + 0.9, f"w{i}") for i in range(30)]
    turns = resegment(assign_words(words, [seg(0.0, 30.0, "S1")]), max_turn_s=5.0)
    assert len(turns) == 6
    assert all(t.duration <= 5.0 + 1e-9 for t in turns)


def test_a_missed_boundary_inflates_attributed_error_but_not_raw_error():
    reference = [Turn(0, TimeRange(0.0, 2.0), "A", Role.AGENT, "a b"),
                 Turn(1, TimeRange(2.0, 4.0), "C", Role.CUSTOMER, "c d")]
    system = [Turn(0, TimeRange(0.0, 4.0), "A", Role.UNKNOWN, "a b c d")]
    report = cascade_report(reference, system)
    assert report.raw_wer == 0.0            # every word was recognised correctly
    assert report.attributed_wer == 1.0     # but none landed on the right speaker
    assert report.cascade_cost == 1.0


def test_correct_diarization_adds_no_cost_on_top_of_the_asr_error():
    reference = [Turn(0, TimeRange(0.0, 2.0), "A", Role.AGENT, "a b"),
                 Turn(1, TimeRange(2.0, 4.0), "C", Role.CUSTOMER, "c d")]
    system = [Turn(0, TimeRange(0.0, 2.0), "X", Role.UNKNOWN, "a b e"),
              Turn(1, TimeRange(2.0, 4.0), "Y", Role.UNKNOWN, "c d")]
    report = cascade_report(reference, system)
    assert report.cascade_cost == 0.0
    assert report.attributed_wer > 0.0      # the ASR slip is still visible


def test_unresolved_turns_are_queued_for_human_review(word_stream):
    attributed = assign_words([word(20.0, 20.4, "hello")], [seg(0.2, 2.8, "S1")])
    turns = resegment(attributed)
    assert turns[0].speaker == UNKNOWN_SPEAKER
    assert [t.speaker for t in review_queue(turns)] == [UNKNOWN_SPEAKER]


def test_roles_are_bound_from_call_evidence():
    turns = [Turn(0, TimeRange(0.0, 5.0), "S1", Role.UNKNOWN, "long agent side"),
             Turn(1, TimeRange(5.0, 6.0), "S2", Role.UNKNOWN, "short"),
             Turn(2, TimeRange(6.0, 7.0), UNKNOWN_SPEAKER, Role.UNKNOWN, "gap")]
    bound = map_roles(turns, [])
    assert [t.role for t in bound] == [Role.AGENT, Role.CUSTOMER, Role.UNKNOWN]
    explicit = map_roles(turns, ["S2"])
    assert [t.role for t in explicit] == [Role.CUSTOMER, Role.AGENT, Role.UNKNOWN]


def test_speaker_spans_are_coalesced_for_the_summarizer():
    turns = [Turn(0, TimeRange(0.0, 1.0), "S1"), Turn(1, TimeRange(1.4, 2.0), "S1"),
             Turn(2, TimeRange(9.0, 10.0), "S1")]
    spans = coalesce_speaker_spans(turns, max_gap=0.5)
    assert len(spans["S1"]) == 2
    assert spans["S1"][0].start == 0.0 and spans["S1"][0].end == 2.0
