"""A correct speaker attribution must not be taxed for where the diarizer cut turns.

`speaker_attribution_accuracy` documents itself as "fraction of reference speech
seconds whose hypothesis label agrees", and `eval.score_call` publishes it next to
DER as the stricter stage-3 number. It scored per reference segment using only the
single largest-overlapping hypothesis segment, so an agent turn emitted as three
contiguous, correctly-labelled pieces was credited for one of them.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from ctcspeech.eval import score_call
from ctcspeech.metrics import speaker_attribution_accuracy
from ctcspeech.types import Role, Segment, TimeRange, Turn


def seg(start: float, end: float, speaker: str) -> Segment:
    return Segment(TimeRange(start, end), speaker)


def turn(index: int, start: float, end: float, speaker: str, text: str, role: Role = Role.UNKNOWN) -> Turn:
    return Turn(index=index, span=TimeRange(start, end), speaker=speaker, role=role, text=text)


REFERENCE = [seg(0.0, 6.0, "A"), seg(6.0, 9.0, "B")]
REF_TURNS = [
    turn(0, 0.0, 6.0, "A", "agent words here", Role.AGENT),
    turn(1, 6.0, 9.0, "B", "customer words", Role.CUSTOMER),
]


def test_split_but_correct_attribution_scores_full():
    """One label, contiguous pieces, no audio error: the reference is fully attributed."""
    whole = [seg(0.0, 6.0, "X"), seg(6.0, 9.0, "Y")]
    split = [seg(0.0, 2.0, "X"), seg(2.0, 4.0, "X"), seg(4.0, 6.0, "X"), seg(6.0, 9.0, "Y")]
    assert speaker_attribution_accuracy(REFERENCE, whole) == pytest.approx(
        speaker_attribution_accuracy(REFERENCE, split)
    )


def test_granularity_of_segmentation_does_not_move_the_score():
    """The same labels cut at 1s, 2s or 3s must be indistinguishable."""
    ref = [seg(0.0, 9.0, "A"), seg(9.0, 12.0, "B")]
    scores = set()
    for piece in (1, 2, 3):
        cuts = [float(s) for s in range(0, 9, piece)] + [9.0]
        hyp = [seg(lo, hi, "A") for lo, hi in pairwise(cuts)]
        hyp.append(seg(9.0, 12.0, "B"))
        scores.add(round(speaker_attribution_accuracy(ref, hyp), 9))
    assert scores == {1.0}


def test_shipped_eval_row_agrees_with_der_on_a_split_call():
    """`der 0.0` and `sar 0.5556` on the same call is the contradiction this fixes."""
    split = [seg(0.0, 2.0, "X"), seg(2.0, 4.0, "X"), seg(4.0, 6.0, "X"), seg(6.0, 9.0, "Y")]
    hyp_turns = [
        turn(0, 0.0, 2.0, "X", "agent words"),
        turn(1, 2.0, 4.0, "X", "words"),
        turn(2, 4.0, 6.0, "X", "here"),
        turn(3, 6.0, 9.0, "Y", "customer words"),
    ]
    row = score_call(REFERENCE, split, REF_TURNS, hyp_turns)
    assert row["der"] == pytest.approx(0.0)
    assert row["speaker_confusion"] == pytest.approx(0.0)
    assert row["sar"] == pytest.approx(1.0)


def test_a_majority_wrong_label_still_scores_zero():
    """Crediting the split must not turn into crediting a hedged or wrong label."""
    ref = [seg(0.0, 6.0, "A")]
    mostly_wrong = [seg(0.0, 5.0, "X"), seg(5.0, 6.0, "A")]
    assert speaker_attribution_accuracy(ref, mostly_wrong) == pytest.approx(1.0 / 6.0)


def test_hedged_double_label_is_not_credited():
    """Claiming both speakers for every second is a confusion, not an attribution."""
    ref = [seg(0.0, 6.0, "A"), seg(6.0, 9.0, "B")]
    hedged = [seg(0.0, 9.0, "A"), seg(0.0, 9.0, "B")]
    assert speaker_attribution_accuracy(ref, hedged) == pytest.approx(0.0)


def test_missing_speech_is_not_attributed():
    """Seconds the diarizer never emitted cannot count as correctly attributed."""
    ref = [seg(0.0, 6.0, "A")]
    partial = [seg(0.0, 3.0, "A")]
    assert speaker_attribution_accuracy(ref, partial) == pytest.approx(0.5)
