"""An empty summary was reported as perfectly factual, on every report path.

`summary_factuality` returns 1.0 for text that contains no checkable claims, which is
right about the text but wrong about the situation: an empty summary has not been graded
at all. Both report paths turned that into a perfect score. `ExtractiveSummarizer` wrote
`factuality=... if body else 1.0` even though `types.Summary.factuality` and the API's
`SummaryOut` are both `float | None` -- the "not measured" value existed and was never
emitted -- so `/analyze` certified a call with zero characters, `per_call_digest` folded
it into `min_factuality` via `or 1.0`, and the offline eval mean *rose* when more calls
failed: on a two-call set where the graded call scored 0.5, the silent call's phantom 1.0
moved the reported `mean.summary_factuality` from 0.5 to 0.75.
"""

from __future__ import annotations

import json
from pathlib import Path

from ctcspeech.eval import aggregate, main, score_call
from ctcspeech.summarizer import ExtractiveSummarizer, per_call_digest
from ctcspeech.types import Role, Summary, TimeRange, Turn

REF_TURNS = [
    Turn(0, TimeRange(0.0, 6.0), "C", Role.CUSTOMER, "I was charged twice for order 4521"),
    Turn(1, TimeRange(6.0, 12.0), "A", Role.AGENT, "Agent will refund 2500 rupees today"),
]
# A summary carrying one number that is not in the source: genuinely graded, genuinely 0.5.
GRADED = [Turn(0, TimeRange(0.0, 12.0), "A", Role.AGENT,
               "Duplicate charge on order 4521, refund of 900 promised")]
# The pipeline produced no text at all - nothing was ever written, so nothing was checked.
SILENT = [Turn(0, TimeRange(0.0, 12.0), "A", Role.AGENT, "   ")]


def _segs(turns: list[Turn]) -> list:
    from ctcspeech.types import Segment

    return [Segment(t.span, t.speaker) for t in turns]


def test_a_summary_with_no_text_has_no_factuality_score():
    summary = ExtractiveSummarizer(2).summarize(SILENT, speaker="A", role=Role.AGENT)
    assert summary.text == ""
    assert summary.factuality is None


def test_the_call_digest_does_not_certify_an_ungraded_summary():
    summary = ExtractiveSummarizer(2).summarize(SILENT, speaker="A", role=Role.AGENT)
    assert per_call_digest([summary])["min_factuality"] is None


def test_ungraded_summaries_are_skipped_rather_than_raising_the_worst_case():
    """The graded rows are the number an operator should see, not a padded 1.0.

    Explicit `Summary` objects rather than `ExtractiveSummarizer` output: the extractive
    baseline grades its own picked sentences, so it is 1.0 by construction (its documented
    role is a floor, not a measurement).
    """
    graded = Summary(speaker="A", role=Role.AGENT, text="Refund of 900 promised",
                     turn_indexes=(0,), model="extractive", factuality=0.5)
    silent = ExtractiveSummarizer(1).summarize(SILENT, speaker="A", role=Role.AGENT)
    digest = per_call_digest([graded, silent])
    assert digest["min_factuality"] == 0.5
    assert digest["summaries_graded"] == 1


def test_score_call_leaves_an_ungraded_call_out_of_the_metric():
    row = score_call(_segs(REF_TURNS), _segs(SILENT), REF_TURNS, SILENT)
    assert row["summary_factuality"] is None
    assert row["wer"] == 1.0, "the call is still scored as a total error everywhere else"


def test_the_mean_averages_only_measured_calls():
    rows = [{"wer": 0.5, "summary_factuality": 0.5}, {"wer": 1.0, "summary_factuality": None}]
    mean = aggregate(rows)
    assert mean["summary_factuality"] == 0.5
    assert mean["summary_factuality_n"] == 1
    assert mean["wer"] == 0.75
    assert "wer_n" not in mean


def test_a_key_with_no_measurable_call_is_null_not_one():
    assert aggregate([{"summary_factuality": None}])["summary_factuality"] is None


def test_the_cli_reports_the_silent_call_as_ungraded(tmp_path: Path, monkeypatch, capsys):
    """The shipped path: `python -m ctcspeech.eval` over a ref/hyp directory pair."""
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.mkdir()
    hyp.mkdir()

    def dump(path: Path, turns: list[Turn]) -> None:
        path.write_text(json.dumps({"call_id": path.stem, "turns": [
            {"start": t.span.start, "end": t.span.end, "speaker": t.speaker, "text": t.text}
            for t in turns]}), encoding="utf-8")

    for name, turns in (("c1", GRADED), ("c2", SILENT)):
        dump(ref / f"{name}.json", REF_TURNS)
        dump(hyp / f"{name}.json", turns)
    monkeypatch.chdir(tmp_path)
    main(["--ref", str(ref), "--hyp", str(hyp)])
    printed = json.loads(capsys.readouterr().out)
    assert printed["per_call"][1]["summary_factuality"] is None
    assert printed["mean"]["summary_factuality"] == 0.5
    assert printed["mean"]["summary_factuality_n"] == 1
