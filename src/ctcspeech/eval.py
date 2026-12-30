"""Offline evaluation CLI: DER / WER / CER / cpWER / factuality from files.

Formats are deliberately the boring interchange ones so any dataset loader
(Earnings-22 rich transcription, AMI, VoxConverse RTTM) can emit them without a
bespoke adapter in this repo:

* RTTM     : `SPEAKER <file> 1 <start> <dur> <NA> <NA> <label> <NA> <NA>`
* JSON     : {"call_id": str, "turns": [{"start","end","speaker","text"}]}

Usage:
    python -m ctcspeech.eval --ref data/ref --hyp runs/baseline --collar 0.25
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from ctcspeech.attribution import cascade_report
from ctcspeech.metrics import (
    char_error_rate,
    concatenated_minimum_speaker_error_rate,
    diarization_error_rate,
    relabel,
    speaker_attribution_accuracy,
    speaker_label_mapping,
    summary_factuality,
    word_error_rate,
)
from ctcspeech.types import Role, Segment, TimeRange, Turn


def parse_rttm(lines: Sequence[str]) -> dict[str, list[Segment]]:
    """Group RTTM lines by recording id. Blank and `;;;` comment lines ignored."""
    out: dict[str, list[Segment]] = {}
    for line in lines:
        row = line.strip()
        if not row or row.startswith(";;;"):
            continue
        parts = row.split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        rec, start, dur, label = parts[1], float(parts[3]), float(parts[4]), parts[7]
        out.setdefault(rec.replace("/", "_").lower(), []).append(
            Segment(TimeRange(start, start + dur), label))
    return out


def load_turns(path: Path) -> dict[str, list[Turn]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload if isinstance(payload, list) else payload.get("turns", [])
    key = payload.get("call_id", path.stem) if isinstance(payload, dict) else path.stem
    turns = [
        Turn(index=i, span=TimeRange(float(t["start"]), float(t["end"])),
             speaker=str(t["speaker"]), role=Role(t.get("role", "unknown")),
             text=str(t.get("text", "")))
        for i, t in enumerate(items)
    ]
    return {key: turns}


def score_call(ref: list[Segment], hyp: list[Segment], ref_turns: list[Turn],
               hyp_turns: list[Turn], *, collar: float = 0.25) -> dict[str, float | None]:
    """One call, every stage. `ref`/`hyp` are speaker spans; the turns carry text.

    Cluster ids are anonymous, so the hypothesis is mapped onto the reference
    labels first (the md-eval convention): `der` then measures segmentation and
    confusion, not whether the diarizer happened to call the agent `S1`.

    `summary_factuality` is null when no hypothesis turn carried text. Nothing was
    written, so nothing was graded - a different fact from "the summary is faithful",
    and the caller must not be able to confuse the two by averaging them.
    """
    mapping = speaker_label_mapping(ref, hyp)
    hyp_named = relabel(hyp, mapping)
    der = diarization_error_rate(ref, hyp_named, collar=collar)
    ref_text = " ".join(t.text for t in ref_turns)
    hyp_text = " ".join(t.text for t in hyp_turns)
    wer = word_error_rate(ref_text, hyp_text)
    cer = char_error_rate(ref_text, hyp_text)
    cp = concatenated_minimum_speaker_error_rate(
        ref, [t.text for t in ref_turns],
        [Segment(t.span, mapping.get(t.speaker, t.speaker)) for t in hyp_turns],
        [t.text for t in hyp_turns])
    report = cascade_report(ref_turns, hyp_turns)
    facts = [summary_factuality(t.text, ref_text).score for t in hyp_turns if t.text.strip()]
    return {
        "der": der.der, "missed": der.missed, "false_alarm": der.false_alarm,
        "speaker_confusion": der.confusion,
        "sar": speaker_attribution_accuracy(ref, hyp_named),
        "wer": wer.rate, "cer": cer.rate, "cpwer": cp,
        "cascade_cost": report.cascade_cost, "summary_factuality":
            statistics.fmean(facts) if facts else None,
    }


def aggregate(rows: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    """Mean over the calls where each metric was actually measurable.

    A metric can be unmeasurable on a call (no hypothesis text to grade). Averaging that
    as a perfect score lets system failures lift the reported number, so those rows are
    skipped and `<key>_n` records how many calls the mean is over.
    """
    if not rows:
        return {}
    out: dict[str, float | None] = {}
    for key in rows[0]:
        measured = [r[key] for r in rows if r.get(key) is not None]
        out[key] = round(statistics.fmean(measured), 4) if measured else None
        if len(measured) != len(rows):
            out[f"{key}_n"] = len(measured)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ctcspeech.eval")
    ap.add_argument("--ref", type=Path, required=True, help="dir of reference RTTM/JSON")
    ap.add_argument("--hyp", type=Path, required=True, help="dir of system output JSON")
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    rows: list[dict[str, float]] = []
    for ref_json in sorted(args.ref.glob("*.json")):
        hyp_json = args.hyp / ref_json.name
        if not hyp_json.exists():
            print(f"skip {ref_json.name}: no hypothesis", file=sys.stderr)
            continue
        ref_turns_map = load_turns(ref_json)
        hyp_turns_map = load_turns(hyp_json)
        name = next(iter(ref_turns_map))
        ref_turns = ref_turns_map[name]
        hyp_turns = hyp_turns_map[next(iter(hyp_turns_map))]
        rttm = args.ref / (ref_json.stem + ".rttm")
        ref = parse_rttm(rttm.read_text(encoding="utf-8").splitlines()) if rttm.exists() else {}
        key = next(iter(ref), name)
        # no RTTM alongside the JSON: the reference turn boundaries are the spans
        ref_segs = ref.get(key) or [Segment(t.span, t.speaker) for t in ref_turns]
        rows.append(score_call(ref_segs, [Segment(t.span, t.speaker) for t in hyp_turns],
                               ref_turns, hyp_turns, collar=args.collar))
    summary = aggregate(rows)
    out = {"calls": len(rows), "per_call": rows, "mean": summary}
    text = json.dumps(out, indent=2)
    if args.json_out:
        args.json_out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if rows else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
