# Evaluation plan

Every function named here exists in `src/ctcspeech/` and is covered by `tests/`.
Targets are **targets**, not achieved results: this repo ships the measurement
apparatus and the plan, and the numbers come from running it on real audio.

## Protocol

```
python -m ctcspeech.eval --ref data/ref --hyp runs/baseline --collar 0.25 --json-out report.json
```

`eval.main` pairs each `data/ref/<call>.json` with `runs/baseline/<call>.json`,
skips a call with no hypothesis (reported, not silently dropped), and prints
per-call rows plus an aggregate. If an `<call>.rttm` sits beside the JSON, real
reference boundaries are used; otherwise the reference turn spans stand in, which
is what keeps the DER floor honest about turn segmentation rather than hiding it.

## Diarization

`metrics.diarization_error_rate` is frame-based: `_frame_labels` rasterises
segments at `frame_s`, and DER is `(missed + false_alarm + confusion) / reference
frames` at a 0.25 s collar. `DerResult` reports the three components separately,
because a single DER number hides whether the system is dropping speech or
swapping identities.

`metrics.speaker_label_mapping` and `relabel` resolve the permutation problem:
`S1` in the reference is not `spk0` in the hypothesis, so labels are matched before
scoring rather than compared lexically.

`metrics.speaker_attribution_accuracy` scores the role assignment
(`attribution.map_roles`) rather than raw cluster identity, which is what an agent
actually cares about.

## Transcription

`word_error_rate` and `char_error_rate` both route through `edit_ops`, so WER, CER
and their counts come from one alignment implementation and cannot disagree.

`normalize` with `spelled_numbers=True` is the substantive choice: `expand_number`
rewrites a spoken "nine nine nine one two three four five six seven" into one
token. Without it, a single dictated phone number produces ten edit errors and the
metric measures orthography instead of accuracy. Numbers are exactly where
contact-centre ASR fails and exactly where naive WER refuses to show it.

Code-switched speech is reported apart from monolingual WER. Mixing them lets a
large monolingual set hide a catastrophic code-switch subset.

## Cascade

`concatenated_minimum_speaker_error_rate` (cpWER) and plain WER are reported
together: `cpWER - WER` is the attribution penalty, isolating error caused by
attaching correct words to the wrong speaker. `attribution.cascade_report` gives
the boundary-caused share of total error, which is the number that decides whether
to improve the ASR or the diarizer.

## Summarization

`summary_factuality` returns lexical grounding plus numeric precision: every
number in a summary must appear in the source. That is a cheap mechanical gate
that catches the failure mode most likely to embarrass a deployed call summary.
`time_weighted_error` weights turn error by duration so a 30-second garbled stretch
is not outvoted by many short clean turns.

Human grading of supported / unsupported / contradicted is the arbiter; the
automatic scores are screens, not substitutes.

## Latency and load

`pipeline.LatencyMeter` supplies `p50`/`p95` per stage, `real_time_factor`, and
`turn_latency_p95`. Streaming is measured as time from end-of-speech to `FINAL`,
not request round-trip, which is the user-visible quantity.

## Success targets

| metric | target |
| --- | --- |
| collared DER | <= 12 % |
| accented-English WER | <= 12 % |
| code-switch WER | <= 25 % |
| cascade cost | <= 15 % |
| PII recall | >= 99 % at <= 3 % false positives |
| unsupported summary rate | <= 8 % |
| p95 turn latency | <= 1.5 s at RTF <= 0.5 |

PII recall is the gate that dominates: a summarizer that misses one national ID in
stored text is not compensated by a good DER. `fail_closed` redaction is the
engineering answer, and the recall/false-positive pair is the measurement that
shows whether it is working.

## Error analysis

Sliced, never aggregated: accent, overlap seconds, turn length, code-switch
density. `attribution.review_queue` exports low-confidence turns to seed the next
labeling batch, so analysis feeds data collection rather than ending in a slide.
