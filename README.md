# ctcspeech — streaming diarization, ASR and turn summaries for contact centres, with PII that never reaches storage

One-line pitch: a CPU-testable, open-weights-only pipeline that turns a live call into speaker-labelled, redacted, summarised text inside a one-second budget — and measures each stage separately, so you know which one is lying.

## Problem statement, target user, business impact

Contact centres record millions of minutes a month that nobody reads. QA samples 1–2 % of calls, compliance review is retrospective, and "why did this customer churn" is answered by anecdote. The artefacts an LLM needs — who spoke, what they said, what was agreed — are exactly the pieces that break on telephone audio.

Three failures make this hard in production, and all three are modelled explicitly here:

1. **The diarization–ASR cascade.** A wrong speaker boundary splits one utterance across two turns. WER barely moves, but every downstream number ("agent offered refund, customer escalated") is wrong. Reporting DER and WER separately never attributes cost to the handoff, so `ctcspeech.attribution.cascade_report` computes a `cascade_cost` that isolates boundary damage from decoder damage.
2. **Code-switched and accented speech.** Tier-1/2 Indian, Gulf and SEA queues mix English with Hindi, Tamil, Tagalog or Arabic inside one turn, over an 8 kHz line resampled to 16 kHz. Monolingual Whisper degrades at switch points, and diarization confidence drops where accents are heaviest.
3. **PII.** Card and phone numbers arrive as text spelled out in digit runs ("nine nine nine one two three…"). Redaction must happen before persistence, not before display, and must cover the audio too, because the recording is the liability.

**Target user:** the platform/ML engineer at a BPO, fintech support org or CCaaS integrator who must ship call analytics on self-hosted or in-region infrastructure, cannot send audio to a per-minute API, and answers to a data-protection officer.

**Business impact:** full-coverage QA instead of 1–2 % sampling, automated scanning for the findings that draw fines (card data, identity data, unverified disclosure), and coaching signals keyed to speaker turns.

## Why this is L4-level

An L4 project is judged on whether the author finds the failure mode the benchmark hides. Three things here are not "wire up three models":

- **The cascade is instrumented, not assumed.** `DER`, `cpWER`, `cascade_cost` and `SAR` are reported per call, so a regression pins to a stage instead of to "the model got worse".
- **Compliance is an architectural invariant.** `SpeechPipeline._publish` runs `redact_turn` before any `Sink.write`, and `redaction.fail_closed=True` drops the turn rather than storing an unverified one — asserted by a test, not a design-doc paragraph.
- **Streaming is a first-class contract.** Partials and finals share one `PartialTracker` commitment rule, and turns are re-derived from word timestamps every cycle, so a boundary error stays inside one turn.

## Datasets

No dataset here is invented; every entry is one you can download today.

| Dataset | Use | Notes |
|---|---|---|
| Earnings-22 (rev dotcom `speech-datasets`, lhotse recipe) | Diarization + long-form ASR on real multi-speaker calls | ~119 h English earnings calls, rich transcription with turns; closest proxy for a conference bridge |
| AMI Meeting Corpus (headset + microphone) | Segmentation and overlap baselines | Far-field crosstalk; `parse_rttm` ingests its RTTMs |
| AliMeeting (OpenSLR 119) | Multi-speaker meeting diarization/ASR | Overlap-heavy boundary stress test |
| VoxConverse | Pure diarization | Moves DER without touching ASR |
| Multilingual & code-switching ASR Challenge, sub-task 2 (OpenSLR 104) | Hindi-English, Bengali-English CS ASR | Spoken-tutorial domain, free |
| Hindi-English code-switching corpus (IIT Guwahati, arXiv:1810.00662) | Switch-point WER, CS-bigram accuracy | Controlled speaker variation |
| Mozilla Common Voice (accented subsets) | Accented-English WER/CER slices | CC0, filterable by accent |
| In-house synthetic call set (week 2) | Summarisation + PII recall | Digit/IBAN spans injected into real transcripts |

## Labeling plan

Two tracks, because acoustic labels and summary labels cost very different money.

- **Acoustic-linguistic (weeks 2–3).** 150 consented or public calls of 8–12 min, annotated in ELAN or Label Studio: speaker segments (RTTM), verbatim text with a language tag per token, PII spans with category. Two annotators, 25 % overlap; targets are Cohen's kappa ≥ 0.75 on speaker labels and span-level PII F1 ≥ 0.90. Disagreements are adjudicated once and frozen as `gold-v1`, never trained on.
- **Summary (weeks 3–4).** 200 calls get a human outcome summary — intent, action, commitment, risk flag — graded supported / unsupported / contradicted against the transcript, the three-way signal `summary_factuality` approximates lexically. Agreement on the unsupported rate gates trust in model summaries.

Roughly 30 annotator-hours, on public corpora, so the numbers stay reproducible.

## System architecture

```mermaid
flowchart LR
  A[Telephony / recording ingest<br/>8-16 kHz mono PCM] --> B[audio.decode + resample<br/>VadState gate, ChunkClock]
  B --> C{Diarizer protocol<br/>pyannote community-1<br/>or streaming Sortformer}
  C -->|settled + active segments| D[ASR window decoder<br/>faster-whisper + left context]
  D --> E[PartialTracker<br/>commit stable prefix]
  E --> F[assign_words + resegment<br/>ConfidenceThreshold policy]
  F -->|FINAL turn| G[pii.redact_turn<br/>fail_closed]
  G -->|clean turn| H[summarizer<br/>extractive / Qwen2.5 int8]
  G --> I[(Postgres or InMemorySink<br/>redacted record)]
  H --> I
  F -->|PARTIAL + FINAL events| J[FastAPI /v1/stream WebSocket]
  B --> K[mask_audio_frames] --> L[(masked archive only)]
  I --> M[/v1/audit/:call_id/]
  H -.RTF over limit.-> N[shed summarizer, keep transcript]
  I --> O[/metrics: calls, turns, redactions/]
```

`api.py` is a thin transport: `create_app(settings, factory)` injects a fully wired pipeline, so tests run the real orchestration with scripted fakes on CPU while deployment swaps in GPU adapters without touching HTTP code.

## Tech stack

Python 3.11+, FastAPI + uvicorn WebSockets, pydantic v2 / pydantic-settings behind a `CCS_*` env prefix, NumPy, Redis for live-partial fan-out, SQLAlchemy 2 + Postgres for records and audit, orjson on the hot path, pytest + httpx, ruff and strict mypy, Docker Compose for the local stack. GPU weights (`torch`, `pyannote.audio`, NeMo, faster-whisper, vLLM) are an optional extra: the package imports and the suite passes with none installed.

## Models, baselines, and rationale for each

- **Diarization: `pyannote/speaker-diarization-community-1`** as primary — the only openly-licensed model competitive with commercial diarizers on telephone overlap. **`nvidia/diar_streaming_sortformer_4spk-v2`** is the streaming alternative: a 4-speaker cap matches reality (agent, customer, transfer) and skips re-clustering. **`OracleDiarizer`** prices the cascade: run the pipeline twice, once with reference segments, and the delta is diarization's alone.
- **ASR: `Systran/faster-whisper-large-v3`** via CTranslate2 int8/float16 for multilingual and code-switched coverage that still runs on CPU, with **`deepdml/faster-whisper-large-v3-turbo-ct2`** as the latency fallback.
- **Summarisation: `ExtractiveSummarizer`** first (zero hallucination floor, free), then **`Qwen/Qwen2.5-7B-Instruct`** int8 or vLLM — strong multilingual instruction following at a size that fits one T4.
- **PII: deterministic regex plus Luhn, IBAN checks and spoken-digit normalisation** in `pii.py`, Presidio/spaCy NER optional for names. Deterministic first: recall on numbers must not depend on a model update.

## Evaluation metrics, error analysis, success targets

`python -m ctcspeech.eval --ref data/ref --hyp runs/baseline --collar 0.25 --json-out report.json` emits per-call and mean rows.

- **Diarization:** DER at a 0.25 s collar, split into missed / false-alarm / confusion, plus speaker attribution accuracy.
- **ASR:** WER and CER with spelled-number normalisation (a spoken "9991234567" is one token, not ten errors); code-switch WER reported apart from monolingual WER.
- **Cascade:** `cpWER` minus WER is the attribution penalty; `cascade_cost` is the boundary-caused share of total error.
- **Summary:** lexical factuality plus human supported/unsupported/contradicted grading, and numeric precision (every number in a summary must exist in the source).
- **Targets, not results:** collared DER ≤ 12 %, accented-English WER ≤ 12 %, code-switch WER ≤ 25 %, cascade_cost ≤ 15 %, PII recall ≥ 99 % at ≤ 3 % false positives, unsupported-rate ≤ 8 %, p95 turn latency ≤ 1.5 s at RTF ≤ 0.5.

Error analysis is sliced, not aggregated: accent, overlap seconds, turn length, code-switch density, and a `review_queue` of low-confidence turns that feeds the next labeling batch.

## Deployment design (latency, cost, scaling, monitoring)

Budgets live in `LatencySettings`: 240 ms chunks, 1.5 s left context, partials after 0.6 s, 0.7 s endpoint silence, 1.5 s finalize budget, RTF limit 0.5. Degradation is ordered — the summariser sheds first, diarization and redaction never.

Scaling is per-connection: one `SpeechPipeline` per WebSocket, `max_concurrent_calls` gates admission, Redis holds live partials so a dashboard reconnect never re-decodes. **$0 compute means no GPU service runs locally** — on a laptop the diarizer and ASR are scripted fakes and the suite runs on CPU. The free GPU path is explicit: Kaggle Notebooks (~30 h/week of T4), Colab T4 (capped weekly), and Hugging Face ZeroGPU for minute-scale A100-class bursts — enough to score a held-out slice, not a 500-call sweep.

Postgres, Redis and the API run in Docker Compose on your machine for free. AWS stays optional and appears twice: S3 for cold archive of masked audio, SQS for a durable queue. Accounts created **before** 15 Jul 2025 keep the classic ceilings (S3 5 GB standard plus 20 000 GET / 2 000 PUT, SQS 1 M requests/month, for 12 months); accounts created **after** it get up to **$200 in credits over 6 months** instead, so AWS use is budgeted against the credit balance with a $0-threshold alarm, and `s3_bucket=""` keeps everything on disk. Monitoring is `/metrics` (`ctcs_calls_total`, `ctcs_turns_total`, `ctcs_redactions_total`) plus Prometheus/Grafana in week 5, alerting on RTF drift, rising `unstable_words`, and any redaction exception — an incident, not a warning.

## Risks, failure modes, mitigations

- **Silent diarization drift:** settled spans are never relabelled, `ConfidenceThreshold` sends uncertain turns to `UNKNOWN_SPEAKER` and the review queue, `OracleDiarizer` is the nightly control.
- **PII leak:** redaction before sink, `fail_closed` drops rather than stores, the upload is unlinked in the request `finally`, audio spans are blanked, and a test asserts a phone number never appears in a stored record.
- **Latency collapse:** RTF-based shedding, bounded decode window, admission control.
- **Code-switch mis-detection:** `looks_code_switched` forces the multilingual model for that call.
- **Hallucinated summaries:** extractive default, numeric checks block a summary, factuality logged per turn.
- **Gated weights or licence drift:** model ids are config fields and CI runs the fake path, so a gated download cannot break the build.

## Week-by-week plan (1-5)

1. **Skeleton and invariants.** Types, config, audio decode, scripted fakes, pipeline ordering, API transport; suite green on CPU with zero weights.
2. **Cascade isolation.** `assign_words`, `resegment`, `cascade_report`, oracle vs pyannote on Earnings-22 and AMI slices; freeze `gold-v1`.
3. **Real backends, streaming ASR.** faster-whisper windowing, `PartialTracker` stability, `unstable_words` telemetry, code-switch and accent slices scored apart.
4. **Redaction and summarisation.** PII detectors, audio masking, extractive baseline, Qwen int8, factuality gate in `eval`.
5. **Serving and observability.** Redis fan-out, Postgres sink, Prometheus `/metrics`, Grafana board, one-command Compose, CI with ruff/mypy/pytest.

## Repository layout

```
src/ctcspeech/
  audio.py         decode, resample, VAD gate, chunk clock
  types.py         TimeRange, Segment, Word, Turn, Redaction, Summary, CallRecord
  config.py        Latency/Model/Redaction settings, CCS_* env
  diarization.py   Diarizer protocol + pyannote, Sortformer, oracle, fake
  asr.py           Transcriber protocol + faster-whisper, PartialTracker
  attribution.py   assign_words, resegment, cascade_report, review_queue
  pii.py           detection, redact_turn, mask_audio_frames
  summarizer.py    extractive + local causal (Qwen) + per-call digest
  pipeline.py      SpeechPipeline orchestration, sinks, LatencyMeter
  metrics.py       DER/WER/CER/cpWER/SAR/factuality
  eval.py          offline scoring CLI (RTTM + JSON)
  api.py           FastAPI transport, WebSocket, /metrics, /v1/audit
tests/             cascade, pii-never-stored, streaming, stage metrics, serving
docs/              architecture.md, evaluation-plan.md
Dockerfile  docker-compose.yml  Makefile  .env.example  requirements.txt
```

## Resume bullets

- Building an open-weights streaming diarization → ASR → summarisation pipeline (pyannote, faster-whisper, Qwen2.5) targeting collared DER ≤ 12 %, WER ≤ 12 % and p95 turn latency ≤ 1.5 s at RTF ≤ 0.5 on a single T4, with per-stage attribution of diarization-induced ASR error (`cascade_cost` ≤ 15 %).
- Building a compliance-by-construction transcript store targeting ≥ 99 % PII recall with fail-closed redaction before persistence and blanked audio spans, evaluated on 150 hand-labelled calls at 25 % double annotation, inside a 13-module CPU-testable codebase run by one `docker compose up`.

## Stretch goals

- Two-channel (agent/customer) mode that uses the physical split as a diarization prior and removes boundary error outright.
- Per-role ASR adaptation: LoRA on agent-domain vocabulary for the code-switched queues.
- Real-time compliance alerts (card data spoken, unverified disclosure) on the same WebSocket.
- Embedding clustering of outcomes across calls for automated QA trend reports.
- A released benchmark harness: reproducible DER / cpWER / cascade-cost leaderboard slice for telephone diarization.
