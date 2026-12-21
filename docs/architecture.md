# Architecture

The README diagram is the overview. This document covers the two things that are
easy to get wrong from the outside: the injection seam, and where PII can legally
be present at each stage.

## The injection seam

`api.create_app(settings, factory)` takes a `PipelineFactory`, and every stage of
the pipeline is a protocol rather than a concrete model:

| stage | protocol | production backend | test backend |
| --- | --- | --- | --- |
| diarization | `Diarizer` | pyannote community-1, streaming Sortformer | `fake`, `oracle` |
| transcription | `Transcriber` | faster-whisper (CTranslate2) | `fake` |
| summarization | summarizer | Qwen2.5-7B int8 | `extractive` |
| persistence | `Sink` | Postgres via SQLAlchemy | `InMemorySink` |

This is why the CPU test suite exercises the real orchestration: `tests/` drives
`SpeechPipeline` end to end with scripted fakes that emit deterministic segment
and word timings. The code under test is the same code that runs in production;
only the model behind each protocol differs. `oracle` exists so diarization and
ASR error can be attributed separately from the glue code.

Backends are selected through `Settings.models` (`CCS_MODELS__DIARIZER`,
`CCS_MODELS__ASR`, `CCS_MODELS__SUMMARIZER`). `Settings` sets
`env_nested_delimiter = "__"`, which is what makes those names bind to the nested
`ModelSettings`; drop that delimiter and the variables go inert while the suite
still passes, because the tests inject factories directly. `.github/workflows/ci.yml`
has a weight-free boot step that asserts `fake` actually takes effect for that reason.

## Streaming path

`audio.decode` resamples to 16 kHz mono and hands a chunk clock to the pipeline.
Per chunk:

1. `VadState` gates silence so background chatter does not open turns.
2. `Diarizer` returns **settled** segments (final) and **active** segments (may
   still move). Downstream must not treat active boundaries as committed.
3. `Transcriber` decodes the active window with `left_context_s` of prior audio,
   so words at a chunk edge are not truncated.
4. `PartialTracker` commits the stable prefix of a hypothesis and emits only the
   delta, which is what keeps partial-update cost bounded.
5. `attribution.assign_words` maps words to speaker turns; `resegment` applies the
   confidence policy and emits a `FINAL` turn.

Only on `FINAL` does a turn reach `pii.redact_turn`.

## PII boundary

`redaction.fail_closed = true` means a turn whose redaction cannot be verified is
never stored. There are three distinct data planes:

- **Transient**: raw audio and raw transcripts exist only in memory during a call.
  Nothing raw reaches a sink.
- **Stored**: `CallRecord` written to `InMemorySink`/Postgres is redacted text only.
  `GET /v1/audit/{call_id}` can therefore return the record without re-exposing
  regulated content, and `tests/test_pii_never_reaches_storage.py` asserts this.
- **Archived**: `mask_audio_frames` produces the masked archive. The unmasked
  original is never written by this service.

## Latency accounting

`LatencyMeter.record(stage, ms)` per stage, with `percentile`/`p50`/`p95`,
`real_time_factor`, and `turn_latency_p95`. `finalize_budget_s` bounds the tail
work after speech stops; if the summarizer would breach
`realtime_factor_limit`, the pipeline sheds the summary and keeps the transcript
(the `RTF over limit` edge in the README diagram) rather than delaying the turn.

`/metrics` exposes calls, turns, and redaction counts for local scraping.

## Endpoints

| method | path | purpose |
| --- | --- | --- |
| GET | `/healthz` | liveness plus which backends are actually loaded |
| POST | `/v1/calls/transcribe` | one-shot upload of a recorded call |
| WS | `/v1/stream` | `PARTIAL` and `FINAL` turn events |
| GET | `/v1/audit/{call_id}` | stored redacted record |
| GET | `/metrics` | counters for monitoring |
