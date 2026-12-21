"""FastAPI surface: health, one-shot upload, WebSocket live transcript, metrics.

The app is a *thin* transport. Pipeline construction is injected so tests run the
real orchestration with fake backends on CPU, and the GPU deployment swaps in the
pyannote/faster-whisper adapters without touching this file.

Auth is intentionally a stub with an explicit TODO: a real deployment needs the
contact-centre IdP (SAML/OIDC) and per-agent ACLs before any transcript leaves
the box.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from fastapi import FastAPI, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from ctcspeech import __version__
from ctcspeech.audio import decode, to_pcm16
from ctcspeech.config import Settings, get_settings
from ctcspeech.pipeline import CallRecord, InMemorySink, SpeechPipeline


class PipelineFactory(Protocol):
    def __call__(self, settings: Settings) -> SpeechPipeline: ...


class TurnOut(BaseModel):
    index: int
    start: float
    end: float
    speaker: str
    role: str
    text: str
    speaker_confidence: float


class SummaryOut(BaseModel):
    speaker: str
    role: str
    text: str
    factuality: float | None = None


class TranscriptOut(BaseModel):
    call_id: str
    turns: list[TurnOut] = Field(default_factory=list)
    summaries: list[SummaryOut] = Field(default_factory=list)
    redactions: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, record: CallRecord) -> TranscriptOut:
        return cls(
            call_id=record.call_id,
            turns=[TurnOut(index=t.index, start=t.start, end=t.end, speaker=t.speaker,
                           role=t.role.value, text=t.text,
                           speaker_confidence=round(t.speaker_confidence, 3))
                   for t in record.turns],
            summaries=[SummaryOut(speaker=s.speaker, role=s.role.value, text=s.text,
                                 factuality=s.factuality) for s in record.summaries],
            redactions=len(record.redactions),
            metrics=record.metrics,
        )


class StreamStart(BaseModel):
    call_id: str = "adhoc"
    sample_rate: int = 16000
    channels: int = 1
    encoding: str = "pcm_s16le"


def create_app(settings: Settings | None = None,
               factory: PipelineFactory | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(title="ctcspeech", version=__version__)
    app.state.settings = cfg
    app.state.started = time.time()
    app.state.audit_sink = InMemorySink()
    # Every sink this app's pipelines write to. The factory (and with it the
    # storage backend) is injected, so the read-side endpoints must discover the
    # real sinks instead of querying a private one they created themselves.
    app.state.sinks = [app.state.audit_sink]
    app.state.factory = _register_sinks(app, factory or _default_factory(cfg, app.state.audit_sink))

    def stored_records() -> dict[str, CallRecord]:
        """Widest stored record per call.

        The pipeline persists incrementally (one record per published turn) and
        then a whole-call record at finalize, so the audit view is the widest one
        and the counters must not double-count each turn per write.
        """
        widest: dict[str, CallRecord] = {}
        for sink in app.state.sinks:
            for rec in getattr(sink, "records", ()):
                known = widest.get(rec.call_id)
                if known is None or len(rec.turns) >= len(known.turns):
                    widest[rec.call_id] = rec
        return widest

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__,
                "uptime_s": round(time.time() - app.state.started, 1),
                "device": cfg.models.device, "diarizer": cfg.models.diarizer,
                "asr": cfg.models.asr}

    @app.post("/v1/calls/transcribe", response_model=TranscriptOut)
    async def transcribe_upload(file: UploadFile, call_id: str = Query(default="upload")) -> TranscriptOut:
        if file.filename is None:
            raise HTTPException(400, "filename required")
        tmp = Path(cfg.storage_dir) / f"incoming-{int(time.time()*1000)}-{file.filename}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_bytes(await file.read())
            pcm = decode(tmp, cfg.sample_rate)
        except (RuntimeError, FileNotFoundError, OSError) as exc:
            raise HTTPException(415, f"cannot decode upload: {exc}") from exc
        finally:
            # the raw (unredacted) upload never survives the request
            tmp.unlink(missing_ok=True)
        record = app.state.factory(cfg).stream(pcm, cfg.sample_rate, call_id=call_id)
        return TranscriptOut.from_record(record)

    @app.get("/v1/audit/{call_id}")
    def audit(call_id: str) -> dict[str, Any]:
        record = stored_records().get(call_id)
        if record is None:
            raise HTTPException(404, "no stored record for that call")
        return json.loads(json.dumps(_plain(asdict(record)), default=str))

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        """Prometheus exposition is wired in week 5; this keeps the contract in
        the scaffold so Grafana panels and the CI smoke test agree on names."""
        records = stored_records().values()
        calls = len(records)
        redactions = sum(len(r.redactions) for r in records)
        turns = sum(len(r.turns) for r in records)
        return {"ctcs_calls_total": calls, "ctcs_turns_total": turns,
                "ctcs_redactions_total": redactions}

    @app.websocket("/v1/stream")
    async def stream(socket: WebSocket) -> None:
        await socket.accept()
        pipeline: SpeechPipeline = app.state.factory(cfg)
        try:
            init = StreamStart(**await socket.receive_json())
            if init.sample_rate != cfg.sample_rate:
                await socket.send_json({"kind": "error",
                                        "detail": f"push {cfg.sample_rate} Hz mono pcm_s16le"})
                return
            cfg.chunk_samples * 2 * max(1, init.channels)
            await socket.send_json({"kind": "control", "status": "started",
                                    "call_id": init.call_id})
            while True:
                raw = await socket.receive_bytes()
                mono = _mix_to_mono(raw, init.channels)
                events = pipeline.feed(mono, cfg.sample_rate)
                for event in events:
                    await socket.send_json(_event_json(event))
        except WebSocketDisconnect:
            pass
        finally:
            record = pipeline.finalize(cfg.sample_rate)
            with contextlib.suppress(RuntimeError):  # client already gone
                await socket.send_json({"kind": "control", "status": "final",
                                        "call_id": record.call_id,
                                        "metrics": record.metrics})

    return app


def _register_sinks(app: FastAPI, factory: PipelineFactory) -> PipelineFactory:
    """Wrap a factory so the read-side endpoints can see the sinks it wires.

    Pipelines are per-connection, sinks are not: the app only keeps the distinct
    sink objects, which bounds memory for a long-lived worker no matter how many
    calls it has served.
    """

    def build(settings: Settings) -> SpeechPipeline:
        pipeline = factory(settings)
        known = {id(s) for s in app.state.sinks}
        for sink in pipeline.sinks:
            if id(sink) not in known:
                known.add(id(sink))
                app.state.sinks.append(sink)
        return pipeline

    return build


def _default_factory(cfg: Settings, audit_sink: InMemorySink) -> PipelineFactory:
    def build(settings: Settings) -> SpeechPipeline:
        from ctcspeech.asr import FakeTranscriber, FasterWhisperTranscriber
        from ctcspeech.diarization import FakeDiarizer, PyannoteDiarizer, SortformerDiarizer
        from ctcspeech.summarizer import ExtractiveSummarizer

        diar_cls: object
        if settings.models.diarizer == "pyannote":
            diar_cls = PyannoteDiarizer(settings.models.pyannote_model,
                                        left_context_s=settings.latency.left_context_s,
                                        device=settings.models.device)
        elif settings.models.diarizer == "sortformer":
            diar_cls = SortformerDiarizer(settings.models.sortformer_model)
        else:
            diar_cls = FakeDiarizer([], settings.latency.chunk_ms / 1000.0)
        asr = (FakeTranscriber([]) if settings.models.asr == "fake"
               else FasterWhisperTranscriber(settings.models.asr_model,
                                             device="cuda" if settings.models.device == "cuda" else "cpu",
                                             compute_type="float16" if settings.models.device == "cuda" else "int8"))
        pipeline = SpeechPipeline(
            diar_cls,  # type: ignore[arg-type]
            asr,  # type: ignore[arg-type]
            ExtractiveSummarizer(),
            settings=settings, sinks=[audit_sink],
        )
        return pipeline

    return build


def _mix_to_mono(raw: bytes, channels: int) -> np.ndarray:
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1 and samples.size % channels == 0:
        return samples.reshape(-1, channels).mean(axis=1).astype(np.float32)
    return samples


def _event_json(event: object) -> dict[str, Any]:
    turn = event.turn  # type: ignore[attr-defined]
    summary = event.summary  # type: ignore[attr-defined]
    return {
        "kind": event.kind.value,  # type: ignore[attr-defined]
        "call_id": event.call_id,  # type: ignore[attr-defined]
        "turn": TurnOut(index=turn.index, start=turn.start, end=turn.end,
                        speaker=turn.speaker, role=turn.role.value, text=turn.text,
                        speaker_confidence=round(turn.speaker_confidence, 3)).model_dump(),
        "summary": None if summary is None else SummaryOut(
            speaker=summary.speaker, role=summary.role.value, text=summary.text,
            factuality=summary.factuality).model_dump(),
        "redactions": [r.category for r in event.redactions],  # type: ignore[attr-defined]
    }


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "value") and not callable(value):
        return value.value
    return value


def make_pipeline(settings: Settings | None = None, *, pcm_preview: bytes | None = None) -> SpeechPipeline:
    """Convenience for scripts: builds the pipeline wired to the configured
    backends. `pcm_preview` is unused here and exists so callers keep one signature."""
    del pcm_preview
    cfg = settings or get_settings()
    return create_app(cfg).state.factory(cfg)


def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    # create_app is a factory, so there is no module-level `app` to import by path.
    uvicorn.run("ctcspeech.api:create_app", factory=True, host=host, port=port)


__all__ = ["TranscriptOut", "create_app", "make_pipeline", "serve", "to_pcm16"]
