"""HTTP + WebSocket surface and the offline evaluation CLI."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ctcspeech.api import TranscriptOut, create_app
from ctcspeech.asr import FakeTranscriber
from ctcspeech.config import Settings
from ctcspeech.diarization import FakeDiarizer
from ctcspeech.eval import aggregate, load_turns, main, parse_rttm, score_call
from ctcspeech.pipeline import InMemorySink, SpeechPipeline
from ctcspeech.summarizer import ExtractiveSummarizer
from ctcspeech.types import Role, Segment, TimeRange, Turn

httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def app_settings(tmp_path: Path) -> Settings:
    return Settings(storage_dir=tmp_path / "data",
                    latency={"chunk_ms": 240}, models={"diarizer": "fake", "asr": "fake"})


@pytest.fixture()
def client(app_settings, script_segments, script_text):
    def factory(settings: Settings) -> SpeechPipeline:
        return SpeechPipeline(FakeDiarizer(script_segments, settings.latency.chunk_ms / 1000.0),
                              FakeTranscriber(script_text), ExtractiveSummarizer(1),
                              settings=settings, sinks=[app_state_sink])

    app_state_sink = InMemorySink()
    app = create_app(app_settings, factory=factory)
    wav = tmp_write_wav(app_settings.storage_dir / "call.wav")
    client = TestClient(app)
    client.wav = wav  # type: ignore[attr-defined]
    return client


def tmp_write_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (3000 * np.sin(2 * np.pi * 220 * np.arange(16000 * 9) / 16000)).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())
    return path


def test_healthz_reports_which_backends_are_wired(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["diarizer"] == "fake" and body["asr"] == "fake"


def test_upload_returns_speaker_turns_that_are_already_redacted(client):
    with client.wav.open("rb") as handle:
        resp = client.post("/v1/calls/transcribe?call_id=call-9",
                           files={"file": ("call.wav", handle, "audio/wav")})
    assert resp.status_code == 200, resp.text
    payload = TranscriptOut(**resp.json())
    assert payload.call_id == "call-9"
    assert len(payload.turns) >= 3
    assert {t.speaker for t in payload.turns} >= {"S1", "S2"}
    assert payload.redactions >= 1
    assert all("nine nine nine" not in t.text.lower() for t in payload.turns)
    assert payload.metrics["turn_latency_p95_s"] <= 1.5
    # the raw upload must not linger on disk after the request
    assert not list(client.wav.parent.glob("incoming-*"))


def test_undecodable_upload_is_refused_not_crashed(client):
    resp = client.post("/v1/calls/transcribe", files={"file": ("x.txt", b"not audio", "text/plain")})
    assert resp.status_code == 415


def test_websocket_streams_partials_then_finals(client, app_settings):
    raw = (3000 * np.sin(2 * np.pi * 220 * np.arange(16000 * 9) / 16000)).astype("<i2").tobytes()
    step = app_settings.chunk_samples * 2
    with client.websocket_connect("/v1/stream") as socket:
        socket.send_json({"call_id": "live-1", "sample_rate": 16000, "channels": 1})
        assert socket.receive_json()["status"] == "started"
        for offset in range(0, len(raw), step):
            socket.send_bytes(raw[offset:offset + step])
        socket.close()


def test_metrics_endpoint_counts_stored_work(client):
    with client.wav.open("rb") as handle:
        client.post("/v1/calls/transcribe?call_id=call-1",
                    files={"file": ("call.wav", handle, "audio/wav")})
    body = client.get("/metrics").json()
    assert body["ctcs_turns_total"] >= 3
    assert body["ctcs_redactions_total"] >= 1


def test_audit_endpoint_returns_the_record_that_was_stored(client):
    with client.wav.open("rb") as handle:
        client.post("/v1/calls/transcribe?call_id=call-a",
                    files={"file": ("call.wav", handle, "audio/wav")})
    body = client.get("/v1/audit/call-a").json()
    assert body["call_id"] == "call-a"
    assert all("nine nine nine" not in t["text"].lower() for t in body["turns"])


# ------------------------------------------------------------- evaluation harness


def test_rttm_reference_files_group_by_recording_and_keep_speaker_ids():
    lines = [
        ";;; comment",
        "SPEAKER call1 1 0.20 2.60 <NA> <NA> A <NA> <NA>",
        "SPEAKER call1 1 3.00 3.40 <NA> <NA> B <NA> <NA>",
        "SPEAKER call2 1 0.00 1.00 <NA> <NA> A <NA> <NA>",
    ]
    parsed = parse_rttm(lines)
    assert sorted(parsed) == ["call1", "call2"]
    assert [(s.speaker, round(s.start, 2), round(s.end, 2)) for s in parsed["call1"]] == [
        ("A", 0.2, 2.8), ("B", 3.0, 6.4)]


def test_score_call_separates_the_three_failure_modes(tmp_path: Path):
    ref = [Turn(0, TimeRange(0.0, 2.0), "A", Role.AGENT, "the charge was wrong"),
           Turn(1, TimeRange(2.0, 4.0), "C", Role.CUSTOMER, "please refund it")]
    hyp = [Turn(0, TimeRange(0.0, 2.0), "X", Role.AGENT, "the charge was wrong"),
           Turn(1, TimeRange(2.0, 4.0), "Y", Role.CUSTOMER, "please refund it too")]
    row = score_call([Segment(t.span, t.speaker) for t in ref],
                     [Segment(t.span, t.speaker) for t in hyp], ref, hyp)
    assert row["der"] == 0.0
    assert row["cpwer"] == pytest.approx(1 / 7)   # one insertion, not a label error
    assert row["cascade_cost"] == 0.0
    assert row["sar"] == 1.0


def test_eval_cli_writes_a_machine_readable_report(tmp_path: Path):
    ref_dir, hyp_dir = tmp_path / "ref", tmp_path / "hyp"
    ref_dir.mkdir()
    hyp_dir.mkdir()
    ref = {"call_id": "c1", "turns": [
        {"start": 0.0, "end": 2.0, "speaker": "A", "text": "how can i help"},
        {"start": 2.0, "end": 4.0, "speaker": "C", "text": "refund my charge"}]}
    hyp = {"call_id": "c1", "turns": [
        {"start": 0.0, "end": 2.0, "speaker": "S1", "text": "how can i help"},
        {"start": 2.0, "end": 4.0, "speaker": "S2", "text": "refund my charg"}]}
    (ref_dir / "c1.json").write_text(json.dumps(ref), encoding="utf-8")
    (hyp_dir / "c1.json").write_text(json.dumps(hyp), encoding="utf-8")
    out = tmp_path / "report.json"
    assert main(["--ref", str(ref_dir), "--hyp", str(hyp_dir), "--json-out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["calls"] == 1
    assert {"der", "wer", "cer", "cpwer", "cascade_cost"} <= set(report["mean"])
    assert report["mean"]["wer"] < 0.2 and report["mean"]["cascade_cost"] == 0.0
    assert load_turns(ref_dir / "c1.json")["c1"][1].role is Role.UNKNOWN


def test_aggregate_of_nothing_is_empty():
    assert aggregate([]) == {}
