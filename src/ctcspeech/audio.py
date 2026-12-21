"""Ingest: PCM framing, energy VAD, and the chunk scheduler the latency
budget is measured against.

No torch, no ffmpeg at import time: decode helpers degrade to `soundfile`/`ffmpeg`
only when a file path is actually handed in, so the streaming arithmetic stays
unit-testable.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TARGET_RATE = 16000


@dataclass(slots=True)
class VadState:
    """Adaptive energy VAD used only to gate the diarizer's window advance.

    It is not the authority on speech: Silero/Parakeet VAD replaces it in week 2.
    """

    frame_ms: float = 20.0
    start_threshold: float = 0.012
    end_threshold: float = 0.006
    hangover_ms: float = 300.0
    _silent_ms: float = field(default=0.0, init=False)
    _active: bool = field(default=False, init=False)
    _onset_s: float | None = field(default=None, init=False)

    def accept(self, rms: float, now_s: float) -> tuple[bool, float | None]:
        """Returns (speech_active_now, onset_time_if_segment_just_ended)."""
        frame_s = self.frame_ms / 1000.0
        if not self._active and rms >= self.start_threshold:
            self._active = True
            self._onset_s = now_s
            self._silent_ms = 0.0
        elif self._active:
            if rms < self.end_threshold:
                self._silent_ms += frame_s * 1000.0
                if self._silent_ms >= self.hangover_ms:
                    self._active = False
                    self._silent_ms = 0.0
                    onset, self._onset_s = self._onset_s, None
                    return False, onset if onset is not None else now_s
            else:
                self._silent_ms = 0.0
        return self._active, None


def rms(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


def iter_chunks(pcm: np.ndarray, sample_rate: int, chunk_ms: int) -> Iterator[np.ndarray]:
    """Fixed-size chunks; the last one may be short and is never dropped."""
    step = max(1, int(sample_rate * chunk_ms / 1000))
    for start in range(0, pcm.size, step):
        yield pcm[start:start + step]


def resample_linear(pcm: np.ndarray, src_rate: int, dst_rate: int = TARGET_RATE) -> np.ndarray:
    """Cheap resampler for the dev path. Telephony 8 kHz -> 16 kHz is exact here;
    anything weirder should go through soxr at ingest (see Dockerfile note)."""
    if src_rate == dst_rate:
        return pcm
    if pcm.ndim != 1:
        raise ValueError("resample expects mono")
    n_out = int(round(pcm.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=not pcm.size)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=not n_out)
    return np.interp(x_new, x_old, pcm.astype(np.float64)).astype(np.float32)


def decode(path: Path, sample_rate: int = TARGET_RATE) -> np.ndarray:
    """Plain WAV via the stdlib `wave` module, then soundfile, then ffmpeg.

    The stdlib path exists so `make up` and CI can decode a test call without
    pulling in soundfile or a system ffmpeg build.
    """
    if path.suffix.lower() == ".wav":
        try:
            import wave

            with wave.open(str(path), "rb") as handle:
                if handle.getnchannels() == 1 and handle.getsampwidth() == 2:
                    raw = handle.readframes(handle.getnframes())
                    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    return resample_linear(data, handle.getframerate(), sample_rate)
        except Exception:  # noqa: BLE001 - fall through to the heavier decoders
            pass
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, rate = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data[:, 0]
        return resample_linear(np.asarray(data), rate, sample_rate)
    except ImportError:
        pass
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"cannot decode {path}: install pysoundfile or put ffmpeg on PATH "
            "(docker image has it; local dev usually does not)"
        )
    proc = subprocess.run(  # noqa: S603 - fixed argv, path is an argument
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
         "-ar", str(sample_rate), "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def to_pcm16(pcm: np.ndarray) -> bytes:
    clipped = np.clip(pcm, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def from_pcm16(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


@dataclass(slots=True)
class ChunkClock:
    """Tracks audio time vs wall time to expose real-time factor honestly."""

    sample_rate: int = TARGET_RATE
    audio_s: float = 0.0
    _latencies_ms: list[float] = field(default_factory=list)

    def push(self, samples: int, wall_ms: float) -> float:
        self.audio_s += samples / self.sample_rate
        self._latencies_ms.append(wall_ms)
        return self.audio_s

    @property
    def real_time_factor(self) -> float:
        if self.audio_s <= 0:
            return 0.0
        return (sum(self._latencies_ms) / 1000.0) / self.audio_s

    def percentile(self, q: float) -> float:
        if not self._latencies_ms:
            return 0.0
        ordered = sorted(self._latencies_ms)
        idx = min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))
        return ordered[idx]
