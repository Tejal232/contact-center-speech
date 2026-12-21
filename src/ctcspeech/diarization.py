"""Diarization stage: backend protocol, offline oracle, fake replayer, GPU adapter.

Streaming shape: the pipeline feeds fixed chunks, the backend returns
*settled* segments (labels it will not revise) plus *active* segments that may
still grow, and per-speaker stability scores. Everything downstream keys off
`settled`, which is what makes the near-utterance latency claim defensible:
we only publish a speaker label once it has stopped moving.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ctcspeech.types import Segment, TimeRange


@dataclass(slots=True)
class DiarizationUpdate:
    settled: list[Segment] = field(default_factory=list)
    active: list[Segment] = field(default_factory=list)
    confidences: dict[str, float] = field(default_factory=dict)


class Diarizer(Protocol):
    name: str

    def reset(self) -> None: ...

    def update(self, chunk: np.ndarray, sample_rate: int) -> DiarizationUpdate: ...

    def flush(self) -> Sequence[Segment]: ...


def segments_to_updates(segments: Iterable[Segment], horizon: float) -> list[DiarizationUpdate]:
    """Utility for replaying a recorded diarization trace chunk by chunk (tests,
    latency benchmarks, and the ablation harness)."""
    segs = sorted(segments, key=lambda s: s.start)
    out: list[DiarizationUpdate] = []
    for seg in segs:
        out.append(DiarizationUpdate(settled=[seg], confidences={seg.speaker: 1.0}))
    del horizon
    return out


class FakeDiarizer:
    """Emits a scripted speaker timeline on a chunk clock. No weights, no GPU."""

    name = "fake"

    def __init__(self, script: Sequence[Segment], chunk_s: float = 0.24) -> None:
        self.script = sorted(script, key=lambda s: s.start)
        self.chunk_s = chunk_s
        self._clock = 0.0
        self._cursor = 0

    def reset(self) -> None:
        self._clock = 0.0
        self._cursor = 0

    def update(self, chunk: np.ndarray, sample_rate: int) -> DiarizationUpdate:
        self._clock += chunk.size / sample_rate
        upd = DiarizationUpdate()
        while self._cursor < len(self.script) and self.script[self._cursor].end <= self._clock:
            seg = self.script[self._cursor]
            upd.settled.append(seg)
            upd.confidences[seg.speaker] = 1.0
            self._cursor += 1
        for seg in self.script[self._cursor:]:
            if seg.start < self._clock <= seg.end:
                upd.active.append(Segment(TimeRange(seg.start, self._clock), seg.speaker))
        return upd

    def flush(self) -> Sequence[Segment]:
        rest = list(self.script[self._cursor:])
        self._cursor = len(self.script)
        return rest


class OracleDiarizer:
    """Ground-truth turns. Used for the ablation that separates ASR error from
    diarization error: run the whole pipeline with this and read the WER delta."""

    name = "oracle"

    def __init__(self, reference: Sequence[Segment], chunk_s: float = 0.24) -> None:
        self._inner = FakeDiarizer(reference, chunk_s)

    def reset(self) -> None:
        self._inner.reset()

    def update(self, chunk: np.ndarray, sample_rate: int) -> DiarizationUpdate:
        return self._inner.update(chunk, sample_rate)

    def flush(self) -> Sequence[Segment]:
        return self._inner.flush()


class PyannoteDiarizer:
    """Sliding-window pyannote.audio inference on the accumulated buffer.

    Requires: an accepted model gate on Hugging Face and `HF_TOKEN`. CPU-only
    runs are ~5-10x slower than real time for large windows, so the window is
    capped and `refresh_every_chunks` trades label freshness for throughput.
    """

    name = "pyannote"

    def __init__(
        self,
        model_id: str = "pyannote/speaker-diarization-community-1",
        *,
        window_s: float = 8.0,
        left_context_s: float = 1.5,
        refresh_every_chunks: int = 10,
        num_speakers: int | None = None,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.window_s = window_s
        self.left_context_s = left_context_s
        self.refresh_every = max(1, refresh_every_chunks)
        self.num_speakers = num_speakers
        self.device = device
        self._pipeline: object | None = None
        self._buffer: list[np.ndarray] = []
        self._chunks_since_run = 0
        self._settled: list[Segment] = []
        self._clock = 0.0
        self._sample_rate = 16000

    # -- model loading is deliberately lazy: importing pyannote pulls torch ----
    def _load(self):  # pragma: no cover - needs torch + gated weights
        if self._pipeline is not None:
            return self._pipeline
        try:
            from pyannote.audio import Pipeline  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise NotImplementedError(
                "pyannote.audio is not installed in this environment; it is in "
                "requirements-gpu.txt because it drags in torch. `make install-gpu`."
            ) from exc
        token = os.environ.get("HF_TOKEN")
        if not token:  # pragma: no cover
            raise RuntimeError("HF_TOKEN is required to accept the community model gate")
        pipe = Pipeline.from_pretrained(self.model_id, use_auth_token=token)
        if self.device == "cuda":  # pragma: no cover
            pipe.to(torch_device="cuda")  # type: ignore[attr-defined]
        self._pipeline = pipe
        return pipe

    def reset(self) -> None:
        self._buffer.clear()
        self._settled.clear()
        self._clock = 0.0
        self._chunks_since_run = 0

    def update(self, chunk: np.ndarray, sample_rate: int) -> DiarizationUpdate:  # pragma: no cover
        self._sample_rate = sample_rate
        self._buffer.append(chunk.astype(np.float32))
        self._clock += chunk.size / sample_rate
        self._chunks_since_run += 1
        if self._chunks_since_run < self.refresh_every:
            return DiarizationUpdate(settled=[], active=self._open_segments())
        self._chunks_since_run = 0
        audio = np.concatenate(self._buffer)[-int(self.window_s * sample_rate):]
        raw = self._run_pipeline(audio)
        self._settled.extend(self._merge(self._settled, raw))
        return DiarizationUpdate(settled=self._settled, active=self._open_segments())

    def _run_pipeline(self, audio: np.ndarray) -> list[Segment]:  # pragma: no cover
        raise NotImplementedError(
            "Builder task for week 1: call the loaded pyannote pipeline on `audio` "
            "(waveform = {'waveform': torch.from_numpy(audio[None, :]), "
            "'sample_rate': self._sample_rate}) and convert each itersegments() "
            "(onset, offset, speaker) tuple into ctcspeech.types.Segment with "
            "timestamps offset by self._clock - audio.size / self._sample_rate. "
            "Then record measured DER and wall-clock per window in the eval harness."
        )

    def _open_segments(self) -> list[Segment]:
        return []

    @staticmethod
    def _merge(existing: Sequence[Segment], fresh: Sequence[Segment]) -> list[Segment]:
        """Append only what is new; never rewrite a settled label (a settled
        label that flips every window is a bug, not a refinement)."""
        known = {(s.speaker, round(s.start, 2)) for s in existing}
        added = [s for s in fresh if (s.speaker, round(s.start, 2)) not in known]
        return existing + added

    def flush(self) -> Sequence[Segment]:  # pragma: no cover
        return self._settled


class SortformerDiarizer:
    """NVIDIA streaming Sortformer (4-speaker) adapter - NeMo is not installed
    here and the exact model class differs across NeMo releases.

    Planned for week 2 as the latency comparison against pyannote: Sortformer is
    causal and natively streaming, so the chunk->label path should be far cheaper
    than a sliding-window recompute. See docs/architecture.md.
    """

    name = "sortformer"

    def __init__(self, model_path: str = "nvidia/diar_streaming_sortformer_4spk-v2") -> None:
        self.model_path = model_path

    def reset(self) -> None:
        raise NotImplementedError("week-2 NeMo streaming setup")

    def update(self, chunk: np.ndarray, sample_rate: int) -> DiarizationUpdate:
        raise NotImplementedError(
            "week-2: verify the Sortformer streaming API for the pinned NeMo version "
            "(model stream with a 100 ms buffer, then convert the per-frame 4-speaker "
            "activity posteriors into Segments). Do not copy a snippet from a different "
            "NeMo major version - the class moved twice in 2025."
        )

    def flush(self) -> Sequence[Segment]:
        raise NotImplementedError("week-2 NeMo streaming teardown")
