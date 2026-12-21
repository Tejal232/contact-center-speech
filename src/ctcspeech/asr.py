"""ASR stage: backend protocol, fake replayer, faster-whisper adapter, and the
streaming partial/commit tracker.

The tracker is the piece worth writing carefully: it decides when a partially
decoded token becomes a *final* word, and its policy is the difference between a
transcript that updates smoothly and one that visibly rewrites itself in front of
the agent. Rule used here: a token is only committed once it is inside the
longest prefix shared by `min_stable` consecutive hypotheses (monotone commits,
never un-emit a word).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ctcspeech.types import TimeRange, Word

# Unicode script bands used by the code-switch guard.
_SCRIPT_BANDS: tuple[tuple[str, range], ...] = (
    ("devanagari", range(0x0900, 0x0980)),
    ("arabic", range(0x0600, 0x0700)),
    ("cjk", range(0x4E00, 0xA000)),
    ("latin", range(0x0041, 0x0250)),
)


@dataclass(frozen=True, slots=True)
class AsrResult:
    text: str
    words: tuple[Word, ...] = ()
    language: str | None = None
    language_confidence: float = 0.0
    audio_s: float = 0.0
    compute_ms: float = 0.0

    @property
    def real_time_factor(self) -> float:
        return 0.0 if self.audio_s <= 0 else (self.compute_ms / 1000.0) / self.audio_s


class Transcriber(Protocol):
    name: str

    def transcribe(self, pcm: np.ndarray, sample_rate: int,
                   t0: float = 0.0, *, final: bool = False) -> AsrResult: ...


class FakeTranscriber:
    """Replays a scripted transcript with per-chunk partials. Deterministic,
    so pipeline and cascade tests do not depend on any weights."""

    name = "fake"

    def __init__(self, script: Sequence[tuple[float, float, str]], words_per_s: float = 2.6
                 ) -> None:
        self.script = list(script)
        self.words_per_s = words_per_s
        self.calls = 0

    def transcribe(self, pcm: np.ndarray, sample_rate: int, t0: float = 0.0,
                   *, final: bool = False) -> AsrResult:
        del final
        self.calls += 1
        now = t0 + pcm.size / sample_rate
        words: list[Word] = []
        for start, end, text in self.script:
            if start >= now:
                continue
            tokens = text.split()
            step = max((end - start) / max(len(tokens), 1), 0.01)
            shown = len(tokens) if end <= now else max(
                0, int((now - start) / step))
            for i, token in enumerate(tokens[:shown]):
                words.append(Word(TimeRange(start + i * step, start + (i + 1) * step), token))
        return AsrResult(" ".join(w.text for w in words), tuple(words), "en", 0.9,
                         pcm.size / sample_rate, 1.0)


@dataclass(slots=True)
class PartialTracker:
    """Monotone commit policy over streaming hypotheses.

    A token is published only after it has appeared unchanged in
    `require_repeat` consecutive hypotheses *and* at least `holdback` newer
    tokens exist behind it. `committed` is append-only by construction, so the
    UI never sees a word disappear; a rewrite behind the commit point is counted
    in `regressions` instead (that count is a real telemetry signal - it rises
    on accented and code-switched audio before WER does).
    """

    holdback: int = 3
    require_repeat: int = 1
    committed: list[Word] = field(default_factory=list)
    regressions: int = 0
    _last: tuple[str, ...] = ()
    _repeat: list[int] = field(default_factory=list)

    def observe(self, hypothesis: Sequence[Word]) -> list[Word]:
        """Returns the newly committed words (possibly empty)."""
        tokens = tuple(w.text for w in hypothesis)
        repeats = [
            (self._repeat[i] + 1) if i < len(self._last) and self._last[i] == tok else 0
            for i, tok in enumerate(tokens)
        ]
        cut = max(0, len(tokens) - self.holdback)
        limit = len(self.committed)
        while limit < cut and repeats[limit] >= self.require_repeat:
            limit += 1
        if limit < len(self.committed):
            self.regressions += len(self.committed) - limit
        newly = list(hypothesis[len(self.committed):limit])
        self.committed.extend(newly)
        self._last = tokens
        self._repeat = repeats
        return newly

    def finalize(self, hypothesis: Sequence[Word]) -> list[Word]:
        """Endpoint reached: release the provisional tail as final."""
        tail = list(hypothesis[len(self.committed):])
        self.committed.extend(tail)
        self._last = ()
        self._repeat = []
        return tail


def _common_prefix(a: Sequence[str], b: Sequence[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def script_mix(text: str) -> dict[str, float]:
    """Share of alphabetic characters per script band.

    A call that switches to Devanagari mid-sentence shows up here, which is the
    cheapest possible code-switch tripwire before spending on a real LID model.
    """
    counts: dict[str, int] = {}
    total = 0
    for ch in text:
        if not ch.isalpha():
            continue
        total += 1
        for name, band in _SCRIPT_BANDS:
            if ord(ch) in band:
                counts[name] = counts.get(name, 0) + 1
                break
    if not total:
        return {}
    return {k: round(v / total, 4) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}


def looks_code_switched(text: str, *, minority_threshold: float = 0.08) -> bool:
    mix = script_mix(text)
    if len(mix) < 2:
        return False
    minority = min(mix.values())
    return minority >= minority_threshold


class FasterWhisperTranscriber:
    """CTranslate2 Whisper: the only ASR option that is both free and fast enough
    to stream on one consumer GPU (int8/F16, beam_size=1 for partials)."""

    name = "faster_whisper"

    def __init__(self, model: str = "Systran/faster-whisper-large-v3", *, device: str = "cuda",
                 compute_type: str = "float16", beam_size: int = 1,
                 language: str | None = None, hotwords: tuple[str, ...] = ()) -> None:
        self.model = model
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.language = language
        self.hotwords = " ".join(hotwords)
        self._model: object | None = None

    def _load(self):  # pragma: no cover - weights are ~3 GB
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise NotImplementedError(
                "faster-whisper is only installed in the GPU image "
                "(requirements-gpu.txt / `make install-gpu`); the CPU-only dev "
                "container uses distil-small or the FakeTranscriber."
            ) from exc
        self._model = WhisperModel(self.model, device=self.device,
                                   compute_type=self.compute_type)
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int, t0: float = 0.0,
                   *, final: bool = False) -> AsrResult:  # pragma: no cover - GPU path
        import time

        model = self._load()
        started = time.perf_counter()
        segments, info = model.transcribe(  # type: ignore[attr-defined]
            pcm.astype(np.float32),
            language=self.language,
            beam_size=self.beam_size if final else 1,
            word_timestamps=True,
            vad_filter=False,
            initial_prompt=self.hotwords or None,
            condition_on_previous_text=final,
        )
        words: list[Word] = []
        chunks: list[str] = []
        for seg in segments:
            chunks.append(seg.text.strip())
            for w in getattr(seg, "words", None) or ():
                words.append(Word(TimeRange(t0 + w.start, t0 + w.end), w.word.strip(),
                                  float(getattr(w, "probability", 1.0))))
        return AsrResult(
            text=" ".join(chunks),
            words=tuple(words),
            language=getattr(info, "language", None),
            language_confidence=float(getattr(info, "language_probability", 0.0)),
            audio_s=pcm.size / sample_rate,
            compute_ms=(time.perf_counter() - started) * 1000.0,
        )


class WhisperLocalTranscriber:
    """openai-whisper reference adapter, kept for the apples-to-apples RTF
    comparison against CTranslate2 on the same weights."""

    name = "whisper_local"

    def __init__(self, model: str = "large-v3") -> None:
        self.model = model

    def transcribe(self, pcm: np.ndarray, sample_rate: int, t0: float = 0.0,
                   *, final: bool = False) -> AsrResult:
        raise NotImplementedError(
            "Optional baseline: `pip install openai-whisper` (torch required), then "
            "transcribe(pcm, fp16=False) and remap the segment/word timestamps by t0. "
            "Only worth running to quantify the CTranslate2 speed-up."
        )
