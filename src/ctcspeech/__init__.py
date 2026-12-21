"""ctcspeech - streaming speaker diarization + ASR + turn-level summarization.

Everything in this package is import-safe without torch: GPU backends live behind
protocols and are imported lazily so the orchestration, attribution and metric
logic can be unit-tested on a laptop CPU.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
