"""Runtime configuration, loaded from env / .env (pydantic-settings).

Every latency ceiling in here is a *target* the pipeline is expected to enforce
by degrading stages, not an SLA already measured on hardware.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LatencySettings(BaseSettings):
    """Near-utterance budgets. `partial_ms` is what the agent sees mid-call."""

    model_config = SettingsConfigDict(extra="ignore")

    chunk_ms: int = 240
    left_context_s: float = 1.5
    partial_after_s: float = 0.6
    endpoint_silence_s: float = 0.7
    max_open_turn_s: float = 30.0
    finalize_budget_s: float = 1.5
    realtime_factor_limit: float = 0.5  # 2x headroom on one GPU


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    diarizer: Literal["pyannote", "sortformer", "oracle", "fake"] = "pyannote"
    pyannote_model: str = "pyannote/speaker-diarization-community-1"
    sortformer_model: str = "nvidia/diar_streaming_sortformer_4spk-v2"
    asr: Literal["faster_whisper", "parakeet", "whisper_tiny", "fake"] = "faster_whisper"
    asr_model: str = "Systran/faster-whisper-large-v3"
    asr_fallback_model: str = "deepdml/faster-whisper-large-v3-turbo-ct2"
    summarizer: Literal["local_causal", "t5", "extractive", "fake"] = "local_causal"
    summarizer_model: str = "Qwen/Qwen2.5-7B-Instruct"
    summarizer_int8: bool = True
    max_new_tokens: int = 96
    expected_speakers: int | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    torch_threads: int = 4


class RedactionSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = True
    mask_audio: bool = True
    categories: tuple[str, ...] = (
        "PHONE_NUMBER",
        "EMAIL_ADDRESS",
        "CREDIT_CARD",
        "NATIONAL_ID",
        "IBAN",
        "ADDRESS",
        "NAME",
    )
    use_presidio: bool = False
    fail_closed: bool = True  # refuse to persist if the detector raised


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CCS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ctcspeech"
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    sample_rate: int = 16000
    channels: int = 1
    max_concurrent_calls: int = 4
    storage_dir: Path = Field(default=Path("./data"))
    db_url: str = "postgresql+psycopg://ctcs:ctcs@localhost:5432/ctcs"
    redis_url: str = "redis://localhost:6379/0"
    aws_region: str = "ap-south-1"
    s3_bucket: str = ""  # empty => everything stays on the local disk
    telemetry_remote_write: str = ""  # empty => /metrics only, no cloud vendor

    latency: LatencySettings = Field(default_factory=LatencySettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    redaction: RedactionSettings = Field(default_factory=RedactionSettings)

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        if self.latency.chunk_ms * 2 > self.latency.partial_after_s * 1000:
            raise ValueError(
                "chunk_ms is too coarse for partial_after_s; partials would be late"
            )
        if self.sample_rate != 16000:
            raise ValueError("models are wired for 16 kHz; resample at ingest")
        return self

    @property
    def chunk_samples(self) -> int:
        return int(self.sample_rate * self.latency.chunk_ms / 1000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
