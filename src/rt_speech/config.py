"""Typed configuration. YAML profiles + environment overrides, no magic constants in code.

Precedence (lowest to highest):
    configs/base.yaml  ->  configs/<profile>.yaml  ->  RTSP_* environment variables

Nested environment overrides use a double underscore, e.g.::

    RTSP_ASR__FINAL_MODEL=medium
    RTSP_VAD__MIN_SILENCE_MS=700
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "base.yaml"


class StrictModel(BaseModel):
    """Reject unknown keys: a typo in YAML must fail loudly, not silently do nothing."""

    model_config = ConfigDict(extra="forbid")


class AudioConfig(StrictModel):
    sample_rate: int = 16_000
    frame_ms: int = 20
    ring_buffer_seconds: int = 180
    max_frame_bytes: int = 6_400

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * 2

    @field_validator("sample_rate")
    @classmethod
    def _whisper_rate(cls, value: int) -> int:
        if value != 16_000:
            raise ValueError("sample_rate must be 16000: resample at ingest, not in the pipeline")
        return value

    @model_validator(mode="after")
    def _frame_fits(self) -> AudioConfig:
        if self.frame_bytes > self.max_frame_bytes:
            raise ValueError("frame_bytes exceeds max_frame_bytes")
        return self


class VADConfig(StrictModel):
    backend: Literal["silero", "energy"] = "silero"
    model_path: str | None = None
    speech_start_threshold: float = Field(0.5, ge=0.0, le=1.0)
    speech_end_threshold: float = Field(0.35, ge=0.0, le=1.0)
    min_speech_ms: int = Field(250, gt=0)
    min_silence_ms: int = Field(500, gt=0)
    speech_pad_ms: int = Field(100, ge=0)
    energy_threshold_dbfs: float = -35.0

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> VADConfig:
        if self.speech_end_threshold > self.speech_start_threshold:
            raise ValueError("speech_end_threshold must be <= speech_start_threshold (hysteresis)")
        return self


class ASRConfig(StrictModel):
    interim_backend: Literal["faster-whisper", "fake"] = "faster-whisper"
    final_backend: Literal["faster-whisper", "fake"] = "faster-whisper"
    interim_model: str = "distil-small.en"
    final_model: str = "large-v3"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "int8"
    interim_compute_type: str = "int8"
    final_compute_type: str = "auto"
    beam_size: int = Field(5, ge=1, le=10)
    language: str | None = "en"
    hop_ms: int = Field(500, gt=0)
    interim_window_ms: int = Field(5_000, gt=0)
    final_window_ms: int = Field(12_000, gt=0)
    max_segment_ms: int = Field(12_000, gt=0)
    final_pad_ms: int = Field(100, ge=0)
    max_concurrent_decodes: int = Field(2, ge=1)

    @model_validator(mode="after")
    def _windows_sane(self) -> ASRConfig:
        if self.interim_window_ms > self.final_window_ms:
            raise ValueError("interim_window_ms must not exceed final_window_ms")
        if self.max_segment_ms < self.final_window_ms:
            raise ValueError("max_segment_ms must be >= final_window_ms")
        return self

    def resolved_compute_type(self, *, interim: bool) -> str:
        chosen = self.interim_compute_type if interim else self.final_compute_type
        return self.compute_type if chosen == "auto" else chosen


class SessionConfig(StrictModel):
    idle_timeout_s: int = Field(120, gt=0)
    queue_depth: int = Field(8, ge=1)
    final_flush_timeout_s: float = Field(5.0, gt=0)


class StorageConfig(StrictModel):
    backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: str = "artifacts/rt_speech.db"
    postgres_dsn: str | None = None
    retain_audio: bool = False
    audio_dir: str = "artifacts/audio"


class SearchConfig(StrictModel):
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = Field(256, ge=8)
    rrf_k: int = Field(60, ge=1)
    candidates: int = Field(50, ge=1)
    dense_enabled: bool = True


class SecurityConfig(StrictModel):
    """Auth is opt-in so a clone runs out of the box; enabling it is one config line.

    Empty ``api_keys`` means *no authentication* and a startup warning. That is a
    deliberate developer affordance, not a secure default: `docs/SECURITY.md` says so.
    """

    api_keys: list[str] = Field(default_factory=list)
    rate_limit_per_minute: int = Field(120, ge=0)
    max_upload_mb: int = Field(100, ge=1)


class DiarizationConfig(StrictModel):
    """Live speaker labelling (ADR-0002).

    Disabled by default in the base profile: it changes the output schema (segments gain a
    speaker) and pulls an embedding model. Enable per deployment.
    """

    enabled: bool = False
    embedder: Literal["spectral", "pyannote"] = "pyannote"
    model: str = "pyannote/embedding"
    distance_threshold: float = Field(0.45, gt=0.0, le=2.0)
    max_speakers: int = Field(8, ge=1)
    min_segment_ms: int = Field(400, gt=0)
    reconcile_interval_s: float = Field(30.0, gt=0)
    reconcile_window_s: float = Field(120.0, gt=0)
    align_max_gap_ms: int = Field(350, ge=0)

    @model_validator(mode="after")
    def _window_covers_interval(self) -> DiarizationConfig:
        if self.reconcile_window_s < self.reconcile_interval_s:
            raise ValueError("reconcile_window_s must be >= reconcile_interval_s")
        return self


class AppConfig(BaseSettings):
    """Root configuration object. Construct via :func:`load_config`."""

    model_config = SettingsConfigDict(
        env_prefix="RTSP_",
        env_nested_delimiter="__",
        extra="forbid",
        validate_default=True,
    )

    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Environment must beat YAML.

        Pydantic's default gives ``init`` (our YAML payload) the highest priority, which
        would make ``RTSP_*`` overrides silently inert. Reordering is the whole point of
        this override: in containers, env is the only thing an operator can change.
        """

        return (env_settings, init_settings, dotenv_settings, file_secret_settings)

    @property
    def hop_samples(self) -> int:
        return self.audio.sample_rate * self.asr.hop_ms // 1000

    @property
    def interim_window_samples(self) -> int:
        return self.audio.sample_rate * self.asr.interim_window_ms // 1000

    @property
    def final_window_samples(self) -> int:
        return self.audio.sample_rate * self.asr.final_window_ms // 1000

    @property
    def max_segment_samples(self) -> int:
        return self.audio.sample_rate * self.asr.max_segment_ms // 1000


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"config profile not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config profile must be a mapping: {path}")
    return raw


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(profile: str | Path | None = None, *, base: Path | None = None) -> AppConfig:
    """Load ``base.yaml`` then a profile, then apply ``RTSP_*`` environment overrides."""

    data = _read_yaml(base or DEFAULT_CONFIG)
    if profile is not None:
        path = Path(profile)
        if not path.exists():
            path = CONFIG_DIR / f"{profile}.yaml"
        data = _deep_merge(data, _read_yaml(path))
    return AppConfig(**data)


def config_from_env() -> AppConfig:
    """Entry point used by the server: ``RTSP_PROFILE`` selects the profile."""

    profile = os.environ.get("RTSP_PROFILE")
    return load_config(profile)
