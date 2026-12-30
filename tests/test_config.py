from __future__ import annotations

import pytest
from pydantic import ValidationError

from rt_speech.config import AppConfig, load_config


def test_base_profile_is_valid() -> None:
    config = load_config()
    assert config.audio.sample_rate == 16_000
    assert config.vad.speech_end_threshold <= config.vad.speech_start_threshold
    assert config.asr.max_segment_ms >= config.asr.final_window_ms


def test_test_profile_overrides_are_applied() -> None:
    config = load_config("test")
    assert config.vad.backend == "energy"
    assert config.asr.interim_backend == "fake"
    assert config.asr.hop_ms == 500


def test_hop_samples_match_configuration() -> None:
    config = load_config("test")
    assert config.hop_samples == 8_000


def test_env_override_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RTSP_ASR__HOP_MS", "250")
    config = load_config("test")
    assert config.asr.hop_ms == 250


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(asr={"not_a_real_key": 1})  # type: ignore[arg-type]


def test_invalid_hysteresis_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(vad={"speech_start_threshold": 0.3, "speech_end_threshold": 0.8})  # type: ignore[arg-type]


def test_resampling_is_not_allowed_in_the_pipeline() -> None:
    with pytest.raises(ValidationError):
        AppConfig(audio={"sample_rate": 44_100})  # type: ignore[arg-type]


def test_profile_must_exist() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does-not-exist")
