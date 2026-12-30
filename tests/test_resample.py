from __future__ import annotations

import wave

import numpy as np
import pytest

from rt_speech.audio.resample import load_audio, rms_dbfs
from rt_speech.errors import ProtocolError


def write_pcm_wav(path, samples: np.ndarray, rate: int = 16_000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(pcm * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm16.tobytes())


def test_load_audio_reads_16k_wav_losslessly(tmp_path) -> None:
    samples = (0.25 * np.sin(2 * np.pi * 200 * np.arange(1600) / 16_000)).astype(np.float32)
    path = tmp_path / "tone.wav"
    write_pcm_wav(path, samples)

    loaded = load_audio(str(path))
    assert loaded.dtype == np.int16
    assert loaded.size == 1600
    np.testing.assert_array_equal(loaded, np.round(samples * 32768.0).astype(np.int16))


def test_load_audio_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.wav"
    write_pcm_wav(path, np.zeros(0, dtype=np.float32))
    with pytest.raises(ProtocolError):
        load_audio(str(path))


def test_load_audio_requires_conversion_for_other_rates(tmp_path) -> None:
    path = tmp_path / "8k.wav"
    write_pcm_wav(path, np.zeros(800, dtype=np.float32), rate=8_000)
    try:
        import soxr  # noqa: F401
    except ImportError:
        from rt_speech.errors import BackendUnavailableError

        with pytest.raises(BackendUnavailableError):
            load_audio(str(path))
    else:
        assert load_audio(str(path)).size == 1600


def test_rms_dbfs_of_digital_silence_is_very_low() -> None:
    assert rms_dbfs(np.zeros(160, dtype=np.float32)) < -100.0


def test_rms_dbfs_of_full_scale_sine_is_about_minus_three_db() -> None:
    t = np.arange(16_000, dtype=np.float32) / 16_000
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    assert -3.5 < rms_dbfs(sine) < -2.5
