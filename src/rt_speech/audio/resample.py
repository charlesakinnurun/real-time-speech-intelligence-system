"""Audio loading and resampling for file/CLI ingest.

The pipeline itself only ever sees 16 kHz mono float32. Conversion happens here, once, so
a bad resampler cannot silently degrade WER in the middle of a stream.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rt_speech.audio.frames import FloatArray, Int16Array, float_to_pcm16
from rt_speech.errors import BackendUnavailableError, ProtocolError

TARGET_RATE = 16_000


def resample(x: FloatArray, src_rate: int, dst_rate: int = TARGET_RATE) -> FloatArray:
    if src_rate == dst_rate:
        return x.astype(np.float32, copy=False)
    if x.size == 0:
        return x.astype(np.float32, copy=False)
    try:
        import soxr
    except ImportError as exc:  # pragma: no cover - dependency is in the base image
        raise BackendUnavailableError("soxr is required to resample audio") from exc
    # soxr is band-limited; a naive decimation would alias 4 kHz+ energy into the speech
    # band and inflate WER in a way that looks like a model problem.
    return np.asarray(soxr.resample(x, src_rate, dst_rate, quality="HQ"), dtype=np.float32)


def load_audio(path: str, *, target_rate: int = TARGET_RATE) -> Int16Array:
    """Load any soundfile-readable file as 16 kHz mono PCM16.

    Falls back to the stdlib ``wave`` reader for PCM WAV when ``soundfile`` is absent, so
    ``make demo`` works on a bare install. Compressed formats then fail loudly instead of
    producing garbage.
    """

    try:
        import soundfile as sf
    except ImportError:
        return _load_wav_stdlib(path, target_rate)

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if data.size == 0:
        raise ProtocolError(f"audio file is empty: {path}")
    mono: FloatArray = data.mean(axis=1).astype(np.float32)
    mono = resample(mono, int(rate), target_rate)
    return float_to_pcm16(mono)


def load_audio_bytes(payload: bytes, *, target_rate: int = TARGET_RATE) -> Int16Array:
    """Decode an uploaded audio blob. Same conversions as :func:`load_audio`."""

    if not payload:
        raise ProtocolError("empty audio payload")
    try:
        import io

        import soundfile as sf
    except ImportError:
        return _decode_wav_bytes(payload, target_rate)

    data, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    if data.size == 0:
        raise ProtocolError("audio payload contains no samples")
    mono: FloatArray = data.mean(axis=1).astype(np.float32)
    mono = resample(mono, int(rate), target_rate)
    return float_to_pcm16(mono)


def _decode_wav_bytes(payload: bytes, target_rate: int) -> Int16Array:
    import io
    import wave

    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except wave.Error as exc:
        raise BackendUnavailableError(
            "soundfile is required for non-WAV input; install it or upload 16-bit PCM WAV"
        ) from exc

    if width != 2:
        raise ProtocolError(f"stdlib WAV reader only supports 16-bit PCM, got {width * 8}-bit")
    if not frames:
        raise ProtocolError("audio payload contains no samples")
    raw = np.frombuffer(frames, dtype="<i2").astype(np.int16)
    if channels > 1:
        raw = raw.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if rate != target_rate:
        raw = float_to_pcm16(resample(raw.astype(np.float32) / 32768.0, rate, target_rate))
    return raw


def _load_wav_stdlib(path: str, target_rate: int) -> Int16Array:
    import wave

    try:
        with wave.open(path, "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except wave.Error as exc:
        raise BackendUnavailableError(
            "soundfile is required for non-WAV input; install it or convert to 16-bit PCM WAV"
        ) from exc

    if width != 2:
        raise ProtocolError(f"stdlib WAV reader only supports 16-bit PCM, got {width * 8}-bit")
    if not frames:
        raise ProtocolError(f"audio file is empty: {path}")
    raw = np.frombuffer(frames, dtype="<i2").astype(np.int16)
    if channels > 1:
        raw = raw.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if rate != target_rate:
        raw = float_to_pcm16(resample(raw.astype(np.float32) / 32768.0, rate, target_rate))
    return raw


def rms_dbfs(samples: NDArray[np.float32]) -> float:
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples))) + 1e-12)
    return 20.0 * float(np.log10(rms))
