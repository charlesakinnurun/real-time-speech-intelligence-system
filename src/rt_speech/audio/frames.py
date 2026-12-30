"""PCM framing and the session ring buffer.

The buffer is the single source of truth for audio. Every downstream consumer (VAD, ASR,
diarization) reads *absolute sample ranges* from it rather than receiving copies, which
keeps timestamps monotonic and makes seek/rewind possible when diarization reconciliation
needs to look back 120 seconds.

The sample clock is ``total_samples_written`` — derived purely from how many samples
arrived. It never reads the wall clock, so a stalled network cannot shift timestamps.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rt_speech.errors import AudioOutOfRangeError, ProtocolError

Int16Array = NDArray[np.int16]
FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One client frame, already located on the absolute sample clock."""

    seq: int
    start_sample: int
    samples: Int16Array

    @property
    def end_sample(self) -> int:
        return self.start_sample + int(self.samples.size)


def pcm16_to_float(samples: Int16Array) -> FloatArray:
    """Convert int16 PCM to float32 in [-1, 1). Exact for all int16 inputs."""

    if samples.dtype != np.int16:
        raise ProtocolError(f"expected int16 PCM, got {samples.dtype}")
    return (samples.astype(np.float32) / 32768.0).astype(np.float32)


def float_to_pcm16(samples: FloatArray) -> Int16Array:
    """Map float32 in [-1, 1] to int16, exactly invertible for int16-derived input.

    The asymmetric scale (32768) is the two's-complement full-scale mapping. Using 32767
    would make ``int16 -> float -> int16`` lossy at both extremes, which silently corrupts
    round-trip tests and any audio we write back to disk.
    """

    scaled = np.round(np.clip(samples, -1.0, 1.0) * 32768.0)
    return np.clip(scaled, -32768.0, 32767.0).astype(np.int16)


def bytes_to_pcm16(payload: bytes) -> Int16Array:
    """Decode little-endian PCM16. Odd-length payloads are a protocol error, not a guess."""

    if len(payload) % 2 != 0:
        raise ProtocolError(f"PCM16 payload must have an even byte length, got {len(payload)}")
    return np.frombuffer(payload, dtype="<i2").astype(np.int16, copy=False)


class RingBuffer:
    """Fixed-capacity, thread-safe circular buffer over absolute sample indices.

    Reads beyond the newest sample are clamped; reads that start before the oldest
    retained sample raise :class:`AudioOutOfRangeError` rather than returning silence, because
    silently substituting zeros would corrupt WER and DER measurements.
    """

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._capacity = int(capacity_samples)
        self._buffer = np.zeros(self._capacity, dtype=np.int16)
        self._write = 0
        self._total = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total

    @property
    def oldest_sample(self) -> int:
        with self._lock:
            return max(0, self._total - self._capacity)

    def append(self, samples: Int16Array) -> int:
        """Append samples and return the new absolute end index."""

        if samples.ndim != 1:
            raise ValueError("samples must be one-dimensional")
        if samples.dtype != np.int16:
            raise ProtocolError(f"ring buffer accepts int16 only, got {samples.dtype}")
        if samples.size == 0:
            return self.total_samples
        if samples.size > self._capacity:
            # Silently keeping the tail would desynchronise the absolute sample clock
            # (total_samples is the timestamp source), so this is a hard error.
            raise ValueError(
                f"append of {samples.size} samples exceeds ring capacity {self._capacity}"
            )

        count = int(samples.size)
        with self._lock:
            write = self._write
            first = min(count, self._capacity - write)
            self._buffer[write : write + first] = samples[:first]
            remainder = count - first
            if remainder:
                self._buffer[0:remainder] = samples[first:]
            self._write = (write + count) % self._capacity
            self._total += count
            return self._total

    def read(self, start: int, end: int) -> Int16Array:
        """Copy ``[start, end)`` out of the buffer, clamped at the newest sample."""

        if start < 0:
            raise ValueError("start must be non-negative")
        with self._lock:
            stop = min(end, self._total)
            oldest = max(0, self._total - self._capacity)
            if stop <= start:
                return np.empty(0, dtype=np.int16)
            if start < oldest:
                raise AudioOutOfRangeError(
                    "requested audio has been evicted from the ring buffer",
                    detail=f"start={start} oldest={oldest} total={self._total}",
                )
            offset = start % self._capacity
            indices = (np.arange(stop - start, dtype=np.int64) + offset) % self._capacity
            return self._buffer[indices].copy()

    def latest(self, count: int) -> Int16Array:
        total = self.total_samples
        start = max(0, total - count)
        return self.read(start, total)

    def reset(self) -> None:
        with self._lock:
            self._buffer.fill(0)
            self._write = 0
            self._total = 0


class FrameSplitter:
    """Split arbitrary byte payloads into fixed-size PCM16 frames.

    Clients that send 20 ms frames pass through untouched. Clients that send larger blobs
    are split deterministically so timestamps stay exact; trailing partial frames are
    carried over to the next payload instead of being padded with silence.
    """

    def __init__(self, frame_bytes: int, *, sample_rate: int = 16_000) -> None:
        if frame_bytes <= 0 or frame_bytes % 2:
            raise ValueError("frame_bytes must be a positive even number")
        self._frame_bytes = frame_bytes
        self._sample_rate = sample_rate
        self._carry = b""
        self._frame_index = 0
        self._samples_written = 0

    @property
    def frame_samples(self) -> int:
        return self._frame_bytes // 2

    @property
    def samples_written(self) -> int:
        return self._samples_written

    def feed(self, payload: bytes) -> list[AudioFrame]:
        if not payload:
            return []
        data = self._carry + payload
        whole = len(data) // self._frame_bytes
        frames: list[AudioFrame] = []
        for index in range(whole):
            chunk = data[index * self._frame_bytes : (index + 1) * self._frame_bytes]
            samples = np.frombuffer(chunk, dtype="<i2").astype(np.int16, copy=False)
            frames.append(
                AudioFrame(
                    seq=self._frame_index,
                    start_sample=self._samples_written,
                    samples=samples,
                )
            )
            self._frame_index += 1
            self._samples_written += int(samples.size)
        self._carry = data[whole * self._frame_bytes :]
        return frames

    def flush(self) -> AudioFrame | None:
        """Emit the trailing partial frame (used only at end-of-stream)."""

        if not self._carry:
            return None
        padded = self._carry + b"\x00" * (self._frame_bytes - len(self._carry))
        samples = np.frombuffer(padded, dtype="<i2").astype(np.int16, copy=False)
        frame = AudioFrame(
            seq=self._frame_index,
            start_sample=self._samples_written,
            samples=samples,
        )
        self._frame_index += 1
        self._samples_written += int(samples.size)
        self._carry = b""
        return frame
