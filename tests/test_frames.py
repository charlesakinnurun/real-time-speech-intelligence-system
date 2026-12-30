from __future__ import annotations

import itertools

import numpy as np
import pytest

from rt_speech.audio.frames import (
    FrameSplitter,
    RingBuffer,
    bytes_to_pcm16,
    float_to_pcm16,
    pcm16_to_float,
)
from rt_speech.errors import AudioOutOfRangeError, ProtocolError


def test_ring_buffer_roundtrip() -> None:
    buffer = RingBuffer(100)
    data = np.arange(10, dtype=np.int16)
    assert buffer.append(data) == 10
    assert buffer.append(np.arange(10, 20, dtype=np.int16)) == 20
    np.testing.assert_array_equal(buffer.read(0, 20), np.arange(20, dtype=np.int16))
    np.testing.assert_array_equal(buffer.read(5, 12), np.arange(5, 12, dtype=np.int16))


def test_ring_buffer_wraparound_preserves_order() -> None:
    buffer = RingBuffer(16)
    buffer.append(np.arange(10, dtype=np.int16))
    buffer.append(np.arange(10, 20, dtype=np.int16))  # forces wraparound
    np.testing.assert_array_equal(buffer.read(4, 20), np.arange(4, 20, dtype=np.int16))
    assert buffer.oldest_sample == 4
    assert buffer.total_samples == 20


def test_ring_buffer_eviction_is_an_error_not_silence() -> None:
    buffer = RingBuffer(8)
    buffer.append(np.arange(6, dtype=np.int16))
    buffer.append(np.arange(6, 12, dtype=np.int16))
    assert buffer.total_samples == 12
    assert buffer.oldest_sample == 4
    with pytest.raises(AudioOutOfRangeError):
        buffer.read(0, 4)
    np.testing.assert_array_equal(buffer.read(4, 12), np.arange(4, 12, dtype=np.int16))


def test_oversized_append_is_rejected_rather_than_truncated() -> None:
    with pytest.raises(ValueError):
        RingBuffer(8).append(np.zeros(9, dtype=np.int16))


def test_ring_buffer_clamps_ragged_end() -> None:
    buffer = RingBuffer(64)
    buffer.append(np.arange(10, dtype=np.int16))
    np.testing.assert_array_equal(buffer.read(8, 50), np.arange(8, 10, dtype=np.int16))


def test_ring_buffer_rejects_float_samples() -> None:
    with pytest.raises(ProtocolError):
        RingBuffer(16).append(np.zeros(4, dtype=np.float32))


def test_frame_splitter_reassembles_exactly() -> None:
    splitter = FrameSplitter(frame_bytes=640)
    frames = splitter.feed(b"\x01\x00" * 480)  # 30 ms: one full frame + carry
    assert len(frames) == 1
    assert frames[0].start_sample == 0
    assert frames[0].samples.size == 320

    tail = splitter.feed(b"\x02\x00" * 160)  # completes the second frame
    assert len(tail) == 1
    assert tail[0].start_sample == 320
    assert splitter.samples_written == 640
    assert splitter.flush() is None


def test_frame_splitter_flush_pads_only_at_end_of_stream() -> None:
    splitter = FrameSplitter(frame_bytes=640)
    assert splitter.feed(b"\x00\x00" * 10) == []
    frame = splitter.flush()
    assert frame is not None
    assert frame.samples.size == 320
    assert splitter.samples_written == 320


def test_frame_splitter_keeps_timestamps_monotonic_across_odd_payloads() -> None:
    splitter = FrameSplitter(frame_bytes=640)
    starts: list[int] = []
    for size in (321, 999, 17, 2000, 640):
        starts.extend(frame.start_sample for frame in splitter.feed(b"\x00\x00" * size))
    assert starts == sorted(starts)
    assert all(b > a for a, b in itertools.pairwise(starts))


def test_pcm_conversion_is_exact_and_bounded() -> None:
    samples = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    floats = pcm16_to_float(samples)
    assert floats.dtype == np.float32
    assert floats.min() >= -1.0 and floats.max() < 1.0
    expected = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    np.testing.assert_array_equal(float_to_pcm16(floats), expected)


def test_bytes_to_pcm16_rejects_odd_length() -> None:
    with pytest.raises(ProtocolError):
        bytes_to_pcm16(b"\x00\x00\x00")
