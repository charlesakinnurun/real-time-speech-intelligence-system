"""Shared fixtures: synthetic audio, config profiles, and a fake-backend session builder."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

from rt_speech.asr.fake import FakeASR
from rt_speech.config import AppConfig, load_config
from rt_speech.pipeline.session import NullSink, StreamingSession

SAMPLE_RATE = 16_000


def tone(seconds: float, frequency: float = 180.0, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    fade = int(0.02 * SAMPLE_RATE)
    envelope = np.ones_like(t)
    if t.size > 2 * fade > 0:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (amplitude * envelope * np.sin(2 * math.pi * frequency * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def pcm_bytes(samples: np.ndarray) -> bytes:
    return np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


@pytest.fixture
def test_config() -> AppConfig:
    return load_config("test")


@pytest.fixture
def session_factory(test_config: AppConfig) -> Iterator:
    def build(*, interim=None, final=None) -> tuple[StreamingSession, NullSink]:
        sink = NullSink()
        session = StreamingSession(
            "test-session",
            test_config,
            sink,
            interim_backend=interim or FakeASR("fake-small"),
            final_backend=final or FakeASR("fake-large"),
        )
        return session, sink

    yield build
