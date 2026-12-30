"""Deterministic ASR double.

Used by the test profile, the integration test, and ``make demo-null``. It is deliberately
*not* a language model: it emits a fixed vocabulary at a fixed cadence derived from audio
duration. That is enough to exercise the streaming machinery (agreement gating, segment
lifecycle, timestamp offsets, backpressure) at zero cost, and it makes the tests fast and
non-flaky.

Honesty note: any benchmark run against this backend is meaningless for accuracy. The
``model`` name includes ``fake`` so it cannot be mistaken in an artifact.
"""

from __future__ import annotations

import time

from rt_speech.asr.base import ASRResult, Word

VOCAB = (
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "the",
    "lazy",
    "dog",
    "and",
    "then",
    "we",
    "review",
    "the",
    "action",
    "items",
)


class FakeASR:
    name = "fake"
    supports_word_timestamps = True

    def __init__(
        self,
        model: str = "fake-small",
        *,
        word_every_s: float = 0.4,
        latency_s: float = 0.0,
    ) -> None:
        self.model = model
        self._word_every = word_every_s
        self._latency = latency_s

    def warmup(self) -> None:
        return None

    def transcribe(
        self,
        audio: object,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = True,
    ) -> ASRResult:
        import numpy as np

        started = time.perf_counter()
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = samples.size / 16_000
        if self._latency:
            time.sleep(self._latency)

        count = max(1, int(duration / self._word_every))
        step = duration / count if count else 0.0
        words = tuple(
            Word(
                start=index * step,
                end=min(duration, (index + 1) * step) if step else duration,
                text=VOCAB[index % len(VOCAB)],
                probability=1.0,
            )
            for index in range(count)
        )
        return ASRResult(
            text=" ".join(word.text for word in words),
            words=words if word_timestamps else (),
            language=language or "en",
            language_probability=1.0,
            audio_duration=duration,
            decode_seconds=time.perf_counter() - started,
            model=self.model,
            backend=self.name,
        )
