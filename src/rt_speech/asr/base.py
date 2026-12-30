"""ASR backend contract.

Backends are synchronous, batch-oriented, and dumb: they take mono float32 audio at
16 kHz and return text plus word timings **relative to the given audio**. Absolute
timestamps are the caller's job, which keeps every backend trivially testable and prevents
off-by-one-window bugs from leaking into model code.

Word timings are mandatory for downstream alignment (Phase 2). A backend that cannot
produce them must say so via ``supports_word_timestamps = False`` so the aligner can fall
back to forced alignment instead of silently emitting speaker-less words.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Word:
    start: float
    end: float
    text: str
    probability: float = 1.0

    def shifted(self, offset_s: float) -> Word:
        return Word(
            start=self.start + offset_s,
            end=self.end + offset_s,
            text=self.text,
            probability=self.probability,
        )


@dataclass(frozen=True, slots=True)
class ASRResult:
    text: str
    words: tuple[Word, ...] = ()
    language: str | None = None
    language_probability: float | None = None
    audio_duration: float = 0.0
    decode_seconds: float = 0.0
    model: str = ""
    backend: str = ""
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def real_time_factor(self) -> float:
        if self.audio_duration <= 0:
            return 0.0
        return self.decode_seconds / self.audio_duration


@runtime_checkable
class ASRBackend(Protocol):
    name: str
    model: str
    supports_word_timestamps: bool

    def transcribe(
        self,
        audio: FloatArray,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = True,
    ) -> ASRResult: ...

    def warmup(self) -> None: ...
