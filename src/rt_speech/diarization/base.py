"""Diarization contracts.

Two abstractions, deliberately separate:

* **EmbeddingModel** turns audio into a fixed-length vector. It knows nothing about
  speakers, clusters, or time.
* **Diarizer** turns a whole recording into labelled turns (offline, pyannote).

Everything in between — clustering, reconciliation, alignment — is plain numpy and is
tested without a model. That split is why the DER machinery can be validated on a laptop
with no Hugging Face token, and why swapping embedders is a config change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from rt_speech.types import SpeakerTurn

FloatArray = NDArray[np.float32]
Embedding = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class EmbeddedTurn:
    """A time span plus the speaker vector extracted from it."""

    start: float
    end: float
    embedding: Embedding
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@runtime_checkable
class EmbeddingModel(Protocol):
    name: str
    dimension: int | None

    def embed(self, audio: FloatArray) -> Embedding: ...

    def warmup(self) -> None: ...


@runtime_checkable
class Diarizer(Protocol):
    name: str

    def diarize(self, audio: FloatArray, *, sample_rate: int = 16_000) -> list[SpeakerTurn]: ...


def l2_normalize(vector: Embedding) -> Embedding:
    """Unit-length copy. Cosine distance is the only metric we use, so this is required."""

    norm = float(np.linalg.norm(vector))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def cosine_distance(a: Embedding, b: Embedding) -> float:
    """1 - cosine similarity, in [0, 2]. Returns 1.0 for a zero vector (no evidence)."""

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 1.0
    similarity = float(np.dot(a, b) / denom)
    return float(np.clip(1.0 - similarity, 0.0, 2.0))


def centroid(vectors: list[Embedding], weights: list[float] | None = None) -> Embedding:
    """Weighted mean, renormalised. Weights default to 1.0 per vector."""

    if not vectors:
        raise ValueError("centroid of an empty set is undefined")
    stack = np.stack([l2_normalize(vector) for vector in vectors]).astype(np.float64)
    if weights is None:
        weights_arr = np.ones(len(vectors), dtype=np.float64)
    else:
        weights_arr = np.asarray(weights, dtype=np.float64)
    weights_arr = np.clip(weights_arr, 1e-6, None)
    weights_arr = weights_arr / weights_arr.sum()
    return l2_normalize((stack * weights_arr[:, None]).sum(axis=0).astype(np.float32))
