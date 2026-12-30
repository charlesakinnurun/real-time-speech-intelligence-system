"""Text embeddings for the dense half of hybrid search.

``HashingEmbedder`` is a **lexical** feature hasher: signed hashing of unigrams and bigrams
into a fixed vector, sublinear term frequency, L2 normalised. It captures morphology and
phrase overlap but not synonymy. That is a real limitation and the honest default for a
project that must run offline: `docs/BENCHMARKS.md` reports dense-only retrieval with it as
a *baseline*, not as "semantic search".

``SentenceTransformerEmbedder`` is the production path and is loaded lazily so the default
install does not pull torch.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
from numpy.typing import NDArray

from rt_speech.diarization.base import l2_normalize
from rt_speech.store.search import tokenize

Vector = NDArray[np.float32]


def _bucket(token: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    sign = 1.0 if value & 1 else -1.0
    return value % dimension, sign


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self.dimension = dimension

    def _features(self, text: str) -> dict[str, int]:
        tokens = tokenize(text)
        counts: dict[str, int] = {}
        for token in tokens:
            counts[f"u:{token}"] = counts.get(f"u:{token}", 0) + 1
        for left, right in itertools.pairwise(tokens):
            key = f"b:{left}_{right}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def embed(self, text: str) -> Vector:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for feature, count in self._features(text).items():
            index, sign = _bucket(feature, self.dimension)
            vector[index] += sign * (1.0 + np.log1p(count))
        return l2_normalize(vector)

    def embed_batch(self, texts: list[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self.embed(text) for text in texts])


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_id = model
        self.dimension = 384
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            from rt_speech.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "sentence-transformers is required for semantic embeddings"
            ) from exc
        model = SentenceTransformer(self._model_id)
        self.dimension = int(model.get_sentence_embedding_dimension())
        self._model = model
        return model

    def embed(self, text: str) -> Vector:
        model = self._load()
        raw = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)  # type: ignore[attr-defined]
        return np.asarray(raw, dtype=np.float32).reshape(-1)

    def embed_batch(self, texts: list[str]) -> Vector:
        model = self._load()
        raw = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # type: ignore[attr-defined]
        return np.asarray(raw, dtype=np.float32)


def build_text_embedder(
    name: str, *, dimension: int, model: str
) -> HashingEmbedder | SentenceTransformerEmbedder:
    if name == "hashing":
        return HashingEmbedder(dimension)
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"unknown text embedder: {name}")
