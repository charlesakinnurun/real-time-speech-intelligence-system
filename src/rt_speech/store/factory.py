"""Backend selection from configuration."""

from __future__ import annotations

from rt_speech.config import AppConfig
from rt_speech.errors import ConfigError
from rt_speech.store.base import TranscriptStore
from rt_speech.store.embeddings import build_text_embedder
from rt_speech.store.postgres_store import PostgresStore
from rt_speech.store.sqlite_store import SQLiteStore


def build_store(config: AppConfig) -> TranscriptStore:
    storage = config.storage
    search = config.search
    embedder = build_text_embedder(
        search.embedder, dimension=search.dimension, model=search.embedding_model
    )

    if storage.backend == "sqlite":
        return SQLiteStore(
            storage.sqlite_path,
            embedder=embedder,
            rrf_k=search.rrf_k,
            candidates=search.candidates,
            dense_enabled=search.dense_enabled,
        )
    if storage.backend == "postgres":
        if not storage.postgres_dsn:
            raise ConfigError("storage.postgres_dsn is required when backend=postgres")
        return PostgresStore(
            storage.postgres_dsn,
            embedder=embedder,
            rrf_k=search.rrf_k,
            candidates=search.candidates,
            dense_enabled=search.dense_enabled,
        )
    raise ConfigError(f"unknown storage backend: {storage.backend}")
