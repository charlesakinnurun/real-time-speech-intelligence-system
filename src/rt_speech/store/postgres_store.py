"""Postgres + pgvector backend — the shared-deployment path.

Same contract as the SQLite backend: ``ts_rank`` for lexical, cosine distance for dense, and
the *same* RRF fusion code from ``store/search.py`` so the two cannot silently diverge.

Status: **not executed in this repository's fast test lane** (it needs a Postgres server with
the pgvector extension). It is exercised when ``RTSP_TEST_POSTGRES_DSN`` is set; the
conformance suite runs the identical assertions against both backends. Until that runs on
real infrastructure, treat this module as reviewed-but-unverified and say so in the README.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from rt_speech.errors import BackendUnavailableError
from rt_speech.store.base import SearchFilters, SearchHit, SessionRecord
from rt_speech.store.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from rt_speech.store.search import make_snippet, rrf_fuse
from rt_speech.types import Segment, SpeakerTurn, TranscriptDocument, WordTiming

log = logging.getLogger(__name__)


def _schema(dimension: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT,
    created_at  DOUBLE PRECISION NOT NULL,
    duration_s  DOUBLE PRECISION NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'complete',
    backend     JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    segment_id  TEXT NOT NULL,
    speaker     TEXT,
    start_s     DOUBLE PRECISION NOT NULL,
    end_s       DOUBLE PRECISION NOT NULL,
    text        TEXT NOT NULL,
    words       JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence  DOUBLE PRECISION,
    embedding   vector({dimension}),
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(text, ''))) STORED,
    UNIQUE (session_id, segment_id)
);

CREATE INDEX IF NOT EXISTS segments_session_idx ON segments (session_id);
CREATE INDEX IF NOT EXISTS segments_speaker_idx ON segments (speaker);
CREATE INDEX IF NOT EXISTS segments_time_idx ON segments (start_s, end_s);
CREATE INDEX IF NOT EXISTS segments_tsv_idx ON segments USING GIN (tsv);
CREATE INDEX IF NOT EXISTS segments_embedding_idx ON segments
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS turns (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    speaker    TEXT NOT NULL,
    start_s    DOUBLE PRECISION NOT NULL,
    end_s      DOUBLE PRECISION NOT NULL,
    overlap    BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS turns_session_idx ON turns (session_id);
"""


def _vector_literal(vector: Any) -> str:
    return "[" + ",".join(f"{float(value):.6f}" for value in vector) + "]"


class PostgresStore:
    name = "postgres"

    def __init__(
        self,
        dsn: str,
        *,
        embedder: HashingEmbedder | SentenceTransformerEmbedder,
        rrf_k: int = 60,
        candidates: int = 50,
        dense_enabled: bool = True,
    ) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BackendUnavailableError(
                "psycopg is required for the postgres backend: pip install 'psycopg[binary]'"
            ) from exc

        self._conn = psycopg.connect(dsn, row_factory=dict_row, autocommit=False)
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._candidates = candidates
        self._dense_enabled = dense_enabled
        with self._conn, self._conn.cursor() as cursor:
            cursor.execute(_schema(int(embedder.dimension)))

    # -- writes ------------------------------------------------------------------
    def save_document(
        self,
        document: TranscriptDocument,
        *,
        title: str | None = None,
        status: str = "complete",
    ) -> str:
        with self._conn, self._conn.cursor() as cursor:
            cursor.execute("DELETE FROM sessions WHERE id = %s", (document.session_id,))
            cursor.execute(
                "INSERT INTO sessions (id, title, created_at, duration_s, status, backend)"
                " VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
                (
                    document.session_id,
                    title,
                    time.time(),
                    document.duration,
                    status,
                    json.dumps(document.backend),
                ),
            )
            for segment in document.segments:
                embedding = (
                    _vector_literal(self._embedder.embed(segment.text))
                    if segment.text.strip()
                    else None
                )
                cursor.execute(
                    "INSERT INTO segments (session_id, segment_id, speaker, start_s, end_s,"
                    " text, words, confidence, embedding)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::vector)",
                    (
                        document.session_id,
                        segment.segment_id,
                        segment.speaker,
                        segment.start,
                        segment.end,
                        segment.text,
                        json.dumps([word.model_dump() for word in segment.words]),
                        segment.speaker_confidence,
                        embedding,
                    ),
                )
            for turn in document.turns:
                cursor.execute(
                    "INSERT INTO turns (session_id, speaker, start_s, end_s, overlap)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    (document.session_id, turn.speaker, turn.start, turn.end, turn.overlap),
                )
        return document.session_id

    def delete_session(self, session_id: str) -> bool:
        with self._conn, self._conn.cursor() as cursor:
            cursor.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
            return bool(cursor.rowcount > 0)

    # -- reads -------------------------------------------------------------------
    def get_document(self, session_id: str) -> TranscriptDocument | None:
        with self._conn.cursor() as cursor:
            cursor.execute("SELECT id, backend FROM sessions WHERE id = %s", (session_id,))
            session = cursor.fetchone()
            if session is None:
                return None
            cursor.execute(
                "SELECT * FROM segments WHERE session_id = %s ORDER BY start_s", (session_id,)
            )
            rows = cursor.fetchall()
            cursor.execute(
                "SELECT speaker, start_s, end_s, overlap FROM turns"
                " WHERE session_id = %s ORDER BY start_s",
                (session_id,),
            )
            turns = cursor.fetchall()

        segments = [
            Segment(
                segment_id=row["segment_id"],
                session_id=session_id,
                text=row["text"],
                words=[WordTiming(**word) for word in row["words"]],
                start=row["start_s"],
                end=row["end_s"],
                speaker=row["speaker"],
                speaker_confidence=row["confidence"],
            )
            for row in rows
        ]
        return TranscriptDocument(
            session_id=session_id,
            segments=segments,
            turns=[
                SpeakerTurn(
                    speaker=turn["speaker"],
                    start=turn["start_s"],
                    end=turn["end_s"],
                    overlap=turn["overlap"],
                )
                for turn in turns
            ],
            speaker_ids=sorted({segment.speaker for segment in segments if segment.speaker}),
            backend=session["backend"] or {},
        )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._conn.cursor() as cursor:
            cursor.execute(self._session_sql() + " WHERE s.id = %s", (session_id,))
            row = cursor.fetchone()
        return self._record(row) if row else None

    def list_sessions(self, *, limit: int = 50, offset: int = 0) -> list[SessionRecord]:
        with self._conn.cursor() as cursor:
            cursor.execute(
                self._session_sql() + " ORDER BY s.created_at DESC LIMIT %s OFFSET %s",
                (max(1, limit), max(0, offset)),
            )
            rows = cursor.fetchall()
        return [self._record(row) for row in rows]

    @staticmethod
    def _session_sql() -> str:
        return (
            "SELECT s.*,"
            " (SELECT COUNT(*) FROM segments WHERE session_id = s.id) AS n,"
            " (SELECT ARRAY_AGG(DISTINCT speaker) FROM segments"
            "  WHERE session_id = s.id AND speaker IS NOT NULL) AS spk"
            " FROM sessions s"
        )

    @staticmethod
    def _record(row: dict[str, Any]) -> SessionRecord:
        return SessionRecord(
            session_id=row["id"],
            title=row["title"],
            created_at=float(row["created_at"]),
            duration_s=float(row["duration_s"]),
            status=row["status"],
            segment_count=int(row["n"]),
            speakers=sorted(row.get("spk") or []),
            backend=row["backend"] or {},
            error=row["error"],
        )

    # -- retrieval ---------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = 20,
    ) -> list[SearchHit]:
        filters = filters or SearchFilters()
        if not query.strip() or limit <= 0:
            return []

        lexical = self._lexical_candidates(query, filters)
        dense = self._dense_candidates(query, filters) if self._dense_enabled else []
        if not lexical and not dense:
            return []

        fused = rrf_fuse([lexical, dense], k=self._rrf_k)[:limit]
        lexical_rank = {row_id: rank for rank, row_id in enumerate(lexical, start=1)}
        dense_rank = {row_id: rank for rank, row_id in enumerate(dense, start=1)}
        rows = self._fetch_rows([row_id for row_id, _ in fused])

        hits: list[SearchHit] = []
        for row_id, score in fused:
            row = rows.get(row_id)
            if row is None:
                continue
            hits.append(
                SearchHit(
                    session_id=row["session_id"],
                    segment_id=row["segment_id"],
                    speaker=row["speaker"],
                    start=row["start_s"],
                    end=row["end_s"],
                    text=row["text"],
                    snippet=make_snippet(row["text"], query),
                    score=round(float(score), 6),
                    bm25_rank=lexical_rank.get(row_id),
                    dense_rank=dense_rank.get(row_id),
                )
            )
        return hits

    def _lexical_candidates(self, query: str, filters: SearchFilters) -> list[int]:
        where, params = self._filter_clause(filters)
        sql = (
            "SELECT id FROM segments"  # noqa: S608 - fixed clauses, bound values
            f" WHERE tsv @@ websearch_to_tsquery('english', %s){where}"
            " ORDER BY ts_rank(tsv, websearch_to_tsquery('english', %s)) DESC LIMIT %s"
        )
        try:
            with self._conn.cursor() as cursor:
                cursor.execute(sql, [query, *params, query, self._candidates])
                return [int(row["id"]) for row in cursor.fetchall()]
        except Exception:
            # A malformed tsquery must degrade to "no lexical hits", not a 500. Dense
            # retrieval still returns something useful.
            log.warning("lexical query failed", exc_info=True)
            return []

    def _dense_candidates(self, query: str, filters: SearchFilters) -> list[int]:
        vector = _vector_literal(self._embedder.embed(query))
        where, params = self._filter_clause(filters)
        sql = (
            f"SELECT id FROM segments WHERE embedding IS NOT NULL{where}"  # noqa: S608
            " ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        with self._conn.cursor() as cursor:
            cursor.execute(sql, [vector, *params, self._candidates])
            return [int(row["id"]) for row in cursor.fetchall()]

    @staticmethod
    def _filter_clause(filters: SearchFilters) -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if filters.session_id:
            clauses.append("session_id = %s")
            params.append(filters.session_id)
        if filters.speaker:
            clauses.append("speaker = %s")
            params.append(filters.speaker)
        if filters.start is not None:
            clauses.append("end_s >= %s")
            params.append(filters.start)
        if filters.end is not None:
            clauses.append("start_s <= %s")
            params.append(filters.end)
        where = f" AND {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _fetch_rows(self, row_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not row_ids:
            return {}
        with self._conn.cursor() as cursor:
            cursor.execute("SELECT * FROM segments WHERE id = ANY(%s)", (row_ids,))
            rows = cursor.fetchall()
        return {int(row["id"]): row for row in rows}

    def close(self) -> None:
        self._conn.close()
