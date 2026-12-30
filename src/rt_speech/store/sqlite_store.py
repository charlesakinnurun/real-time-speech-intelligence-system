"""SQLite backend: FTS5 for lexical, brute-force cosine for dense, RRF for fusion.

Chosen for the demo and single-box deployments because it needs no server. The dense path
scans candidate rows in numpy: correct, fast enough to a few tens of thousands of segments,
and O(corpus) in a way that is stated in the README rather than discovered in production.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from rt_speech.store.base import SearchFilters, SearchHit, SessionRecord
from rt_speech.store.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from rt_speech.store.search import make_snippet, rrf_fuse, to_fts_query
from rt_speech.types import Segment, SpeakerTurn, TranscriptDocument, WordTiming

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT,
    created_at  REAL NOT NULL,
    duration_s  REAL NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'complete',
    backend     TEXT NOT NULL DEFAULT '{}',
    error       TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    segment_id    TEXT NOT NULL,
    speaker       TEXT,
    start_s       REAL NOT NULL,
    end_s         REAL NOT NULL,
    text          TEXT NOT NULL,
    words         TEXT NOT NULL DEFAULT '[]',
    confidence    REAL,
    embedding     BLOB,
    embedding_dim INTEGER,
    UNIQUE (session_id, segment_id)
);

CREATE INDEX IF NOT EXISTS segments_session_idx ON segments (session_id);
CREATE INDEX IF NOT EXISTS segments_speaker_idx ON segments (speaker);
CREATE INDEX IF NOT EXISTS segments_time_idx ON segments (start_s, end_s);

CREATE TABLE IF NOT EXISTS turns (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    speaker    TEXT NOT NULL,
    start_s    REAL NOT NULL,
    end_s      REAL NOT NULL,
    overlap    INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS turns_session_idx ON turns (session_id);

-- External-content FTS keeps one copy of the text; triggers keep it in sync.
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text,
    speaker,
    content='segments',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts (rowid, text, speaker) VALUES (new.id, new.text, new.speaker);
END;

CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts (segments_fts, rowid, text, speaker)
    VALUES ('delete', old.id, old.text, old.speaker);
END;

CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE ON segments BEGIN
    INSERT INTO segments_fts (segments_fts, rowid, text, speaker)
    VALUES ('delete', old.id, old.text, old.speaker);
    INSERT INTO segments_fts (rowid, text, speaker) VALUES (new.id, new.text, new.speaker);
END;
"""


class SQLiteStore:
    name = "sqlite"

    def __init__(
        self,
        path: str | Path,
        *,
        embedder: HashingEmbedder | SentenceTransformerEmbedder,
        rrf_k: int = 60,
        candidates: int = 50,
        dense_enabled: bool = True,
    ) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._lock = threading.RLock()
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._candidates = candidates
        self._dense_enabled = dense_enabled
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # -- writes ------------------------------------------------------------------
    def save_document(
        self,
        document: TranscriptDocument,
        *,
        title: str | None = None,
        status: str = "complete",
    ) -> str:
        created = time.time()
        with self._lock, self._conn:
            # Idempotent replace: a re-ingested session must not duplicate segments.
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (document.session_id,))
            self._conn.execute(
                "INSERT INTO sessions (id, title, created_at, duration_s, status, backend)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document.session_id,
                    title,
                    created,
                    document.duration,
                    status,
                    json.dumps(document.backend, sort_keys=True),
                ),
            )
            for segment in document.segments:
                embedding, dimension = self._embed(segment.text)
                self._conn.execute(
                    "INSERT INTO segments (session_id, segment_id, speaker, start_s, end_s,"
                    " text, words, confidence, embedding, embedding_dim)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        dimension,
                    ),
                )
            for turn in document.turns:
                self._conn.execute(
                    "INSERT INTO turns (session_id, speaker, start_s, end_s, overlap)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (
                        document.session_id,
                        turn.speaker,
                        turn.start,
                        turn.end,
                        int(turn.overlap),
                    ),
                )
        return document.session_id

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0

    # -- reads -------------------------------------------------------------------
    def get_document(self, session_id: str) -> TranscriptDocument | None:
        with self._lock:
            session = self._conn.execute(
                "SELECT id, backend FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if session is None:
                return None
            rows = self._conn.execute(
                "SELECT * FROM segments WHERE session_id = ? ORDER BY start_s", (session_id,)
            ).fetchall()
            turns = self._conn.execute(
                "SELECT speaker, start_s, end_s, overlap FROM turns WHERE session_id = ?"
                " ORDER BY start_s",
                (session_id,),
            ).fetchall()

        segments = [
            Segment(
                segment_id=row["segment_id"],
                session_id=session_id,
                text=row["text"],
                words=[WordTiming(**word) for word in json.loads(row["words"])],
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
                    overlap=bool(turn["overlap"]),
                )
                for turn in turns
            ],
            speaker_ids=sorted({segment.speaker for segment in segments if segment.speaker}),
            backend=json.loads(session["backend"] or "{}"),
        )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM segments WHERE session_id = s.id) AS n,"
                " (SELECT GROUP_CONCAT(DISTINCT speaker) FROM segments"
                "  WHERE session_id = s.id AND speaker IS NOT NULL) AS spk"
                " FROM sessions s WHERE s.id = ?",
                (session_id,),
            ).fetchone()
        return self._record(row) if row is not None else None

    def list_sessions(self, *, limit: int = 50, offset: int = 0) -> list[SessionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM segments WHERE session_id = s.id) AS n,"
                " (SELECT GROUP_CONCAT(DISTINCT speaker) FROM segments"
                "  WHERE session_id = s.id AND speaker IS NOT NULL) AS spk"
                " FROM sessions s ORDER BY s.created_at DESC LIMIT ? OFFSET ?",
                (max(1, limit), max(0, offset)),
            ).fetchall()
        return [self._record(row) for row in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> SessionRecord:
        speakers = [value for value in (row["spk"] or "").split(",") if value]
        return SessionRecord(
            session_id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            duration_s=row["duration_s"],
            status=row["status"],
            segment_count=int(row["n"]),
            speakers=sorted(speakers),
            backend=json.loads(row["backend"] or "{}"),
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

        bm25_ids = self._bm25_candidates(query, filters)
        dense_ids = self._dense_candidates(query, filters) if self._dense_enabled else []
        if not bm25_ids and not dense_ids:
            return []

        fused = rrf_fuse([bm25_ids, dense_ids], k=self._rrf_k)[:limit]
        bm25_rank = {row_id: rank for rank, row_id in enumerate(bm25_ids, start=1)}
        dense_rank = {row_id: rank for rank, row_id in enumerate(dense_ids, start=1)}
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
                    bm25_rank=bm25_rank.get(row_id),
                    dense_rank=dense_rank.get(row_id),
                )
            )
        return hits

    def _bm25_candidates(self, query: str, filters: SearchFilters) -> list[int]:
        expression = to_fts_query(query)
        if not expression:
            return []
        where, params = self._filter_clause(filters, prefix="s.")
        sql = (
            "SELECT s.id AS id FROM segments_fts"  # noqa: S608 - fixed clauses, bound values
            " JOIN segments s ON s.id = segments_fts.rowid"
            f" WHERE segments_fts MATCH ?{where}"
            " ORDER BY bm25(segments_fts) ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, [expression, *params, self._candidates]).fetchall()
        return [int(row["id"]) for row in rows]

    def _dense_candidates(self, query: str, filters: SearchFilters) -> list[int]:
        where, params = self._filter_clause(filters)
        sql = f"SELECT id, embedding FROM segments WHERE embedding IS NOT NULL{where}"  # noqa: S608
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        query_vector = self._embedder.embed(query)
        scored: list[tuple[int, float]] = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            if vector.size != query_vector.size:
                continue  # dimension change without reindex: skip rather than mislead
            scored.append((int(row["id"]), float(np.dot(query_vector, vector))))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [row_id for row_id, _ in scored[: self._candidates]]

    @staticmethod
    def _filter_clause(filters: SearchFilters, *, prefix: str = "") -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        column = f"{prefix}session_id"
        speaker = f"{prefix}speaker"
        if filters.session_id:
            clauses.append(f"{column} = ?")
            params.append(filters.session_id)
        if filters.speaker:
            clauses.append(f"{speaker} = ?")
            params.append(filters.speaker)
        if filters.start is not None:
            clauses.append(f"{prefix}end_s >= ?")
            params.append(filters.start)
        if filters.end is not None:
            clauses.append(f"{prefix}start_s <= ?")
            params.append(filters.end)
        where = f" AND {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _fetch_rows(self, row_ids: list[int]) -> dict[int, sqlite3.Row]:
        if not row_ids:
            return {}
        placeholders = ",".join("?" * len(row_ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM segments WHERE id IN ({placeholders})",  # noqa: S608 - generated placeholders
                row_ids,
            ).fetchall()
        return {int(row["id"]): row for row in rows}

    def _embed(self, text: str) -> tuple[bytes | None, int | None]:
        if not text.strip():
            return None, None
        vector = self._embedder.embed(text)
        return vector.tobytes(), int(vector.size)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
