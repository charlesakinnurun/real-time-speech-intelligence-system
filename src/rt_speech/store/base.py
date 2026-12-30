"""Storage contract.

One interface, two backends (SQLite for the demo and single-box deployments, Postgres for
anything shared). The API layer only sees this protocol, which is what makes the swap a
config change rather than a rewrite — the claim in DESIGN.md §6 is only true if this file
stays honest.

Deliberate choices:

* **Synchronous.** ``sqlite3`` and ``psycopg`` are blocking; pretending otherwise would leak
  blocking calls into the event loop. The API wraps calls in ``asyncio.to_thread``.
* **Search lives here, not in a separate service.** BM25 and the vector index have to be
  queried together for fusion to be meaningful; splitting them across two objects invites a
  filter that applies to one list and not the other.
* **Hits are stable identifiers**, not row numbers, so a hit can be rendered, linked, and
  re-fetched after a restart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from rt_speech.types import TranscriptDocument


@dataclass(frozen=True, slots=True)
class SessionRecord:
    session_id: str
    title: str | None
    created_at: float
    duration_s: float
    status: str
    segment_count: int
    speakers: list[str] = field(default_factory=list)
    backend: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    session_id: str
    segment_id: str
    speaker: str | None
    start: float
    end: float
    text: str
    snippet: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None

    @property
    def key(self) -> str:
        return f"{self.session_id}:{self.segment_id}"


@dataclass(frozen=True, slots=True)
class SearchFilters:
    session_id: str | None = None
    speaker: str | None = None
    start: float | None = None
    end: float | None = None


@runtime_checkable
class TranscriptStore(Protocol):
    name: str

    # -- writes ------------------------------------------------------------------
    def save_document(
        self,
        document: TranscriptDocument,
        *,
        title: str | None = None,
        status: str = "complete",
    ) -> str: ...

    def delete_session(self, session_id: str) -> bool: ...

    # -- reads -------------------------------------------------------------------
    def get_document(self, session_id: str) -> TranscriptDocument | None: ...

    def get_session(self, session_id: str) -> SessionRecord | None: ...

    def list_sessions(self, *, limit: int = 50, offset: int = 0) -> list[SessionRecord]: ...

    # -- retrieval ---------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = 20,
    ) -> list[SearchHit]: ...

    def close(self) -> None: ...
