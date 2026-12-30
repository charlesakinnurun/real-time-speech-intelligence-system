"""HTTP request/response models.

Kept separate from ``rt_speech.types`` on purpose: the transcript document is a storage
contract shared with the offline pipeline, while these are the wire shapes of the HTTP API.
Changing a response field should not force a schema bump on stored transcripts, and vice
versa.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from rt_speech.store.base import SearchHit, SessionRecord
from rt_speech.types import TranscriptDocument


class SessionSummary(BaseModel):
    session_id: str
    title: str | None = None
    created_at: float
    duration_s: float
    status: str
    segment_count: int
    speakers: list[str] = Field(default_factory=list)
    backend: dict[str, str] = Field(default_factory=dict)
    error: str | None = None

    @classmethod
    def from_record(cls, record: SessionRecord) -> SessionSummary:
        return cls(
            session_id=record.session_id,
            title=record.title,
            created_at=record.created_at,
            duration_s=record.duration_s,
            status=record.status,
            segment_count=record.segment_count,
            speakers=record.speakers,
            backend=record.backend,
            error=record.error,
        )


class SessionList(BaseModel):
    sessions: list[SessionSummary]
    count: int


class TranscriptPayload(BaseModel):
    session: SessionSummary
    document: TranscriptDocument


class SearchHitPayload(BaseModel):
    session_id: str
    segment_id: str
    speaker: str | None = None
    start: float
    end: float
    text: str
    snippet: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None

    @classmethod
    def from_hit(cls, hit: SearchHit) -> SearchHitPayload:
        return cls(
            session_id=hit.session_id,
            segment_id=hit.segment_id,
            speaker=hit.speaker,
            start=hit.start,
            end=hit.end,
            text=hit.text,
            snippet=hit.snippet,
            score=hit.score,
            bm25_rank=hit.bm25_rank,
            dense_rank=hit.dense_rank,
        )


class SearchResponse(BaseModel):
    query: str
    count: int
    hits: list[SearchHitPayload]


class HealthResponse(BaseModel):
    status: str
    version: str
    asr: dict[str, str]
    vad: str
    store: str
    dense_enabled: bool
    auth_enabled: bool
