"""REST surface: ingest, list, read, search, delete.

All blocking work (decode, ASR, diarization, SQL) runs in a worker thread. The handlers stay
thin on purpose: any logic here would be logic the WebSocket path cannot reuse.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import PlainTextResponse

from rt_speech.api.auth import require_api_key
from rt_speech.api.schemas import (
    SearchHitPayload,
    SearchResponse,
    SessionList,
    SessionSummary,
    TranscriptPayload,
)
from rt_speech.errors import RTSPError
from rt_speech.pipeline.file_ingest import ingest_bytes
from rt_speech.store.base import SearchFilters, TranscriptStore

router = APIRouter(prefix="/v1", tags=["speech"])
log = logging.getLogger(__name__)

MAX_ID_LENGTH = 64


def _store(request: Request) -> TranscriptStore:
    return request.app.state.store  # type: ignore[no-any-return]


def _record_or_404(store: TranscriptStore, session_id: str) -> SessionSummary:
    record = store.get_session(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    return SessionSummary.from_record(record)


@router.post(
    "/sessions",
    response_model=SessionSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest an audio file (raw body) and return the stored session",
)
async def create_session(
    request: Request,
    title: Annotated[str | None, Query(max_length=200)] = None,
    session_id: Annotated[str | None, Query(max_length=MAX_ID_LENGTH)] = None,
    _: str = Depends(require_api_key),
) -> SessionSummary:
    config = request.app.state.config
    store = _store(request)

    payload = await request.body()
    if not payload:
        raise HTTPException(status_code=400, detail="empty request body: send an audio file")

    limit = config.security.max_upload_mb * 1024 * 1024
    if len(payload) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"upload exceeds {config.security.max_upload_mb} MB",
        )

    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if content_type and not (
        content_type.startswith("audio/")
        or content_type in {"application/octet-stream", "video/webm", "video/ogg"}
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"unsupported content-type: {content_type}",
        )

    sid = (session_id or uuid.uuid4().hex[:12])[:MAX_ID_LENGTH]
    if await asyncio.to_thread(store.get_session, sid) is not None:
        raise HTTPException(status_code=409, detail=f"session already exists: {sid}")

    try:
        document = await asyncio.to_thread(ingest_bytes, payload, session_id=sid, config=config)
    except RTSPError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    except Exception as exc:  # pragma: no cover - defensive: never leak internals
        log.exception("ingestion failed", extra={"session_id": sid})
        raise HTTPException(status_code=500, detail="ingestion failed") from exc

    await asyncio.to_thread(store.save_document, document, title=title)
    record = await asyncio.to_thread(store.get_session, sid)
    if record is None:  # pragma: no cover - storage invariant
        raise HTTPException(status_code=500, detail="session was not persisted")
    return SessionSummary.from_record(record)


@router.get("/sessions", response_model=SessionList, summary="List recent sessions")
async def list_sessions(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    _: str = Depends(require_api_key),
) -> SessionList:
    records = await asyncio.to_thread(_store(request).list_sessions, limit=limit, offset=offset)
    sessions = [SessionSummary.from_record(record) for record in records]
    return SessionList(sessions=sessions, count=len(sessions))


@router.get("/sessions/{session_id}", response_model=SessionSummary)
async def get_session(
    request: Request, session_id: str, _: str = Depends(require_api_key)
) -> SessionSummary:
    return await asyncio.to_thread(_record_or_404, _store(request), session_id)


@router.get("/sessions/{session_id}/transcript", response_model=TranscriptPayload)
async def get_transcript(
    request: Request, session_id: str, _: str = Depends(require_api_key)
) -> TranscriptPayload:
    store = _store(request)

    def _load() -> TranscriptPayload:
        record = store.get_session(session_id)
        document = store.get_document(session_id)
        if record is None or document is None:
            raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
        return TranscriptPayload(session=SessionSummary.from_record(record), document=document)

    return await asyncio.to_thread(_load)


@router.get(
    "/sessions/{session_id}/transcript.txt",
    response_class=PlainTextResponse,
    summary="Plain-text transcript with speaker labels",
)
async def get_transcript_text(
    request: Request, session_id: str, _: str = Depends(require_api_key)
) -> PlainTextResponse:
    document = await asyncio.to_thread(_store(request).get_document, session_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")

    lines = [
        f"[{_ts(segment.start)} - {_ts(segment.end)}] "
        f"{segment.speaker or 'SPEAKER_?'}: {segment.text}"
        for segment in document.segments
    ]
    return PlainTextResponse("\n".join(lines) + ("\n" if lines else ""))


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session and all of its segments",
)
async def delete_session(
    request: Request, session_id: str, _: str = Depends(require_api_key)
) -> Response:
    deleted = await asyncio.to_thread(_store(request).delete_session, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/search", response_model=SearchResponse, summary="Hybrid search across transcripts")
async def search(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=512)],
    session_id: Annotated[str | None, Query(max_length=MAX_ID_LENGTH)] = None,
    speaker: Annotated[str | None, Query(max_length=64)] = None,
    start: Annotated[float | None, Query(ge=0.0)] = None,
    end: Annotated[float | None, Query(ge=0.0)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    _: str = Depends(require_api_key),
) -> SearchResponse:
    if start is not None and end is not None and end < start:
        raise HTTPException(status_code=400, detail="end must be >= start")

    filters = SearchFilters(session_id=session_id, speaker=speaker, start=start, end=end)
    hits = await asyncio.to_thread(_store(request).search, q, filters=filters, limit=limit)
    return SearchResponse(
        query=q,
        count=len(hits),
        hits=[SearchHitPayload.from_hit(hit) for hit in hits],
    )


def _ts(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes):02d}:{rest:05.2f}"
