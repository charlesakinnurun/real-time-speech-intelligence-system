"""WebSocket ingest endpoint (protocol v1).

Frame handling is intentionally synchronous per message: awaiting the final decode is the
backpressure mechanism. TCP backpressure is more honest than unbounded queuing, and it
means a slow GPU cannot silently accumulate minutes of unprocessed audio.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from rt_speech import __version__
from rt_speech.api.schemas import HealthResponse
from rt_speech.errors import ProtocolError, RTSPError
from rt_speech.pipeline.session import StreamingSession

router = APIRouter()
log = logging.getLogger(__name__)


class WebSocketSink:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket

    async def send(self, event: BaseModel) -> None:
        await self._websocket.send_text(event.model_dump_json())


@router.get("/healthz", response_model=HealthResponse, summary="Liveness and backend identity")
async def healthz(request: Request) -> HealthResponse:
    state = request.app.state
    return HealthResponse(
        status="ok",
        version=__version__,
        asr={
            "interim": f"{state.interim.name}:{state.interim.model}",
            "final": f"{state.final.name}:{state.final.model}",
        },
        vad=state.config.vad.backend,
        store=state.store.name,
        dense_enabled=state.config.search.dense_enabled,
        auth_enabled=bool(state.config.security.api_keys),
    )


@router.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    await websocket.accept()
    state = websocket.app.state
    config = state.config
    session_id = (websocket.query_params.get("session_id") or uuid.uuid4().hex[:12])[:64]
    sink = WebSocketSink(websocket)
    session = StreamingSession(
        session_id,
        config,
        sink,
        interim_backend=state.interim,
        final_backend=state.final,
    )
    reason = "client_stop"

    try:
        await session.start()
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                reason = "disconnect"
                break

            payload = message.get("bytes")
            if payload is not None:
                await session.push_bytes(payload)
                continue

            text = message.get("text")
            if not text:
                continue
            control = _parse_control(text)
            kind = control.get("type")

            if kind in {"stop", "close"}:
                reason = "client_stop"
                break
            if kind == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
                continue
            if kind == "start":
                # The session starts at connect. "start" is the documented handshake and is
                # accepted idempotently; v1 does not renegotiate config mid-connection.
                continue
            raise ProtocolError(f"unsupported control message: {kind!r}")

    except WebSocketDisconnect:
        reason = "disconnect"
    except RTSPError as exc:
        log.warning("stream protocol error", extra={"code": exc.code, "detail": exc.detail})
        with contextlib.suppress(RuntimeError):
            await websocket.send_text(json.dumps(exc.to_payload()))
        with contextlib.suppress(RuntimeError):
            await websocket.close(code=1008 if exc.code == "protocol_error" else 1011)
    except Exception:  # pragma: no cover - last-resort guard: never leak a stack to a client
        log.exception("unhandled stream failure", extra={"session_id": session_id})
        with contextlib.suppress(RuntimeError):
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "error",
                        "code": "internal_error",
                        "message": "internal error",
                        "retryable": False,
                    }
                )
            )
    finally:
        with contextlib.suppress(Exception):
            await session.close(reason)
        document = session.document()
        if document.segments:
            try:
                await asyncio.to_thread(websocket.app.state.store.save_document, document)
            except Exception:
                # Losing a live session's transcript is bad, but it must not swallow the
                # client-facing close handshake; the failure is logged for the canary.
                log.exception("failed to persist live session", extra={"session_id": session_id})
        with contextlib.suppress(RuntimeError):
            await websocket.close()


def _parse_control(text: str) -> dict[str, object]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError("control message must be valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ProtocolError("control message must be a JSON object")
    return parsed
