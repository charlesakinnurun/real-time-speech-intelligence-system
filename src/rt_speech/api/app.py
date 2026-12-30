"""FastAPI application factory.

Wiring only: config → backends → store → routers. Anything that looks like business logic
here is a bug — it would be logic the CLI cannot reuse.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rt_speech.api.auth import SlidingWindowLimiter
from rt_speech.asr.base import ASRBackend
from rt_speech.asr.factory import build_backends
from rt_speech.config import AppConfig, config_from_env, load_config
from rt_speech.logging import configure_logging
from rt_speech.store.base import TranscriptStore
from rt_speech.store.factory import build_store

log = logging.getLogger(__name__)


def create_app(
    config: AppConfig | None = None,
    *,
    backends: tuple[ASRBackend, ASRBackend] | None = None,
    store: TranscriptStore | None = None,
    warmup: bool = True,
) -> FastAPI:
    from rt_speech.api.rest import router as rest_router
    from rt_speech.api.ws import router as ws_router

    cfg = config or config_from_env()
    interim, final = backends or build_backends(cfg)
    transcript_store = store or build_store(cfg)
    unique_backends: list[ASRBackend] = [interim] if final is interim else [interim, final]

    if not cfg.security.api_keys:
        log.warning(
            "API authentication is disabled (security.api_keys is empty); "
            "set RTSP_SECURITY__API_KEYS before exposing this service"
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if warmup:
            for backend in unique_backends:
                try:
                    await asyncio.to_thread(backend.warmup)
                except Exception:
                    log.exception("backend warmup failed", extra={"model": backend.model})
        try:
            yield
        finally:
            await asyncio.to_thread(transcript_store.close)

    app = FastAPI(
        title="Real-Time Speech Intelligence",
        version="0.3.0",
        description=(
            "Streaming ASR with VAD endpointing and speaker labels, plus file ingestion, "
            "hybrid transcript search, and a versioned transcript schema."
        ),
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.interim = interim
    app.state.final = final
    app.state.store = transcript_store
    app.state.limiter = SlidingWindowLimiter(cfg.security.rate_limit_per_minute)
    app.include_router(rest_router)
    app.include_router(ws_router)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the real-time speech API")
    parser.add_argument("--profile", default=None, help="config profile name (dev/cpu/gpu/test)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-warmup", action="store_true", help="skip model warmup (tests)")
    args = parser.parse_args(argv)

    configure_logging()
    config = load_config(args.profile) if args.profile else config_from_env()
    application = create_app(config, warmup=not args.no_warmup)

    import uvicorn

    uvicorn.run(application, host=args.host, port=args.port, log_config=None)


if __name__ == "__main__":
    main()
