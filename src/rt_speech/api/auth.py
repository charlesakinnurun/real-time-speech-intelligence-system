"""API key authentication and per-key rate limiting.

Defaults matter: with no keys configured the API is **open** and logs a warning, because a
clone must run without ceremony. The moment a key exists, every ``/v1`` route requires it.
There is no "sometimes" state, which is the failure mode that leaks data in real deployments.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from fastapi import HTTPException, Request, status


@dataclass
class SlidingWindowLimiter:
    """Per-key request budget over a rolling window.

    In-process and therefore per-worker: with N uvicorn workers the effective limit is N x.
    That is documented rather than hidden; a shared limiter belongs in Redis (Phase 6).
    """

    limit: int
    window_s: float = 60.0
    _hits: dict[str, deque[float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


def _extract_key(request: Request) -> str:
    header = request.headers.get("x-api-key")
    if header:
        return header.strip()
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def require_api_key(request: Request) -> str:
    security = request.app.state.config.security
    configured: list[str] = list(security.api_keys)

    if not configured:
        return "anonymous"

    provided = _extract_key(request)
    if not provided or not any(
        secrets.compare_digest(provided, candidate) for candidate in configured
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    limiter: SlidingWindowLimiter = request.app.state.limiter
    if not limiter.allow(provided):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"rate limit exceeded ({security.rate_limit_per_minute}/min)",
            headers={"Retry-After": "60"},
        )
    return provided
