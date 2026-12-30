"""Typed error hierarchy.

Every error carries a stable machine-readable ``code`` and a ``retryable`` flag so the
WebSocket layer can map it to a client action without string matching.
"""

from __future__ import annotations


class RTSPError(Exception):
    """Base class for all project errors."""

    code: str = "internal_error"
    retryable: bool = False

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def to_payload(self) -> dict[str, object]:
        return {
            "type": "error",
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
            "retryable": self.retryable,
        }


class ConfigError(RTSPError):
    code = "config_error"


class ProtocolError(RTSPError):
    """Malformed client frame or control message."""

    code = "protocol_error"


class AudioOutOfRangeError(RTSPError):
    """Requested audio has already been evicted from the ring buffer."""

    code = "audio_out_of_range"
    retryable = True


class AudioQualityError(RTSPError):
    code = "audio_quality"


class BackendUnavailableError(RTSPError):
    code = "backend_unavailable"
    retryable = True


class ModelLoadError(RTSPError):
    code = "model_load_failed"


class DecodeTimeoutError(RTSPError):
    code = "decode_timeout"
    retryable = True


class SessionClosedError(RTSPError):
    code = "session_closed"
