"""Server → client event schema (wire protocol v1, additive-only).

Kept as Pydantic models rather than dicts so the protocol is documented, validated, and
versioned in one place. ``seq`` is per-session and strictly increasing, which gives the
client a cheap way to detect gaps (and lets the demo UI assert on ordering).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from rt_speech.types import SCHEMA_VERSION, Segment


class _Base(BaseModel):
    session_id: str
    seq: int = Field(ge=0)


class ReadyEvent(_Base):
    type: Literal["ready"] = "ready"
    models: dict[str, str] = Field(default_factory=dict)
    vad_backend: str = "unknown"
    schema_version: str = SCHEMA_VERSION
    config: dict[str, object] = Field(default_factory=dict)


class PartialEvent(_Base):
    """Interim transcript. ``text`` includes a speculative tail; ``stable_prefix`` does not."""

    type: Literal["partial"] = "partial"
    segment_id: str
    text: str
    stable_prefix: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class FinalEvent(_Base):
    type: Literal["final"] = "final"
    segment: Segment


class WarningEvent(_Base):
    type: Literal["warning"] = "warning"
    code: str
    detail: str = ""
    degraded: bool = False


class ErrorEvent(_Base):
    """A recoverable or terminal pipeline error. The stream may continue after one."""

    type: Literal["error"] = "error"
    code: str
    message: str
    detail: str | None = None
    retryable: bool = False


class RemapEvent(_Base):
    """A reconciliation pass merged two live speaker ids. Apply to rendered text."""

    type: Literal["remap"] = "remap"
    old_speaker: str
    new_speaker: str
    reason: str = "reconciliation_merge"


class StoppedEvent(_Base):
    type: Literal["stopped"] = "stopped"
    reason: str = "client_stop"
    totals: dict[str, float] = Field(default_factory=dict)


ServerEvent = Annotated[
    ReadyEvent | PartialEvent | FinalEvent | RemapEvent | WarningEvent | ErrorEvent | StoppedEvent,
    Field(discriminator="type"),
]
