"""Versioned transcript schema — the contract between every stage of the pipeline.

Design rules:

* All times are **seconds**, absolute from session start, float. Never wall-clock.
* ``words`` always present on finalized segments; an empty list means the backend could
  not produce word timings (recorded in ``capabilities`` on the document, not hidden).
* Every field a client may render is here. Nothing downstream may invent fields ad hoc;
  new fields require a ``SCHEMA_VERSION`` bump.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"


class WordTiming(BaseModel):
    """A single word with absolute timings and model confidence."""

    model_config = ConfigDict(frozen=True)

    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    speaker: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> WordTiming:
        if self.end < self.start:
            raise ValueError(f"word end {self.end} precedes start {self.start}: {self.text!r}")
        return self


class SpeakerTurn(BaseModel):
    """A diarization turn. Phase 2 populates these; Phase 1 leaves them empty."""

    model_config = ConfigDict(frozen=True)

    speaker: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    overlap: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> SpeakerTurn:
        if self.end < self.start:
            raise ValueError("speaker turn end precedes start")
        return self


class Segment(BaseModel):
    """A finalized utterance: contiguous speech bounded by VAD endpoints."""

    segment_id: str
    session_id: str
    text: str
    words: list[WordTiming] = Field(default_factory=list)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    speaker: str | None = None
    speaker_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    overlaps: bool = False
    language: str | None = None
    language_probability: float | None = None
    complete: bool = True
    schema_version: str = SCHEMA_VERSION

    @model_validator(mode="after")
    def _ordered(self) -> Segment:
        if self.end < self.start:
            raise ValueError("segment end precedes start")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class TranscriptDocument(BaseModel):
    """A whole session, as stored and served."""

    session_id: str
    segments: list[Segment] = Field(default_factory=list)
    turns: list[SpeakerTurn] = Field(default_factory=list)
    speaker_ids: list[str] = Field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    backend: dict[str, str] = Field(default_factory=dict)
    capabilities: dict[str, bool] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(segment.text.strip() for segment in self.segments if segment.text.strip())

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0


DegradationReason = Literal[
    "queue_shed",
    "backend_fallback",
    "lm_unavailable",
    "truncated",
]
