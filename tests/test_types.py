from __future__ import annotations

import pytest
from pydantic import ValidationError

from rt_speech.types import SCHEMA_VERSION, Segment, SpeakerTurn, TranscriptDocument, WordTiming


def test_word_timing_rejects_inverted_span() -> None:
    with pytest.raises(ValidationError):
        WordTiming(text="bad", start=1.0, end=0.5)


def test_segment_rejects_inverted_span() -> None:
    with pytest.raises(ValidationError):
        Segment(segment_id="s", session_id="x", text="", start=2.0, end=1.0)


def test_segment_carries_schema_version_and_duration() -> None:
    segment = Segment(
        segment_id="seg_00001",
        session_id="s",
        text="hello there",
        start=1.0,
        end=2.5,
        words=[WordTiming(text="hello", start=1.0, end=1.4)],
    )
    assert segment.schema_version == SCHEMA_VERSION
    assert segment.duration == 1.5
    assert segment.words[0].speaker is None


def test_document_text_and_duration_join_segments() -> None:
    document = TranscriptDocument(
        session_id="s",
        segments=[
            Segment(segment_id="a", session_id="s", text=" first ", start=0.0, end=1.0),
            Segment(segment_id="b", session_id="s", text="second", start=1.5, end=3.0),
        ],
    )
    assert document.text == "first second"
    assert document.duration == 3.0


def test_empty_document_is_well_formed() -> None:
    document = TranscriptDocument(session_id="s")
    assert document.text == ""
    assert document.duration == 0.0


def test_speaker_turn_rejects_inverted_span() -> None:
    with pytest.raises(ValidationError):
        SpeakerTurn(speaker="SPEAKER_00", start=3.0, end=2.0)
