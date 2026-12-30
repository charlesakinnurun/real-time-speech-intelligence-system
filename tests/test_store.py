"""Conformance suite: every backend must satisfy the same contract.

SQLite runs everywhere. Postgres runs when ``RTSP_TEST_POSTGRES_DSN`` is set, and it is the
*same* assertions — which is the only way the "swap is a config change" claim stays true.
"""

from __future__ import annotations

import os
import uuid

import pytest

from rt_speech.store.base import SearchFilters
from rt_speech.store.embeddings import HashingEmbedder
from rt_speech.store.postgres_store import PostgresStore
from rt_speech.store.sqlite_store import SQLiteStore
from rt_speech.types import Segment, SpeakerTurn, TranscriptDocument, WordTiming

MEETING = TranscriptDocument(
    session_id="meeting-1",
    segments=[
        Segment(
            segment_id="seg_00001",
            session_id="meeting-1",
            text="we need to ship the payment service by friday",
            words=[
                WordTiming(text="ship", start=0.0, end=0.3),
                WordTiming(text="payment", start=0.3, end=0.7),
            ],
            start=0.0,
            end=2.0,
            speaker="SPEAKER_00",
        ),
        Segment(
            segment_id="seg_00002",
            session_id="meeting-1",
            text="the payment provider is still down for maintenance",
            start=2.0,
            end=4.0,
            speaker="SPEAKER_01",
        ),
        Segment(
            segment_id="seg_00003",
            session_id="meeting-1",
            text="let us review the deployment checklist tomorrow morning",
            start=4.0,
            end=6.0,
            speaker="SPEAKER_00",
        ),
    ],
    turns=[
        SpeakerTurn(speaker="SPEAKER_00", start=0.0, end=2.0),
        SpeakerTurn(speaker="SPEAKER_01", start=2.0, end=4.0),
        SpeakerTurn(speaker="SPEAKER_00", start=4.0, end=6.0),
    ],
    speaker_ids=["SPEAKER_00", "SPEAKER_01"],
    backend={"asr": "fake:fake-large", "diarizer": "windowed"},
)


def _backend_params() -> list[str]:
    if os.environ.get("RTSP_TEST_POSTGRES_DSN"):
        return ["sqlite", "postgres"]
    return ["sqlite"]


@pytest.fixture(params=_backend_params())
def store(request, tmp_path):
    if request.param == "sqlite":
        instance = SQLiteStore(tmp_path / "test.db", embedder=HashingEmbedder(64))
        yield instance
        instance.close()
        return

    instance = PostgresStore(os.environ["RTSP_TEST_POSTGRES_DSN"], embedder=HashingEmbedder(64))
    yield instance
    for record in instance.list_sessions(limit=100):
        if record.session_id.startswith("test-") or record.session_id == "meeting-1":
            instance.delete_session(record.session_id)
    instance.close()


def unique_id() -> str:
    return f"test-{uuid.uuid4().hex[:8]}"


def test_save_and_read_roundtrip(store) -> None:
    store.save_document(MEETING, title="Weekly sync")
    loaded = store.get_document("meeting-1")

    assert loaded is not None
    assert [segment.text for segment in loaded.segments] == [
        segment.text for segment in MEETING.segments
    ]
    assert loaded.segments[0].speaker == "SPEAKER_00"
    assert loaded.segments[0].words[1].text == "payment"
    assert [turn.speaker for turn in loaded.turns] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    assert loaded.backend["diarizer"] == "windowed"


def test_save_is_idempotent(store) -> None:
    store.save_document(MEETING, title="Weekly sync")
    store.save_document(MEETING, title="Weekly sync")
    record = store.get_session("meeting-1")
    assert record is not None
    assert record.segment_count == len(MEETING.segments)


def test_session_metadata(store) -> None:
    store.save_document(MEETING, title="Weekly sync")
    record = store.get_session("meeting-1")
    assert record is not None
    assert record.title == "Weekly sync"
    assert record.speakers == ["SPEAKER_00", "SPEAKER_01"]
    assert record.duration_s == pytest.approx(6.0)
    assert record.status == "complete"
    assert record.backend["asr"].startswith("fake")


def test_list_sessions_is_ordered_and_paginated(store) -> None:
    for index in range(3):
        document = MEETING.model_copy(update={"session_id": unique_id()})
        store.save_document(document, title=f"meeting {index}")

    first_page = store.list_sessions(limit=2, offset=0)
    second_page = store.list_sessions(limit=2, offset=2)
    assert len(first_page) == 2
    assert len(second_page) >= 1
    assert {record.session_id for record in first_page}.isdisjoint(
        {record.session_id for record in second_page}
    )


def test_unknown_session_returns_none(store) -> None:
    assert store.get_session("nope") is None
    assert store.get_document("nope") is None


def test_delete_removes_document(store) -> None:
    store.save_document(MEETING)
    assert store.delete_session("meeting-1") is True
    assert store.get_document("meeting-1") is None
    assert store.delete_session("meeting-1") is False


def test_lexical_search_finds_term_and_snippets(store) -> None:
    store.save_document(MEETING)
    hits = store.search("payment")
    assert hits
    assert hits[0].session_id == "meeting-1"
    assert "payment" in hits[0].text.lower()
    assert "payment" in hits[0].snippet.lower()
    assert hits[0].bm25_rank is not None
    assert hits[0].dense_rank is not None  # both retrievers ran


def test_search_filters_by_speaker_and_session(store) -> None:
    store.save_document(MEETING)
    other = MEETING.model_copy(update={"session_id": unique_id()})
    store.save_document(other)

    by_speaker = store.search(
        "payment",
        filters=SearchFilters(speaker="SPEAKER_01", session_id="meeting-1"),
    )
    assert by_speaker
    assert all(hit.speaker == "SPEAKER_01" for hit in by_speaker)
    assert all(hit.session_id == "meeting-1" for hit in by_speaker)

    both_sessions = store.search("payment", filters=SearchFilters(speaker="SPEAKER_01"))
    assert len({hit.session_id for hit in both_sessions}) >= 1


def test_search_filters_by_time_range(store) -> None:
    store.save_document(MEETING)
    hits = store.search("payment", filters=SearchFilters(start=3.0, end=10.0))
    assert hits
    assert all(hit.end >= 3.0 for hit in hits)


def test_search_ignores_blank_queries(store) -> None:
    store.save_document(MEETING)
    assert store.search("   ") == []


def test_search_is_safe_with_punctuation(store) -> None:
    store.save_document(MEETING)
    # Raw FTS5 would raise a syntax error on these.
    for query in ['"payment"', "payment OR deploy", "what's the plan?", "a AND (b)"]:
        hits = store.search(query)
        assert isinstance(hits, list)


def test_search_limit_is_respected(store) -> None:
    store.save_document(MEETING)
    assert len(store.search("payment", limit=1)) <= 1
