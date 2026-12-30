from __future__ import annotations

import asyncio

import numpy as np

from rt_speech.pipeline.events import FinalEvent, ReadyEvent, StoppedEvent
from rt_speech.pipeline.session import StreamingSession
from tests.conftest import pcm_bytes, silence, tone

FRAME_BYTES = 640


async def feed(session: StreamingSession, samples: np.ndarray, *, pause_s: float = 0.002) -> None:
    payload = pcm_bytes(samples)
    for offset in range(0, len(payload), FRAME_BYTES):
        await session.push_bytes(payload[offset : offset + FRAME_BYTES])
        await asyncio.sleep(pause_s)


def two_speaker_audio() -> np.ndarray:
    return np.concatenate(
        [
            silence(0.6),
            tone(1.8, 180.0),
            silence(0.8),
            tone(1.5, 240.0),
            silence(0.9),
        ]
    )


def run(session: StreamingSession, samples: np.ndarray) -> list:
    async def _run() -> list:
        await session.start()
        await feed(session, samples)
        await session.close()
        return session._sink.events  # type: ignore[attr-defined]

    return asyncio.run(_run())


def test_ready_event_reports_the_diarization_backend(session_factory) -> None:
    session, _ = session_factory()
    events = run(session, two_speaker_audio())
    ready = events[0]
    assert isinstance(ready, ReadyEvent)
    assert ready.models["diarization"] == "spectral"


def test_final_segments_are_labelled_with_distinct_speakers(session_factory) -> None:
    session, _ = session_factory()
    events = run(session, two_speaker_audio())

    finals = [event for event in events if isinstance(event, FinalEvent)]
    assert len(finals) == 2
    speakers = [event.segment.speaker for event in finals]
    assert all(speaker is not None for speaker in speakers)
    assert len(set(speakers)) == 2

    for final in finals:
        assert final.segment.speaker_confidence is not None
        assert final.segment.words
        assert all(word.speaker == final.segment.speaker for word in final.segment.words)


def test_stopped_totals_include_speaker_count(session_factory) -> None:
    session, _ = session_factory()
    events = run(session, two_speaker_audio())
    stopped = events[-1]
    assert isinstance(stopped, StoppedEvent)
    assert stopped.totals["speakers"] == 2.0


def test_short_segments_are_left_unlabelled_rather_than_guessed(test_config) -> None:
    """Below min_segment_ms an embedding is not trustworthy, so we emit no label."""

    from rt_speech.asr.fake import FakeASR
    from rt_speech.pipeline.session import NullSink

    config = test_config.model_copy(deep=True)
    config.diarization.min_segment_ms = 5_000  # nothing in this clip qualifies
    sink = NullSink()
    session = StreamingSession(
        "short",
        config,
        sink,
        interim_backend=FakeASR("small"),
        final_backend=FakeASR("large"),
    )
    events = run(session, np.concatenate([silence(0.3), tone(0.6, 180.0), silence(0.8)]))

    finals = [event for event in events if isinstance(event, FinalEvent)]
    assert finals
    assert finals[0].segment.speaker is None
    assert all(word.speaker is None for word in finals[0].segment.words)
