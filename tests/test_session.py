from __future__ import annotations

import asyncio

import numpy as np
import pytest

from rt_speech.asr.fake import FakeASR
from rt_speech.asr.streaming import AgreementState
from rt_speech.errors import ProtocolError
from rt_speech.pipeline.events import FinalEvent, PartialEvent, ReadyEvent, StoppedEvent
from rt_speech.pipeline.session import StreamingSession
from tests.conftest import pcm_bytes, silence, tone

FRAME_BYTES = 640


async def feed(session: StreamingSession, samples: np.ndarray, *, pause_s: float = 0.002) -> None:
    payload = pcm_bytes(samples)
    for offset in range(0, len(payload), FRAME_BYTES):
        await session.push_bytes(payload[offset : offset + FRAME_BYTES])
        await asyncio.sleep(pause_s)


def conversation() -> np.ndarray:
    return np.concatenate([silence(0.6), tone(2.0), silence(1.0)])


def run_session(session: StreamingSession, samples: np.ndarray) -> list:
    async def _run() -> list:
        await session.start()
        await feed(session, samples)
        await session.close()
        return session._sink.events  # type: ignore[attr-defined]

    return asyncio.run(_run())


def test_session_emits_partials_then_one_final(session_factory) -> None:
    session, _ = session_factory()
    events = run_session(session, conversation())

    assert isinstance(events[0], ReadyEvent)
    assert isinstance(events[-1], StoppedEvent)
    seqs = [event.seq for event in events]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))

    partials = [event for event in events if isinstance(event, PartialEvent)]
    finals = [event for event in events if isinstance(event, FinalEvent)]
    assert partials, "expected at least one partial during 2 s of speech"
    assert len(finals) == 1

    segment = finals[0].segment
    assert segment.text.strip()
    assert segment.words, "word timings are mandatory"
    assert 0.30 <= segment.start <= 0.70  # VAD pre-roll + final-decode pad
    assert 2.50 <= segment.end <= 2.95
    assert segment.words[0].start >= segment.start
    assert segment.words[-1].end <= segment.end + 1e-6
    assert segment.language == "en"


def test_partial_is_prefix_monotonic(session_factory) -> None:
    session, _ = session_factory()
    events = run_session(session, conversation())
    partials = [event for event in events if isinstance(event, PartialEvent)]
    assert partials
    stable_lengths = [len(part.stable_prefix.split()) for part in partials]
    assert stable_lengths == sorted(stable_lengths)


def test_final_text_is_independent_of_interim_backend(session_factory) -> None:
    """ADR-0003 safety property: a worse interim model must not change the final text."""

    baseline_session, _ = session_factory()
    baseline_events = run_session(baseline_session, conversation())
    baseline_text = next(
        event.segment.text for event in baseline_events if isinstance(event, FinalEvent)
    )

    noisy_session, _ = session_factory(interim=FakeASR("fake-garbage", word_every_s=0.93))
    noisy_events = run_session(noisy_session, conversation())
    noisy_text = next(event.segment.text for event in noisy_events if isinstance(event, FinalEvent))

    assert noisy_text == baseline_text


def test_close_is_idempotent_and_flushes_open_segment(session_factory) -> None:
    session, _ = session_factory()

    async def _run() -> list:
        await session.start()
        await feed(session, np.concatenate([silence(0.6), tone(1.5)]))  # no trailing silence
        await session.close()
        await session.close()
        return session._sink.events  # type: ignore[attr-defined]

    events = asyncio.run(_run())
    finals = [event for event in events if isinstance(event, FinalEvent)]
    assert len(finals) == 1
    assert finals[0].segment.complete


def test_frame_size_limit_is_enforced(session_factory) -> None:
    session, _ = session_factory()

    async def _run() -> None:
        await session.start()
        await session.push_bytes(b"\x00" * 10_000)

    with pytest.raises(ProtocolError):
        asyncio.run(_run())


def test_audio_after_close_is_rejected(session_factory) -> None:
    from rt_speech.errors import SessionClosedError

    session, _ = session_factory()

    async def _run() -> None:
        await session.start()
        await session.close()
        await session.push_bytes(b"\x00" * 640)

    with pytest.raises(SessionClosedError):
        asyncio.run(_run())


def test_agreement_state_is_not_shared_between_segments() -> None:
    first = AgreementState()
    second = AgreementState()
    first.observe(["alpha", "beta"])
    first.observe(["alpha", "beta", "gamma"])
    assert second.committed == ()
