from __future__ import annotations

import itertools
import random

from rt_speech.audio.chunker import Chunker
from rt_speech.audio.vad import VADEvent

SR = 16_000


def make_chunker(*, max_segment_ms: int = 12_000) -> Chunker:
    return Chunker(
        sample_rate=SR,
        hop_ms=500,
        interim_window_ms=1_000,
        max_segment_ms=max_segment_ms,
        final_pad_ms=100,
    )


def test_no_requests_without_speech() -> None:
    chunker = make_chunker()
    assert chunker.observe([], 10 * SR) == []


def test_first_interim_waits_one_hop() -> None:
    chunker = make_chunker()
    start = SR  # 1.0 s
    assert chunker.observe([VADEvent("start", start, 0)], start) == []
    requests = chunker.observe([], start + SR // 2)
    assert len(requests) == 1
    assert requests[0].kind == "interim"
    assert requests[0].start_sample == start
    assert requests[0].end_sample == start + SR // 2


def test_final_window_is_padded_and_clipped() -> None:
    chunker = make_chunker()
    start = SR
    chunker.observe([VADEvent("start", start, 0)], start)
    requests = chunker.observe([VADEvent("end", 3 * SR, 0)], 3 * SR)
    assert len(requests) == 1
    request = requests[0]
    assert request.kind == "final"
    assert request.start_sample == start - int(0.1 * SR)  # pad
    assert request.end_sample == 3 * SR
    assert not request.forced_split


def test_interim_window_is_bounded() -> None:
    chunker = make_chunker()
    start = 0
    chunker.observe([VADEvent("start", start, 0)], start)
    requests = chunker.observe([], 5 * SR)
    interims = [request for request in requests if request.kind == "interim"]
    assert interims
    for request in interims:
        assert request.end_sample - request.start_sample <= SR  # 1000 ms window
        assert request.start_sample >= start


def test_interims_are_monotonic_and_unique() -> None:
    chunker = make_chunker()
    chunker.observe([VADEvent("start", 0, 0)], 0)
    ends = [request.end_sample for request in chunker.observe([], 6 * SR)]
    assert ends == sorted(ends)
    assert len(ends) == len(set(ends))


def test_monologue_is_split_not_truncated() -> None:
    chunker = make_chunker(max_segment_ms=2_000)
    chunker.observe([VADEvent("start", 0, 0)], 0)
    requests = chunker.observe([], 5 * SR)
    finals = [request for request in requests if request.kind == "final"]
    assert len(finals) == 2
    assert finals[0].start_sample == 0
    assert finals[0].end_sample == 2 * SR
    assert finals[0].forced_split
    assert finals[1].start_sample == 2 * SR
    # No gap and no overlap between consecutive finals.
    assert all(a.end_sample == b.start_sample for a, b in itertools.pairwise(finals))


def test_flush_emits_one_final_for_open_segment() -> None:
    chunker = make_chunker()
    chunker.observe([VADEvent("start", SR, 0)], SR)
    requests = chunker.flush(2 * SR)
    assert len(requests) == 1
    assert requests[0].kind == "final"
    assert chunker.flush(3 * SR) == []


def test_randomised_invariants() -> None:
    """Property-style fuzz without a Hypothesis dependency: invariants must always hold."""

    rng = random.Random(1234)  # noqa: S311 - deterministic fuzz, not cryptography
    pad = int(0.1 * SR)
    for _ in range(50):
        max_segment_ms = rng.choice([1_000, 2_000, 4_000])
        chunker = make_chunker(max_segment_ms=max_segment_ms)
        cursor = rng.randint(0, SR)
        chunker.observe([VADEvent("start", cursor, 0)], cursor)
        expected_start = max(0, cursor - pad)

        for _ in range(rng.randint(1, 12)):
            cursor += rng.randint(1, SR // 2)
            for request in chunker.observe([], cursor):
                assert request.end_sample > request.start_sample
                if request.kind == "interim":
                    assert request.start_sample >= expected_start
                    continue
                # Finals are a gapless chain: the first may be padded into pre-speech,
                # continuations must start exactly where the previous final ended.
                assert request.start_sample == expected_start, (
                    f"gap/overlap at split: {request.start_sample} != {expected_start}"
                )
                expected_start = request.end_sample
                limit = max_segment_ms * SR // 1000 + pad
                assert request.end_sample - request.start_sample <= limit
