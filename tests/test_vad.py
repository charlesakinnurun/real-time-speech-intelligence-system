from __future__ import annotations

import numpy as np

from rt_speech.audio.vad import EnergyVAD, Segmenter, build_vad_model

FRAME = 512  # 32 ms at 16 kHz


def make_segmenter(**overrides: float | int) -> Segmenter:
    params: dict[str, float | int] = {
        "sample_rate": 16_000,
        "frame_samples": FRAME,
        "start_threshold": 0.5,
        "end_threshold": 0.35,
        "min_speech_ms": 96,  # 3 frames
        "min_silence_ms": 160,  # 5 frames
        "pad_ms": 32,  # 1 frame
    }
    params.update(overrides)
    return Segmenter(**params)  # type: ignore[arg-type]


def feed(
    segmenter: Segmenter, probabilities: list[float], start_frame: int = 0
) -> list[tuple[str, int]]:
    events: list[tuple[str, int]] = []
    for index, probability in enumerate(probabilities):
        event = segmenter.push(probability, start_frame + index)
        if event is not None:
            events.append((event.kind, event.sample))
    return events


def test_silence_produces_no_events() -> None:
    segmenter = make_segmenter()
    assert feed(segmenter, [0.01] * 50) == []
    assert not segmenter.in_speech


def test_speech_start_is_padded_and_end_follows_min_silence() -> None:
    segmenter = make_segmenter()
    events = feed(segmenter, [0.01] * 4 + [0.9] * 5)
    assert events == [("start", 3 * FRAME)]  # 4th frame minus one frame of pre-roll

    events = feed(segmenter, [0.01] * 5, start_frame=9)
    assert events == [("end", 10 * FRAME)]  # last speech frame (8) + 1, plus one frame of pad
    assert not segmenter.in_speech


def test_short_burst_is_rejected() -> None:
    segmenter = make_segmenter()
    assert feed(segmenter, [0.9, 0.01, 0.01, 0.01]) == []
    assert not segmenter.in_speech


def test_between_thresholds_does_not_end_a_segment() -> None:
    segmenter = make_segmenter()
    feed(segmenter, [0.9] * 5)
    assert segmenter.in_speech
    # 0.4 is below start (0.5) but above end (0.35): hysteresis keeps the segment open.
    assert feed(segmenter, [0.4] * 10, start_frame=5) == []
    assert segmenter.in_speech


def test_end_never_precedes_start() -> None:
    segmenter = make_segmenter()
    feed(segmenter, [0.9] * 4)
    start = segmenter.speech_start_sample
    assert start is not None
    events = feed(segmenter, [0.0] * 8, start_frame=4)
    assert events and events[0][1] > start


def test_flush_closes_open_segment() -> None:
    segmenter = make_segmenter()
    feed(segmenter, [0.9] * 6)
    event = segmenter.flush(at_sample=10 * FRAME)
    assert event is not None and event.kind == "end"
    assert event.sample == 10 * FRAME
    assert not segmenter.in_speech


def test_energy_vad_separates_tone_from_silence() -> None:
    vad = EnergyVAD(threshold_dbfs=-40.0)
    t = np.arange(FRAME, dtype=np.float32) / 16_000
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    quiet = np.zeros(FRAME, dtype=np.float32)

    assert float(vad.probabilities(tone)[0]) > 0.5
    assert float(vad.probabilities(quiet)[0]) < 0.1


def test_build_vad_model_rejects_unknown_backend() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_vad_model("magic")
