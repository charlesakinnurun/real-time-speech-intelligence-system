from __future__ import annotations

import numpy as np
import pytest

from rt_speech.diarization.base import l2_normalize
from rt_speech.diarization.online import OnlineClusterer


def speaker_a(noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
    return l2_normalize(base + rng.normal(0.0, noise, 4).astype(np.float32))


def speaker_b() -> np.ndarray:
    return l2_normalize(np.array([0.0, 0.0, 1.0, 0.05], dtype=np.float32))


def test_first_assignment_creates_speaker_zero() -> None:
    clusterer = OnlineClusterer()
    assignment = clusterer.assign(speaker_a(), duration_s=1.0)
    assert assignment.speaker_id == "SPEAKER_00"
    assert assignment.is_new
    assert assignment.confidence == 1.0


def test_same_speaker_is_stable_across_turns() -> None:
    clusterer = OnlineClusterer()
    first = clusterer.assign(speaker_a(), duration_s=1.0)
    second = clusterer.assign(speaker_a(noise=0.02, seed=1), duration_s=1.2)
    assert second.speaker_id == first.speaker_id
    assert not second.is_new
    assert second.distance < 0.45
    assert second.confidence > 0.5


def test_distinct_speaker_gets_new_id() -> None:
    clusterer = OnlineClusterer()
    clusterer.assign(speaker_a(), duration_s=1.0)
    assignment = clusterer.assign(speaker_b(), duration_s=1.0)
    assert assignment.speaker_id == "SPEAKER_01"
    assert assignment.is_new
    assert len(clusterer.speaker_ids) == 2


def test_low_threshold_fragments_the_same_speaker() -> None:
    """Documents the trade-off instead of pretending the threshold is free."""

    clusterer = OnlineClusterer(threshold=0.001)
    clusterer.assign(speaker_a(), duration_s=1.0)
    assignment = clusterer.assign(speaker_a(noise=0.3, seed=2), duration_s=1.0)
    assert assignment.speaker_id == "SPEAKER_01"


def test_high_threshold_merges_distinct_speakers() -> None:
    clusterer = OnlineClusterer(threshold=1.5)
    first = clusterer.assign(speaker_a(), duration_s=1.0)
    second = clusterer.assign(speaker_b(), duration_s=1.0)
    assert second.speaker_id == first.speaker_id


def test_capacity_is_respected_and_reported() -> None:
    clusterer = OnlineClusterer(max_speakers=1)
    first = clusterer.assign(speaker_a(), duration_s=1.0)
    capped = clusterer.assign(speaker_b(), duration_s=1.0)
    assert capped.speaker_id == first.speaker_id
    assert capped.at_capacity
    assert len(clusterer.speaker_ids) == 1
    assert capped.confidence < 1.0


def test_merge_retires_source_and_keeps_alias() -> None:
    clusterer = OnlineClusterer(max_speakers=4)
    clusterer.assign(speaker_a(), duration_s=1.0)
    clusterer.assign(speaker_b(), duration_s=1.0)
    clusterer.merge("SPEAKER_01", "SPEAKER_00")

    assert clusterer.resolve("SPEAKER_01") == "SPEAKER_00"
    assert clusterer.speaker_ids == ["SPEAKER_00"]
    assert clusterer.snapshot()["SPEAKER_00"] == pytest.approx(2.0)


def test_merge_unknown_speaker_raises() -> None:
    clusterer = OnlineClusterer()
    clusterer.assign(speaker_a(), duration_s=1.0)
    with pytest.raises(KeyError):
        clusterer.merge("SPEAKER_09", "SPEAKER_00")


def test_empty_embedding_is_rejected() -> None:
    with pytest.raises(ValueError):
        OnlineClusterer().assign(np.zeros(4, dtype=np.float32), duration_s=1.0)


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        OnlineClusterer(threshold=0.0)
    with pytest.raises(ValueError):
        OnlineClusterer(max_speakers=0)
