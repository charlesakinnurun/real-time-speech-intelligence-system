from __future__ import annotations

import numpy as np
import pytest

from rt_speech.diarization.base import cosine_distance, l2_normalize
from rt_speech.diarization.embedding import PyannoteEmbedder, SpectralEmbedder, build_embedder
from rt_speech.types import SpeakerTurn


def tone(seconds: float, frequency: float) -> np.ndarray:
    t = np.arange(int(seconds * 16_000), dtype=np.float32) / 16_000
    return (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def test_spectral_embedder_is_deterministic_and_normalised() -> None:
    embedder = SpectralEmbedder()
    first = embedder.embed(tone(1.5, 200.0))
    second = embedder.embed(tone(1.5, 200.0))
    np.testing.assert_allclose(first, second)
    assert float(np.linalg.norm(first)) == pytest.approx(1.0, abs=1e-5)


def test_spectral_embedder_separates_distinct_frequencies() -> None:
    embedder = SpectralEmbedder()
    low = embedder.embed(tone(1.0, 180.0))
    high = embedder.embed(tone(1.0, 240.0))
    assert cosine_distance(low, high) > 0.45


def test_spectral_embedder_same_frequency_is_close() -> None:
    embedder = SpectralEmbedder()
    first = embedder.embed(tone(1.0, 180.0))
    second = embedder.embed(tone(1.0, 180.0) * 0.5)  # amplitude change only
    assert cosine_distance(first, second) < 0.05


def test_spectral_embedder_handles_too_short_audio() -> None:
    embedder = SpectralEmbedder()
    assert embedder.embed(np.zeros(100, dtype=np.float32)).sum() == 0.0


def test_spectral_embedder_rejects_degenerate_configuration() -> None:
    with pytest.raises(ValueError):
        SpectralEmbedder(bands=1)


def test_build_embedder_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        build_embedder("whisper")


def test_pyannote_embedder_does_not_load_until_needed() -> None:
    embedder = PyannoteEmbedder("pyannote/embedding")
    assert embedder.dimension is None
    assert embedder.name == "pyannote"


def test_pyannote_embedder_reports_missing_dependency_clearly() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        from rt_speech.errors import BackendUnavailableError

        with pytest.raises(BackendUnavailableError):
            PyannoteEmbedder().warmup()
    else:  # pragma: no cover - only on a machine with torch
        pytest.skip("torch is installed; the failure path is hardware-dependent")


def test_l2_normalize_handles_zero_vector() -> None:
    assert l2_normalize(np.zeros(4, dtype=np.float32)).sum() == 0.0


def test_cosine_distance_bounds() -> None:
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    assert cosine_distance(a, a) == pytest.approx(0.0)
    assert cosine_distance(a, b) == pytest.approx(1.0)
    assert cosine_distance(np.zeros(2, dtype=np.float32), b) == pytest.approx(1.0)


def test_mark_overlaps_flags_intersecting_speakers() -> None:
    from rt_speech.diarization.pyannote_backend import mark_overlaps

    turns = [
        SpeakerTurn(speaker="A", start=0.0, end=3.0),
        SpeakerTurn(speaker="B", start=2.0, end=4.0),
        SpeakerTurn(speaker="A", start=5.0, end=6.0),
    ]
    marked = mark_overlaps(turns)
    assert [turn.overlap for turn in marked] == [True, True, False]
    assert [turn.start for turn in marked] == [0.0, 2.0, 5.0]
