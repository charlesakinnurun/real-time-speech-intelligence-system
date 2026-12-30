from __future__ import annotations

import pytest

from rt_speech.eval.der import Turn, compute_der, read_rttm, write_rttm


def turn(speaker: str, start: float, end: float) -> Turn:
    return Turn(speaker=speaker, start=start, end=end)


def test_identical_diarization_is_zero() -> None:
    reference = [turn("A", 0.0, 5.0), turn("B", 5.0, 10.0)]
    result = compute_der(reference, reference, collar=0.0)
    assert result.der == pytest.approx(0.0)
    assert result.jer == pytest.approx(0.0)


def test_label_permutation_is_not_an_error() -> None:
    """DER must be label-invariant: SPEAKER_01 vs SPEAKER_00 is not a mistake."""

    reference = [turn("A", 0.0, 5.0), turn("B", 5.0, 10.0)]
    hypothesis = [turn("X", 0.0, 5.0), turn("Y", 5.0, 10.0)]
    assert compute_der(reference, hypothesis, collar=0.0).der == pytest.approx(0.0)


def test_missing_hypothesis_is_all_missed_speech() -> None:
    result = compute_der([turn("A", 0.0, 5.0)], [], collar=0.0)
    assert result.der == pytest.approx(1.0)
    assert result.miss == pytest.approx(5.0, abs=0.02)
    assert result.false_alarm == pytest.approx(0.0, abs=0.02)


def test_false_alarm_alone_inflates_der() -> None:
    reference = [turn("A", 0.0, 5.0)]
    hypothesis = [turn("A", 0.0, 5.0), turn("B", 6.0, 7.0)]
    result = compute_der(reference, hypothesis, collar=0.0)
    assert result.false_alarm == pytest.approx(1.0, abs=0.02)
    assert result.der == pytest.approx(0.2, abs=0.01)


def test_overlapping_hypothesis_frames_count_as_confusion() -> None:
    reference = [turn("A", 0.0, 10.0)]
    hypothesis = [turn("A", 0.0, 10.0), turn("B", 5.0, 6.0)]
    result = compute_der(reference, hypothesis, collar=0.0)
    assert result.confusion == pytest.approx(1.0, abs=0.02)
    assert result.der == pytest.approx(0.1, abs=0.01)


def test_collar_ignores_boundary_jitter() -> None:
    reference = [turn("A", 0.0, 10.0)]
    hypothesis = [turn("A", 0.2, 9.8)]
    result = compute_der(reference, hypothesis, collar=0.25)
    assert result.der < 0.03


def test_skip_overlap_shrinks_the_scored_region() -> None:
    reference = [turn("A", 0.0, 10.0), turn("B", 5.0, 15.0)]
    hypothesis = [turn("A", 0.0, 15.0)]
    full = compute_der(reference, hypothesis, collar=0.0, skip_overlap=False)
    skipped = compute_der(reference, hypothesis, collar=0.0, skip_overlap=True)
    assert full.reference_speech > skipped.reference_speech
    assert skipped.der <= full.der


def test_swapped_speaker_mapping_is_handled() -> None:
    reference = [turn("A", 0.0, 5.0), turn("B", 5.0, 10.0)]
    hypothesis = [turn("B", 0.0, 5.0), turn("A", 5.0, 10.0)]
    result = compute_der(reference, hypothesis, collar=0.0)
    assert result.der == pytest.approx(0.0)
    assert result.jer == pytest.approx(0.0)


def test_confusion_when_mapping_is_wrong() -> None:
    reference = [turn("A", 0.0, 10.0)]
    hypothesis = [turn("B", 0.0, 5.0)]
    result = compute_der(reference, hypothesis, collar=0.0)
    # Half the segment is missed; the other half is mapped incorrectly or missing.
    assert result.miss >= 4.9
    assert result.der >= 0.5


def test_empty_inputs_are_well_defined() -> None:
    result = compute_der([], [], collar=0.25)
    assert result.der == 0.0
    assert result.reference_speech == 0.0


def test_rttm_roundtrip(tmp_path) -> None:
    turns = [turn("SPEAKER_00", 0.0, 1.5), turn("SPEAKER_01", 1.5, 3.25)]
    path = tmp_path / "x.rttm"
    write_rttm(turns, path, uri="test")
    loaded = read_rttm(path)
    assert [(t.speaker, round(t.start, 3), round(t.end, 3)) for t in loaded] == [
        ("SPEAKER_00", 0.0, 1.5),
        ("SPEAKER_01", 1.5, 3.25),
    ]
