from __future__ import annotations

import pytest

from rt_speech.diarization.aligner import (
    align_word,
    align_words,
    dominant_speaker,
    words_to_segments,
)
from rt_speech.types import SpeakerTurn, WordTiming


def turn(speaker: str, start: float, end: float) -> SpeakerTurn:
    return SpeakerTurn(speaker=speaker, start=start, end=end)


def word(text: str, start: float, end: float) -> WordTiming:
    return WordTiming(text=text, start=start, end=end)


def test_word_inside_turn_is_assigned_with_full_confidence() -> None:
    result = align_word(word("hello", 1.0, 1.4), [turn("A", 0.0, 2.0)])
    assert result.speaker == "A"
    assert result.confidence == pytest.approx(1.0)
    assert not result.overlaps


def test_word_straddling_two_turns_uses_midpoint() -> None:
    turns = [turn("A", 0.0, 1.0), turn("B", 1.0, 2.0)]
    assigned = align_word(word("boundary", 0.8, 1.2), turns)
    assert assigned.speaker == "B"  # midpoint 1.0 falls in B
    assert assigned.confidence > 0.0


def test_overlap_is_flagged_and_confidence_penalised() -> None:
    turns = [turn("A", 0.0, 2.0), turn("B", 0.5, 1.5)]
    assigned = align_word(word("cross", 0.9, 1.1), turns)
    assert assigned.speaker in {"A", "B"}
    assert assigned.overlaps
    assert assigned.confidence <= 0.5


def test_gap_within_tolerance_uses_nearest_turn() -> None:
    assigned = align_word(word("hi", 2.05, 2.2), [turn("A", 0.0, 2.0)], max_gap_s=0.35)
    assert assigned.speaker == "A"
    assert 0.0 < assigned.confidence < 1.0


def test_gap_beyond_tolerance_leaves_speaker_unknown() -> None:
    assigned = align_word(word("hi", 5.0, 5.2), [turn("A", 0.0, 2.0)], max_gap_s=0.35)
    assert assigned.speaker is None
    assert assigned.confidence == 0.0


def test_no_turns_means_no_speaker_not_a_guess() -> None:
    assert align_word(word("hello", 0.0, 0.5), []).speaker is None


def test_align_words_returns_new_objects_and_preserves_text() -> None:
    words = [word("one", 0.0, 0.4), word("two", 0.4, 0.9)]
    aligned = align_words(words, [turn("A", 0.0, 1.0)])
    assert [w.text for w in aligned] == ["one", "two"]
    assert all(w.speaker == "A" for w in aligned)
    assert words[0].speaker is None  # input not mutated


def test_dominant_speaker_picks_majority() -> None:
    speaker, confidence, overlaps = dominant_speaker(
        [turn("A", 0.0, 10.0), turn("B", 8.0, 10.0)], 0.0, 10.0
    )
    assert speaker == "A"
    assert confidence < 1.0
    assert overlaps  # 20% of the segment from B is real crosstalk


def test_dominant_speaker_without_coverage() -> None:
    assert dominant_speaker([], 0.0, 1.0) == (None, 0.0, False)


def test_words_to_segments_splits_on_speaker_change() -> None:
    words = [
        word("hello", 0.0, 0.4).model_copy(update={"speaker": "A"}),
        word("there", 0.5, 0.9).model_copy(update={"speaker": "A"}),
        word("yes", 1.0, 1.3).model_copy(update={"speaker": "B"}),
    ]
    segments = words_to_segments(words, session_id="s")
    assert len(segments) == 2
    assert segments[0].speaker == "A"
    assert segments[0].text == "hello there"
    assert segments[1].speaker == "B"
    assert segments[1].start == 1.0


def test_words_to_segments_splits_on_long_gap() -> None:
    words = [
        word("first", 0.0, 0.4).model_copy(update={"speaker": "A"}),
        word("later", 5.0, 5.4).model_copy(update={"speaker": "A"}),
    ]
    segments = words_to_segments(words, session_id="s", gap_s=1.0)
    assert len(segments) == 2
