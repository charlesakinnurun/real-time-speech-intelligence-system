from __future__ import annotations

import numpy as np
from scripts.make_fixtures import conversation_with_turns

from rt_speech.diarization.aligner import align_words, words_to_segments
from rt_speech.diarization.offline import WindowedDiarizer
from rt_speech.eval.der import Turn, compute_der
from rt_speech.types import WordTiming


def test_windowed_baseline_recovers_two_speakers() -> None:
    audio, truth = conversation_with_turns()
    turns = WindowedDiarizer(hop_s=0.25).diarize(audio)

    assert len(turns) >= 2
    assert len({turn.speaker for turn in turns}) == 2

    reference = [Turn(speaker, start, end) for speaker, start, end in truth]
    hypothesis = [Turn(turn.speaker, turn.start, turn.end) for turn in turns]
    result = compute_der(reference, hypothesis, collar=0.25)
    # Boundary resolution is limited by the hop; the fixture is otherwise exact.
    assert result.der < 0.25, result.as_dict()


def test_windowed_baseline_is_deterministic() -> None:
    audio, _ = conversation_with_turns()
    first = WindowedDiarizer(hop_s=0.25).diarize(audio)
    second = WindowedDiarizer(hop_s=0.25).diarize(audio)
    assert [(t.speaker, t.start, t.end) for t in first] == [
        (t.speaker, t.start, t.end) for t in second
    ]


def test_short_audio_returns_no_turns() -> None:
    assert WindowedDiarizer().diarize(np.zeros(1600, dtype=np.float32)) == []


def test_alignment_labels_words_from_diarization() -> None:
    audio, _ = conversation_with_turns()
    turns = WindowedDiarizer(hop_s=0.25).diarize(audio)

    words = [
        WordTiming(text="first", start=1.0, end=1.4),
        WordTiming(text="second", start=3.4, end=3.8),
    ]
    aligned = align_words(words, turns)
    assert aligned[0].speaker is not None
    assert aligned[1].speaker is not None
    assert aligned[0].speaker != aligned[1].speaker

    segments = words_to_segments(aligned, session_id="fixture")
    assert len(segments) == 2
    assert len({segment.speaker for segment in segments}) == 2
