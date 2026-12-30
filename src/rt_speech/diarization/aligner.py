"""Word ↔ speaker alignment.

Whisper gives word times; diarization gives speaker turns; neither gives the other. The
join is by **word midpoint**: majority-vote by midpoints is the standard approach because
words rarely straddle a turn boundary cleanly, and midpoint is robust to asymmetric
backchannel interjections at the edges.

The rules are explicit because every one of them is a judgement call a reviewer will ask
about:

* one covering turn  -> assign it, confidence = coverage ratio
* multiple turns     -> assign the turn with the largest overlap, mark ``overlaps``
* no covering turn   -> nearest turn within ``max_gap_s``, confidence scaled by distance
* still nothing      -> ``speaker=None``; never invent a speaker to fill the hole
"""

from __future__ import annotations

from dataclasses import dataclass

from rt_speech.types import Segment, SpeakerTurn, WordTiming


@dataclass(frozen=True, slots=True)
class Alignment:
    speaker: str | None
    confidence: float
    overlaps: bool


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def align_word(word: WordTiming, turns: list[SpeakerTurn], *, max_gap_s: float = 0.35) -> Alignment:
    if not turns:
        return Alignment(None, 0.0, False)

    duration = max(word.end - word.start, 1e-6)
    midpoint = (word.start + word.end) / 2.0

    covering = [turn for turn in turns if turn.start <= midpoint < turn.end]
    if covering:
        scored = sorted(
            ((_overlap(word.start, word.end, t.start, t.end), t) for t in covering),
            key=lambda item: (-item[0], item[1].start),
        )
        best_overlap, best_turn = scored[0]
        distinct_speakers = {turn.speaker for turn in covering}
        confidence = min(1.0, best_overlap / duration)
        if len(distinct_speakers) > 1:
            # Genuine overlap: the label is a decision, not a fact.
            confidence *= 0.5
        return Alignment(best_turn.speaker, confidence, len(distinct_speakers) > 1)

    nearest = min(turns, key=lambda turn: min(abs(turn.start - midpoint), abs(turn.end - midpoint)))
    gap = min(abs(nearest.start - midpoint), abs(nearest.end - midpoint))
    if gap <= max_gap_s:
        return Alignment(nearest.speaker, max(0.1, 1.0 - gap / max(max_gap_s, 1e-6)), False)
    return Alignment(None, 0.0, False)


def align_words(
    words: list[WordTiming], turns: list[SpeakerTurn], *, max_gap_s: float = 0.35
) -> list[WordTiming]:
    aligned: list[WordTiming] = []
    for word in words:
        result = align_word(word, turns, max_gap_s=max_gap_s)
        aligned.append(
            word.model_copy(
                update={
                    "speaker": result.speaker,
                    "probability": word.probability,
                }
            )
        )
    return aligned


def words_to_segments(
    words: list[WordTiming], *, session_id: str, gap_s: float = 1.0
) -> list[Segment]:
    """Group speaker-labelled words into segments for document output.

    A new segment starts when the speaker changes or the acoustic gap exceeds ``gap_s``.
    This is a presentation/lookup convenience: the word-level record remains authoritative.
    """

    segments: list[Segment] = []
    current: list[WordTiming] = []

    def flush() -> None:
        if not current:
            return
        segments.append(
            Segment(
                segment_id=f"seg_{len(segments) + 1:05d}",
                session_id=session_id,
                text=" ".join(word.text for word in current),
                words=list(current),
                start=current[0].start,
                end=current[-1].end,
                speaker=current[0].speaker,
                speaker_confidence=1.0 if current[0].speaker else None,
            )
        )
        current.clear()

    for word in sorted(words, key=lambda item: item.start):
        if current:
            previous = current[-1]
            if word.speaker != previous.speaker or word.start - previous.end > gap_s:
                flush()
        current.append(word)
    flush()
    return segments


def dominant_speaker(
    turns: list[SpeakerTurn], start: float, end: float, *, overlap_margin: float = 0.2
) -> tuple[str | None, float, bool]:
    """Speaker for a whole segment: the one covering the most of it.

    Returns ``(speaker, confidence, overlaps)``. ``overlaps`` is true when a second speaker
    covers at least ``overlap_margin`` of the segment — the honest answer for a crosstalk
    segment, instead of silently picking a winner.
    """

    duration = max(end - start, 1e-6)
    coverage: dict[str, float] = {}
    for turn in turns:
        overlap = _overlap(start, end, turn.start, turn.end)
        if overlap <= 0.0:
            continue
        coverage[turn.speaker] = coverage.get(turn.speaker, 0.0) + overlap

    if not coverage:
        return None, 0.0, False

    ranked = sorted(coverage.items(), key=lambda item: -item[1])
    speaker, best = ranked[0]
    confidence = min(1.0, best / duration)
    overlaps = len(ranked) > 1 and ranked[1][1] / duration >= overlap_margin
    if overlaps:
        confidence *= 0.5
    return speaker, confidence, overlaps
