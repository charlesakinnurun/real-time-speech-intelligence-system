"""Diarization error rate, implemented from the definition rather than quoted.

We evaluate on a 10 ms frame grid, which makes every number exactly reproducible from the
RTTM files: DER = (miss + false alarm + confusion) / reference speech, all in seconds.

Choices that must be stated because they change the number:

* **Collar** (default 0.25 s) removes frames near every *reference* boundary. Boundary
  jitter is not a real diarization error, but removing too much flatters the system.
* **Overlap**: by default overlapping reference speech is scored; ``skip_overlap=True``
  reproduces the common (more flattering) convention. Both are reported by the harness,
  never just the good one.
* **Overlapping hypothesis frames** are counted as confusion: a system that puts two
  speakers on one frame has not resolved the frame.
* **JER** uses the optimal one-to-one speaker mapping (brute force up to 6 speakers, greedy
  beyond), so it cannot be gamed by relabelling.

``pyannote.metrics`` remains the cross-check when installed (``cross_check.py``); this
implementation is the one that runs in CI with no torch.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEP_S = 0.01


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True, slots=True)
class DERResult:
    der: float
    jer: float
    miss: float
    false_alarm: float
    confusion: float
    reference_speech: float
    hypothesis_speech: float
    total_scored: float
    collar: float
    skip_overlap: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "der": round(self.der, 4),
            "jer": round(self.jer, 4),
            "miss": round(self.miss, 3),
            "false_alarm": round(self.false_alarm, 3),
            "confusion": round(self.confusion, 3),
            "reference_speech": round(self.reference_speech, 3),
            "hypothesis_speech": round(self.hypothesis_speech, 3),
            "total_scored": round(self.total_scored, 3),
            "collar": self.collar,
            "skip_overlap": self.skip_overlap,
        }


def _paint(turns: Sequence[Turn], frame_count: int, step: float) -> tuple[np.ndarray, np.ndarray]:
    labels = np.full(frame_count, -1, dtype=np.int32)
    active = np.zeros(frame_count, dtype=np.int32)
    ids: dict[str, int] = {}
    for turn in turns:
        if turn.end <= turn.start:
            continue
        index = ids.setdefault(turn.speaker, len(ids))
        start = max(0, round(turn.start / step))
        end = min(frame_count, round(turn.end / step))
        if end <= start:
            continue
        labels[start:end] = index
        active[start:end] += 1
    return labels, active


def _collar_mask(
    reference: Sequence[Turn], frame_count: int, step: float, collar: float
) -> np.ndarray:
    mask = np.zeros(frame_count, dtype=bool)
    if collar <= 0:
        return mask
    for turn in reference:
        for boundary in (turn.start, turn.end):
            start = max(0, math.floor((boundary - collar) / step))
            end = min(frame_count, math.ceil((boundary + collar) / step))
            mask[start:end] = True
    return mask


def _best_mapping(matrix: np.ndarray) -> tuple[dict[int, int], float]:
    """Optimal one-to-one hyp->ref mapping and its total score.

    Label-invariance matters: DER must not punish a system for calling a speaker
    ``SPEAKER_01`` instead of ``SPEAKER_00``. Both DER and JER therefore use this mapping.
    """

    if matrix.size == 0:
        return {}, 0.0
    ref_count, hyp_count = matrix.shape
    pairs = min(ref_count, hyp_count)
    if pairs == 0:
        return {}, 0.0

    if max(ref_count, hyp_count) <= 6:
        best_score = 0.0
        best_perm: tuple[int, ...] = tuple(range(pairs))
        for permutation in itertools.permutations(range(hyp_count), pairs):
            score = float(sum(matrix[index, permutation[index]] for index in range(pairs)))
            if score > best_score:
                best_score = score
                best_perm = permutation
        return {hyp: ref for ref, hyp in enumerate(best_perm)}, best_score

    remaining = matrix.astype(np.float64).copy()
    mapping: dict[int, int] = {}
    total = 0.0
    for _ in range(pairs):
        ref_index, hyp_index = np.unravel_index(int(np.argmax(remaining)), remaining.shape)
        total += float(remaining[ref_index, hyp_index])
        mapping[int(hyp_index)] = int(ref_index)
        remaining[ref_index, :] = -1.0
        remaining[:, hyp_index] = -1.0
    return mapping, total


def compute_der(
    reference: Sequence[Turn],
    hypothesis: Sequence[Turn],
    *,
    collar: float = 0.25,
    skip_overlap: bool = False,
    step: float = STEP_S,
) -> DERResult:
    reference = [turn for turn in reference if turn.duration > 0]
    hypothesis = [turn for turn in hypothesis if turn.duration > 0]
    total = max([turn.end for turn in (*reference, *hypothesis)], default=0.0)
    if total <= 0:
        return DERResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, collar, skip_overlap)

    frame_count = math.ceil(total / step)
    ref_labels, ref_active = _paint(reference, frame_count, step)
    hyp_labels, hyp_active = _paint(hypothesis, frame_count, step)

    scored = ~_collar_mask(reference, frame_count, step, collar)
    if skip_overlap:
        scored &= ref_active <= 1

    ref_present = scored & (ref_active > 0)
    hyp_present = scored & (hyp_active > 0)
    both = ref_present & hyp_present

    miss_frames = int(np.count_nonzero(ref_present & ~hyp_present))
    fa_frames = int(np.count_nonzero(hyp_present & ~ref_present))
    single = both & (ref_active == 1) & (hyp_active == 1)

    ref_ids = {int(value) for value in ref_labels[single]} - {-1}
    hyp_ids = {int(value) for value in hyp_labels[single]} - {-1}
    overlap_matrix = np.zeros((max(len(ref_ids), 1), max(len(hyp_ids), 1)), dtype=np.int64)
    ref_index = {value: index for index, value in enumerate(sorted(ref_ids))}
    hyp_index = {value: index for index, value in enumerate(sorted(hyp_ids))}
    for ref_value, hyp_value in zip(ref_labels[single], hyp_labels[single], strict=False):
        if ref_value in ref_index and hyp_value in hyp_index:
            overlap_matrix[ref_index[ref_value], hyp_index[hyp_value]] += 1

    mapping, optimal_frames = _best_mapping(overlap_matrix)
    inverse_ref = {index: value for value, index in ref_index.items()}
    inverse_hyp = {index: value for value, index in hyp_index.items()}
    hyp_to_ref = {
        inverse_hyp[hyp_value]: inverse_ref[ref_value]
        for hyp_value, ref_value in mapping.items()
        if hyp_value in inverse_hyp and ref_value in inverse_ref
    }

    mapped = np.full(frame_count, -2, dtype=np.int32)  # -2 = unmapped hypothesis speaker
    for speaker_id, mapped_ref in hyp_to_ref.items():
        mapped[hyp_labels == speaker_id] = mapped_ref

    correct = single & (ref_labels == mapped)
    confusion_frames = int(np.count_nonzero(both & ~correct))

    denominator = int(np.count_nonzero(ref_present))
    der = 0.0 if denominator == 0 else (miss_frames + fa_frames + confusion_frames) / denominator

    total_scored = int(np.count_nonzero(ref_present | hyp_present))
    jer = 0.0 if total_scored == 0 else 1.0 - optimal_frames / total_scored

    return DERResult(
        der=float(der),
        jer=float(np.clip(jer, 0.0, 1.0)),
        miss=miss_frames * step,
        false_alarm=fa_frames * step,
        confusion=confusion_frames * step,
        reference_speech=denominator * step,
        hypothesis_speech=int(np.count_nonzero(hyp_present)) * step,
        total_scored=total_scored * step,
        collar=collar,
        skip_overlap=skip_overlap,
    )


def read_rttm(path: str | Path) -> list[Turn]:
    """Parse ``SPEAKER`` records from an RTTM file. Other record types are ignored."""

    turns: list[Turn] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        start = float(parts[3])
        duration = float(parts[4])
        speaker = parts[7]
        turns.append(Turn(speaker=speaker, start=start, end=start + duration))
    return turns


def write_rttm(turns: Iterable[Turn], path: str | Path, *, uri: str = "session") -> None:
    lines = []
    for turn in sorted(turns, key=lambda item: (item.start, item.speaker)):
        duration = turn.end - turn.start
        lines.append(
            f"SPEAKER {uri} 1 {turn.start:.3f} {duration:.3f} <NA> <NA> {turn.speaker} <NA> <NA>"
        )
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
