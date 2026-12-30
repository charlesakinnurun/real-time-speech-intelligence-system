"""Periodic reconciliation: re-cluster a trailing window and repair live labels.

Why not just re-diarize everything? Because a global pass over a growing recording is
O(session) work per pass and would eventually miss the latency budget. A 120 s window is a
fixed cost that catches the failure we actually care about: **one person split across two
live ids**, which happens when the first turn of a speaker is too short or too noisy to
anchor a centroid.

Reconciliation never renames a speaker silently. It returns ``Remap`` records, the clusterer
is updated, and the caller emits them on the wire so a client can correct text it has
already rendered.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from rt_speech.diarization.base import EmbeddedTurn, cosine_distance, l2_normalize
from rt_speech.diarization.online import OnlineClusterer


@dataclass(frozen=True, slots=True)
class Remap:
    old: str
    new: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"old_speaker": self.old, "new_speaker": self.new, "reason": self.reason}


def agglomerate_complete_linkage(turns: list[EmbeddedTurn], *, threshold: float) -> list[int]:
    """Cluster turn embeddings with complete linkage on cosine distance.

    Complete linkage (max distance between members) is chosen over single linkage because
    chaining is fatal here: a chain merges A into B through one noisy turn, and every
    downstream label inherits the error. Complete linkage refuses to merge while any pair is
    still far apart, which is the conservative failure we want.
    """

    count = len(turns)
    if count == 0:
        return []
    if count == 1:
        return [0]

    vectors = [l2_normalize(turn.embedding) for turn in turns]
    distances = np.zeros((count, count), dtype=np.float64)
    for i in range(count):
        for j in range(i + 1, count):
            distances[i, j] = distances[j, i] = cosine_distance(vectors[i], vectors[j])

    members: dict[int, list[int]] = {index: [index] for index in range(count)}
    while True:
        ids = sorted(members)
        best: tuple[float, int, int] | None = None
        for left, right in itertools.combinations(ids, 2):
            linkage = max(distances[a, b] for a in members[left] for b in members[right])
            if linkage <= threshold and (best is None or linkage < best[0]):
                best = (linkage, left, right)
        if best is None:
            break
        _, left, right = best
        members[left].extend(members.pop(right))

    labels = [0] * count
    for label, (_, indices) in enumerate(sorted(members.items())):
        for index in indices:
            labels[index] = label
    return labels


@dataclass
class Reconciler:
    clusterer: OnlineClusterer
    window_s: float = 120.0
    interval_s: float = 30.0
    threshold: float | None = None
    min_turn_s: float = 0.4
    _turns: list[EmbeddedTurn] = field(default_factory=list)
    _last_pass: float = 0.0

    def __post_init__(self) -> None:
        if self.threshold is None:
            self.threshold = self.clusterer.threshold
        if self.window_s <= 0 or self.interval_s <= 0:
            raise ValueError("window_s and interval_s must be positive")

    @property
    def pending_turns(self) -> int:
        return len(self._turns)

    def observe(self, turn: EmbeddedTurn, *, now_s: float) -> None:
        if turn.duration < self.min_turn_s:
            return
        self._turns.append(turn)
        self._prune(now_s)

    def due(self, now_s: float) -> bool:
        return now_s - self._last_pass >= self.interval_s and len(self._turns) >= 2

    def reconcile(self, now_s: float) -> list[Remap]:
        """Run one pass. Returns the remaps a client must apply, in order."""

        self._last_pass = now_s
        self._prune(now_s)
        turns = self._turns
        if len(turns) < 2:
            return []

        labels = agglomerate_complete_linkage(turns, threshold=float(self.threshold or 0.45))

        # For each global cluster, how much time did each live speaker contribute?
        weights: dict[int, dict[str, float]] = {}
        for label, turn in zip(labels, turns, strict=False):
            speaker = turn.speaker
            if speaker is None:
                continue
            canonical = self.clusterer.resolve(speaker)
            weights.setdefault(label, {})
            weights[label][canonical] = weights[label].get(canonical, 0.0) + turn.duration

        remaps: list[Remap] = []
        for cluster_weights in weights.values():
            if len(cluster_weights) < 2:
                continue
            # The speaker with the most evidence in this cluster owns the label.
            canonical = max(cluster_weights.items(), key=lambda item: item[1])[0]
            for speaker, _duration in sorted(cluster_weights.items()):
                if speaker == canonical:
                    continue
                self.clusterer.merge(speaker, canonical)
                remaps.append(
                    Remap(
                        old=speaker,
                        new=canonical,
                        reason="reconciliation_merge",
                    )
                )

        return remaps

    def _prune(self, now_s: float) -> None:
        cutoff = now_s - self.window_s
        if self._turns and self._turns[0].end < cutoff:
            self._turns = [turn for turn in self._turns if turn.end >= cutoff]
