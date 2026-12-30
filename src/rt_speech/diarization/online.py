"""Online speaker clustering.

This is the part that makes live speaker labels possible at all. pyannote's diarization
pipeline is offline: it wants the whole file and performs global clustering. To label a
segment within seconds we instead maintain centroids incrementally and assign each new
segment to the nearest one.

The trade-off is explicit and measured in Phase 2: online labels are provisional, can split
one person into two, and are order-sensitive. That is why reconciliation exists
(``reconcile.py``) and why the protocol has a ``remap`` event.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rt_speech.diarization.base import Embedding, centroid, cosine_distance, l2_normalize


@dataclass(slots=True)
class SpeakerCluster:
    speaker_id: str
    centroid: Embedding
    turns: int = 0
    total_duration: float = 0.0

    @property
    def label(self) -> str:
        return self.speaker_id


@dataclass(frozen=True, slots=True)
class Assignment:
    speaker_id: str
    distance: float
    confidence: float
    is_new: bool
    at_capacity: bool = False


@dataclass
class OnlineClusterer:
    """Greedy nearest-centroid assignment with a novelty threshold.

    ``threshold`` is cosine *distance* (0 = identical, 2 = opposite). Too high and distinct
    speakers merge; too low and one speaker fragments. The value is a config knob precisely
    because it is corpus-dependent; Phase 2 reports the sensitivity rather than fixing a
    number and calling it correct.
    """

    threshold: float = 0.45
    max_speakers: int = 8
    prefix: str = "SPEAKER"
    _clusters: dict[str, SpeakerCluster] = field(default_factory=dict)
    _aliases: dict[str, str] = field(default_factory=dict)
    _next_index: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 2.0:
            raise ValueError("threshold must be in (0, 2]")
        if self.max_speakers < 1:
            raise ValueError("max_speakers must be >= 1")

    # -- introspection -----------------------------------------------------------
    @property
    def clusters(self) -> tuple[SpeakerCluster, ...]:
        return tuple(self._clusters.values())

    @property
    def speaker_ids(self) -> list[str]:
        return list(self._clusters)

    def resolve(self, speaker_id: str) -> str:
        """Follow merge aliases to the canonical id."""

        seen = set()
        current = speaker_id
        while current in self._aliases and current not in seen:
            seen.add(current)
            current = self._aliases[current]
        return current

    # -- assignment --------------------------------------------------------------
    def assign(self, embedding: Embedding, *, duration_s: float) -> Assignment:
        if embedding.size == 0 or not np.any(embedding):
            raise ValueError("cannot cluster an empty or all-zero embedding")

        vector = l2_normalize(embedding)
        if not self._clusters:
            cluster = self._create(vector, duration_s)
            return Assignment(cluster.speaker_id, 0.0, 1.0, is_new=True)

        best_id, best_distance = min(
            (
                (cluster.speaker_id, cosine_distance(vector, cluster.centroid))
                for cluster in self._clusters.values()
            ),
            key=lambda item: item[1],
        )

        if best_distance <= self.threshold:
            cluster = self._clusters[best_id]
            weight = max(duration_s, 1e-3)
            merged = centroid([cluster.centroid, vector], weights=[cluster.total_duration, weight])
            cluster.centroid = merged
            cluster.turns += 1
            cluster.total_duration += duration_s
            return Assignment(
                best_id, best_distance, float(np.clip(1.0 - best_distance, 0.0, 1.0)), False
            )

        if len(self._clusters) < self.max_speakers:
            cluster = self._create(vector, duration_s)
            return Assignment(cluster.speaker_id, best_distance, 1.0, is_new=True)

        # At capacity: assign to the nearest cluster but say so. Silently inventing a new
        # speaker id beyond the cap would corrupt every downstream label.
        cluster = self._clusters[best_id]
        cluster.turns += 1
        cluster.total_duration += duration_s
        return Assignment(
            best_id,
            best_distance,
            float(np.clip(1.0 - best_distance, 0.0, 1.0)) * 0.5,
            is_new=False,
            at_capacity=True,
        )

    def _create(self, vector: Embedding, duration_s: float) -> SpeakerCluster:
        speaker_id = f"{self.prefix}_{self._next_index:02d}"
        self._next_index += 1
        cluster = SpeakerCluster(
            speaker_id=speaker_id,
            centroid=l2_normalize(vector),
            turns=1,
            total_duration=max(duration_s, 0.0),
        )
        self._clusters[speaker_id] = cluster
        return cluster

    # -- maintenance -------------------------------------------------------------
    def merge(self, source: str, target: str) -> None:
        """Fold ``source`` into ``target``. The source id is retired, never reused."""

        source_id = self.resolve(source)
        target_id = self.resolve(target)
        if source_id == target_id:
            return
        if source_id not in self._clusters or target_id not in self._clusters:
            raise KeyError(f"cannot merge unknown speaker pair: {source} -> {target}")

        src = self._clusters.pop(source_id)
        dst = self._clusters[target_id]
        dst.centroid = centroid(
            [dst.centroid, src.centroid],
            weights=[max(dst.total_duration, 1e-3), max(src.total_duration, 1e-3)],
        )
        dst.turns += src.turns
        dst.total_duration += src.total_duration
        self._aliases[source_id] = target_id

    def snapshot(self) -> dict[str, float]:
        """Durations per canonical speaker, for logging and remap decisions."""

        totals: dict[str, float] = {}
        for cluster in self._clusters.values():
            canonical = self.resolve(cluster.speaker_id)
            totals[canonical] = totals.get(canonical, 0.0) + cluster.total_duration
        return totals
