"""Glue between the streaming pipeline and diarization.

One object owns the live label state for a session: embed → assign → remember for
reconciliation → occasionally repair. The session calls ``tag`` per final segment and
``reconcile`` on a timer; it never touches embeddings or centroids directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rt_speech.config import AppConfig
from rt_speech.diarization.base import EmbeddedTurn, EmbeddingModel, FloatArray
from rt_speech.diarization.embedding import build_embedder
from rt_speech.diarization.online import Assignment, OnlineClusterer
from rt_speech.diarization.reconcile import Reconciler, Remap


@dataclass
class SpeakerTagger:
    embedder: EmbeddingModel
    clusterer: OnlineClusterer
    reconciler: Reconciler | None = None
    min_segment_s: float = 0.4
    _turns: int = field(default=0, init=False)

    @property
    def enabled(self) -> bool:
        return True

    def tag(
        self,
        audio: FloatArray,
        *,
        start_s: float,
        end_s: float,
        now_s: float | None = None,
    ) -> Assignment | None:
        duration = end_s - start_s
        if duration < self.min_segment_s:
            return None
        embedding = self.embedder.embed(audio)
        if embedding.size == 0 or not embedding.any():
            return None
        assignment = self.clusterer.assign(embedding, duration_s=duration)
        self._turns += 1
        if self.reconciler is not None:
            self.reconciler.observe(
                EmbeddedTurn(
                    start=start_s, end=end_s, embedding=embedding, speaker=assignment.speaker_id
                ),
                now_s=now_s if now_s is not None else end_s,
            )
        return assignment

    def reconcile(self, now_s: float) -> list[Remap]:
        if self.reconciler is None:
            return []
        return self.reconciler.reconcile(now_s)

    def should_reconcile(self, now_s: float) -> bool:
        return self.reconciler is not None and self.reconciler.due(now_s)


def build_tagger(config: AppConfig) -> SpeakerTagger | None:
    diarization = config.diarization
    if not diarization.enabled:
        return None

    embedder = build_embedder(
        diarization.embedder, model=diarization.model, device=config.asr.device
    )
    clusterer = OnlineClusterer(
        threshold=diarization.distance_threshold,
        max_speakers=diarization.max_speakers,
    )
    reconciler = Reconciler(
        clusterer=clusterer,
        window_s=diarization.reconcile_window_s,
        interval_s=diarization.reconcile_interval_s,
        threshold=diarization.distance_threshold,
        min_turn_s=diarization.min_segment_ms / 1000.0,
    )
    return SpeakerTagger(
        embedder=embedder,
        clusterer=clusterer,
        reconciler=reconciler,
        min_segment_s=diarization.min_segment_ms / 1000.0,
    )
