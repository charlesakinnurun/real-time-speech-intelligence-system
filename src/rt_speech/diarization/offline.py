"""Offline diarization baseline that does not need a gated model.

Windows the audio, embeds each window, clusters globally with complete linkage, then votes
per 50 ms frame to produce a *partition* of the timeline.

It exists for three reasons:

1. ``make demo`` and the DER harness must run without a Hugging Face token.
2. It is a fair *baseline*: any pyannote result that fails to beat it on the same fixture is
   not worth its dependency.
3. It exercises the real clustering and alignment code paths, so a regression in them is
   caught in CI rather than on a GPU box.

It is not a replacement for pyannote on real conversational audio, and no document claims
otherwise.
"""

from __future__ import annotations

import math

import numpy as np

from rt_speech.diarization.base import EmbeddedTurn, FloatArray
from rt_speech.diarization.embedding import SpectralEmbedder
from rt_speech.diarization.reconcile import agglomerate_complete_linkage
from rt_speech.types import SpeakerTurn

FRAME_MS = 50


class WindowedDiarizer:
    name = "windowed"

    def __init__(
        self,
        *,
        window_s: float = 1.5,
        hop_s: float = 0.25,
        threshold: float = 0.45,
        max_speakers: int = 8,
        energy_floor_dbfs: float = -45.0,
        embedder: SpectralEmbedder | None = None,
    ) -> None:
        if window_s <= 0 or hop_s <= 0:
            raise ValueError("window_s and hop_s must be positive")
        self._window_s = window_s
        self._hop_s = hop_s
        self._threshold = threshold
        self._max_speakers = max_speakers
        self._floor = energy_floor_dbfs
        self._embedder = embedder or SpectralEmbedder()

    def diarize(self, audio: FloatArray, *, sample_rate: int = 16_000) -> list[SpeakerTurn]:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        window = int(self._window_s * sample_rate)
        hop = int(self._hop_s * sample_rate)
        if samples.size < window:
            return []

        windows: list[EmbeddedTurn] = []
        for start in range(0, samples.size - window + 1, hop):
            chunk = samples[start : start + window]
            if _dbfs(chunk) < self._floor:
                continue
            windows.append(
                EmbeddedTurn(
                    start=start / sample_rate,
                    end=(start + window) / sample_rate,
                    embedding=self._embedder.embed(chunk),
                )
            )

        if not windows:
            return []

        labels = agglomerate_complete_linkage(windows, threshold=self._threshold)
        # Enforce the speaker cap by folding the least-supported clusters into their nearest
        # kept neighbour. Deterministic: ties break on label index.
        labels = _cap_clusters(windows, labels, self._max_speakers)
        return self._vote_to_turns(labels, windows, samples, sample_rate)

    def _vote_to_turns(
        self,
        labels: list[int],
        windows: list[EmbeddedTurn],
        samples: FloatArray,
        sample_rate: int,
    ) -> list[SpeakerTurn]:
        """Majority-vote window labels onto a 50 ms grid, then merge runs.

        Windows overlap by design (a 1.5 s window gives a stable embedding), but turns must
        be a *partition*: overlapping hypothesis turns turn every frame into confusion in
        DER and double-count speech. Per-frame voting is the cheapest way to get a partition
        with boundaries at 50 ms instead of 250 ms.
        """

        frame_samples = int(sample_rate * FRAME_MS / 1000)
        frame_count = samples.size // frame_samples
        if frame_count == 0:
            return []

        active = np.empty(frame_count, dtype=bool)
        for index in range(frame_count):
            start = index * frame_samples
            active[index] = _dbfs(samples[start : start + frame_samples]) >= self._floor

        votes: list[dict[int, int]] = [{} for _ in range(frame_count)]
        for label, window in zip(labels, windows, strict=False):
            start = max(0, round(window.start * 1000 / FRAME_MS))
            end = min(frame_count, round(window.end * 1000 / FRAME_MS))
            for index in range(start, end):
                if active[index]:
                    votes[index][label] = votes[index].get(label, 0) + 1

        merged: list[SpeakerTurn] = []
        current: SpeakerTurn | None = None
        for index in range(frame_count):
            frame_votes = votes[index]
            if not frame_votes:
                current = None
                continue
            label = max(frame_votes.items(), key=lambda item: (item[1], -item[0]))[0]
            speaker = f"SPEAKER_{label:02d}"
            start_s = index * FRAME_MS / 1000.0
            end_s = start_s + FRAME_MS / 1000.0
            if (
                current is not None
                and current.speaker == speaker
                and abs(current.end - start_s) < 1e-9
            ):
                current = current.model_copy(update={"end": end_s})
                merged[-1] = current
            else:
                current = SpeakerTurn(speaker=speaker, start=start_s, end=end_s)
                merged.append(current)
        return merged


def _dbfs(samples: FloatArray) -> float:
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples))) + 1e-12)
    return 20.0 * math.log10(rms)


def _cap_clusters(windows: list[EmbeddedTurn], labels: list[int], cap: int) -> list[int]:
    support: dict[int, float] = {}
    for label, window in zip(labels, windows, strict=False):
        support[label] = support.get(label, 0.0) + window.duration
    if len(support) <= cap:
        return labels

    keep = {label for label, _ in sorted(support.items(), key=lambda item: -item[1])[:cap]}
    centroids: dict[int, np.ndarray] = {}
    for label in keep:
        members = [w.embedding for w, lab in zip(windows, labels, strict=False) if lab == label]
        centroids[label] = np.mean(np.stack(members), axis=0)

    remapped: list[int] = []
    for label, window in zip(labels, windows, strict=False):
        if label in keep:
            remapped.append(label)
            continue
        nearest = min(
            keep, key=lambda kept: float(np.linalg.norm(centroids[kept] - window.embedding))
        )
        remapped.append(nearest)
    return remapped
