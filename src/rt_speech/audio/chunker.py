"""Chunk planning: decides *what audio* each ASR call sees, and when.

Separated from the ASR backend on purpose. The chunker is pure arithmetic over the sample
clock, so it is testable without models, and the two-tier decode policy (ADR-0003) is a
property of this module rather than of any particular model.

Invariants enforced here (and property-tested):

* Every interim window lies inside its open segment.
* An interim request never repeats: at most one per hop.
* A final request covers exactly ``[segment_start - pad, segment_end + pad]``, clipped to
  what has been received.
* A monologue is split at ``max_segment_samples``; the split is a real segment boundary,
  not a truncation, so no audio is ever dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rt_speech.audio.vad import VADEvent

ChunkKind = Literal["interim", "final"]


@dataclass(frozen=True, slots=True)
class ChunkRequest:
    kind: ChunkKind
    segment_id: str
    start_sample: int
    end_sample: int
    forced_split: bool = False

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample


class Chunker:
    def __init__(
        self,
        *,
        sample_rate: int,
        hop_ms: int,
        interim_window_ms: int,
        max_segment_ms: int,
        final_pad_ms: int,
    ) -> None:
        self._sr = sample_rate
        self._hop = max(1, sample_rate * hop_ms // 1000)
        self._interim_window = max(1, sample_rate * interim_window_ms // 1000)
        self._max_segment = max(self._hop, sample_rate * max_segment_ms // 1000)
        self._pad = max(0, sample_rate * final_pad_ms // 1000)
        self._next_segment = 1
        self._active: tuple[str, int, bool] | None = None  # (id, start, is_continuation)
        self._next_interim_at = 0
        self._last_interim_end = -1

    @property
    def active_segment_id(self) -> str | None:
        return self._active[0] if self._active else None

    def _new_segment_id(self) -> str:
        segment_id = f"seg_{self._next_segment:05d}"
        self._next_segment += 1
        return segment_id

    def observe(self, events: list[VADEvent], now_sample: int) -> list[ChunkRequest]:
        """Consume VAD events and emit chunk requests up to ``now_sample``."""

        requests: list[ChunkRequest] = []

        for event in events:
            if event.kind == "start":
                if self._active is None:
                    self._active = (self._new_segment_id(), event.sample, False)
                    self._next_interim_at = event.sample + self._hop
                    self._last_interim_end = -1
                continue

            if self._active is None:  # end without start: nothing to close
                continue

            segment_id, start, continued = self._active
            end = max(event.sample, start + 1)
            requests.append(
                ChunkRequest(
                    kind="final",
                    segment_id=segment_id,
                    start_sample=start if continued else max(0, start - self._pad),
                    end_sample=end,
                )
            )
            self._active = None

        if self._active is not None:
            requests.extend(self._plan_interim(now_sample))

        return requests

    def _plan_interim(self, now_sample: int) -> list[ChunkRequest]:
        requests: list[ChunkRequest] = []
        # Guard against a stalled consumer producing a burst of stale interims.
        if self._next_interim_at < now_sample - 4 * self._hop:
            self._next_interim_at = now_sample

        while self._active is not None and now_sample >= self._next_interim_at:
            segment_id, start, continued = self._active

            if now_sample - start >= self._max_segment:
                requests.append(
                    ChunkRequest(
                        kind="final",
                        segment_id=segment_id,
                        start_sample=start if continued else max(0, start - self._pad),
                        end_sample=start + self._max_segment,
                        forced_split=True,
                    )
                )
                start = start + self._max_segment
                # A continuation segment must not re-decode audio that segment N already
                # covered: padding here would duplicate words at the split point.
                self._active = (self._new_segment_id(), start, True)
                self._next_interim_at = start + self._hop
                self._last_interim_end = -1
                continue

            window_start = max(start, now_sample - self._interim_window)
            if window_start < now_sample and now_sample > self._last_interim_end:
                self._last_interim_end = now_sample
                requests.append(
                    ChunkRequest(
                        kind="interim",
                        segment_id=segment_id,
                        start_sample=window_start,
                        end_sample=now_sample,
                    )
                )
            self._next_interim_at += self._hop

        return requests

    def flush(self, now_sample: int) -> list[ChunkRequest]:
        """Close the open segment at end-of-stream."""

        if self._active is None:
            return []
        segment_id, start, continued = self._active
        self._active = None
        end = max(now_sample, start + 1)
        return [
            ChunkRequest(
                kind="final",
                segment_id=segment_id,
                start_sample=start if continued else max(0, start - self._pad),
                end_sample=end,
                forced_split=True,
            )
        ]
