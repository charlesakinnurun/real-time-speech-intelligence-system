"""Per-stream orchestrator.

Owns the audio ring buffer, the VAD/endpointing state machine, the chunk planner, and the
two ASR tiers. Everything upstream of diarization happens here.

Concurrency rules (deliberate, and the reason this class is not just a function):

* **Finals are awaited.** If we cannot decode the final, the transcript is wrong; better to
  apply backpressure than to emit a hole. The socket read loop stalls, TCP pushes back on
  the client.
* **Interims are opportunistic.** One in flight at a time; a hop that arrives while a decode
  is running is dropped and counted, not queued. Queueing stale interims spends GPU on text
  nobody will see.
* **A final cancels an in-flight interim** for the same segment. Its output is superseded,
  and emitting it after the final would break the "final is authoritative" contract.
  Cancellation stops the *await*, not the CTranslate2 call already inside a worker thread;
  that cost is real and shows up in the RTF metric, so we do not pretend otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

import numpy as np
from pydantic import BaseModel

from rt_speech.asr.base import ASRBackend, ASRResult
from rt_speech.asr.streaming import AgreementState
from rt_speech.audio.chunker import Chunker, ChunkRequest
from rt_speech.audio.frames import AudioFrame, FrameSplitter, RingBuffer, pcm16_to_float
from rt_speech.audio.vad import Segmenter, VADModel, build_vad_model
from rt_speech.config import AppConfig
from rt_speech.diarization.tagger import SpeakerTagger, build_tagger
from rt_speech.errors import ProtocolError, SessionClosedError
from rt_speech.pipeline.events import (
    ErrorEvent,
    FinalEvent,
    PartialEvent,
    ReadyEvent,
    RemapEvent,
    StoppedEvent,
    WarningEvent,
)
from rt_speech.types import Segment, TranscriptDocument, WordTiming

log = logging.getLogger(__name__)

EventT = TypeVar("EventT", bound=BaseModel)


class EventSink(Protocol):
    async def send(self, event: BaseModel) -> None: ...


@dataclass
class SessionStats:
    audio_seconds: float = 0.0
    segments: int = 0
    partials: int = 0
    dropped_interims: int = 0
    decode_seconds: float = 0.0
    final_latencies: list[float] = field(default_factory=list)
    partial_latencies: list[float] = field(default_factory=list)
    speakers: int = 0

    def as_totals(self) -> dict[str, float]:
        return {
            "audio_seconds": round(self.audio_seconds, 3),
            "segments": float(self.segments),
            "partials": float(self.partials),
            "dropped_interims": float(self.dropped_interims),
            "decode_seconds": round(self.decode_seconds, 3),
            "speakers": float(self.speakers),
        }


class StreamingSession:
    def __init__(
        self,
        session_id: str,
        config: AppConfig,
        sink: EventSink,
        *,
        interim_backend: ASRBackend,
        final_backend: ASRBackend,
        vad_model: VADModel | None = None,
        tagger: SpeakerTagger | None = None,
    ) -> None:
        self.session_id = session_id
        self._config = config
        self._sink = sink
        self._interim = interim_backend
        self._final = final_backend
        self._tagger = tagger if tagger is not None else build_tagger(config)

        audio = config.audio
        self._sr = audio.sample_rate
        self._vad_model = vad_model or build_vad_model(
            config.vad.backend,
            model_path=config.vad.model_path,
            energy_threshold_dbfs=config.vad.energy_threshold_dbfs,
        )
        self._segmenter = Segmenter(
            sample_rate=audio.sample_rate,
            frame_samples=self._vad_model.frame_samples,
            start_threshold=config.vad.speech_start_threshold,
            end_threshold=config.vad.speech_end_threshold,
            min_speech_ms=config.vad.min_speech_ms,
            min_silence_ms=config.vad.min_silence_ms,
            pad_ms=config.vad.speech_pad_ms,
        )
        self._chunker = Chunker(
            sample_rate=audio.sample_rate,
            hop_ms=config.asr.hop_ms,
            interim_window_ms=config.asr.interim_window_ms,
            max_segment_ms=config.asr.max_segment_ms,
            final_pad_ms=config.asr.final_pad_ms,
        )

        self._splitter = FrameSplitter(audio.frame_bytes, sample_rate=audio.sample_rate)
        self._buffer = RingBuffer(audio.sample_rate * audio.ring_buffer_seconds)
        self._vad_pending = np.zeros(0, dtype=np.float32)
        self._vad_frame_index = 0
        self._vad_processed_sample = 0
        self._now_sample = 0

        self._agreement: dict[str, AgreementState] = {}
        self._last_partial: dict[str, str] = {}
        self._segments: list[Segment] = []
        self._interim_task: asyncio.Task[None] | None = None
        self._seq = 0
        self._closed = False
        self._started = False
        self._last_audio_at = time.monotonic()
        self.stats = SessionStats()

    # -- lifecycle ---------------------------------------------------------------
    async def start(self) -> ReadyEvent:
        if self._started:
            raise RuntimeError("session already started")
        self._started = True
        return await self._emit(
            ReadyEvent(
                session_id=self.session_id,
                seq=0,
                models={
                    "interim": f"{self._interim.name}:{self._interim.model}",
                    "final": f"{self._final.name}:{self._final.model}",
                    "diarization": self._tagger.embedder.name if self._tagger else "disabled",
                },
                vad_backend=self._config.vad.backend,
                config={
                    "sample_rate": self._sr,
                    "frame_ms": self._config.audio.frame_ms,
                    "hop_ms": self._config.asr.hop_ms,
                    "min_silence_ms": self._config.vad.min_silence_ms,
                },
            )
        )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_audio_at

    @property
    def audio_seconds(self) -> float:
        return self._now_sample / self._sr

    # -- ingest ------------------------------------------------------------------
    async def push_bytes(self, payload: bytes) -> None:
        if self._closed:
            raise SessionClosedError("session is closed")
        if len(payload) > self._config.audio.max_frame_bytes:
            raise ProtocolError(
                f"frame of {len(payload)} bytes exceeds limit {self._config.audio.max_frame_bytes}"
            )
        await self.push_frames(self._splitter.feed(payload))

    async def push_frames(self, frames: list[AudioFrame]) -> None:
        for frame in frames:
            self._buffer.append(frame.samples)
            self._now_sample = frame.end_sample
            await self._advance(frame.end_sample)
        self._last_audio_at = time.monotonic()

    async def _advance(self, now_sample: int) -> None:
        fresh = pcm16_to_float(self._buffer.read(self._vad_processed_sample, now_sample))
        self._vad_processed_sample = now_sample
        if fresh.size:
            self._vad_pending = np.concatenate((self._vad_pending, fresh))

        frame_samples = self._vad_model.frame_samples
        events = []
        while self._vad_pending.size >= frame_samples:
            chunk = self._vad_pending[:frame_samples]
            self._vad_pending = self._vad_pending[frame_samples:]
            for probability in self._vad_model.probabilities(chunk):
                event = self._segmenter.push(float(probability), self._vad_frame_index)
                self._vad_frame_index += 1
                if event is not None:
                    events.append(event)

        requests = self._chunker.observe(events, now_sample)
        await self._dispatch(requests)

    async def _dispatch(self, requests: list[ChunkRequest]) -> None:
        for request in requests:
            if request.kind == "final":
                await self._cancel_interim()
                await self._decode_final(request)
            else:
                self._schedule_interim(request)

    # -- interim tier ------------------------------------------------------------
    def _schedule_interim(self, request: ChunkRequest) -> None:
        if self._interim_task is not None and not self._interim_task.done():
            self.stats.dropped_interims += 1
            return
        self._interim_task = asyncio.create_task(self._run_interim(request))

    async def _run_interim(self, request: ChunkRequest) -> None:
        started = time.perf_counter()
        try:
            result = await self._transcribe(self._interim, request)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._warn("interim_decode_failed", repr(exc), degraded=True)
            return

        state = self._agreement.setdefault(request.segment_id, AgreementState())
        partial = state.observe(result.text.split())
        self.stats.decode_seconds += result.decode_seconds
        if not partial.display or partial.display == self._last_partial.get(request.segment_id):
            return
        self._last_partial[request.segment_id] = partial.display
        self.stats.partials += 1
        self.stats.partial_latencies.append(time.perf_counter() - started)
        await self._emit(
            PartialEvent(
                session_id=self.session_id,
                seq=0,
                segment_id=request.segment_id,
                text=partial.display,
                stable_prefix=partial.stable,
                start=request.start_sample / self._sr,
                end=request.end_sample / self._sr,
            )
        )

    async def _cancel_interim(self) -> None:
        task = self._interim_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    # -- final tier --------------------------------------------------------------
    async def _decode_final(self, request: ChunkRequest) -> None:
        started = time.perf_counter()
        try:
            result = await self._transcribe(self._final, request)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("final decode failed", extra={"segment_id": request.segment_id})
            await self._emit(
                ErrorEvent(
                    session_id=self.session_id,
                    seq=0,
                    code=getattr(exc, "code", "decode_failed"),
                    message="final decode failed for this segment",
                    detail=str(exc),
                    retryable=True,
                )
            )
            return

        segment = self._build_segment(request, result)
        segment = await self._label_segment(segment, request)
        self._segments.append(segment)
        self.stats.decode_seconds += result.decode_seconds
        self.stats.segments += 1
        self.stats.final_latencies.append(time.perf_counter() - started)
        self._agreement.pop(request.segment_id, None)
        self._last_partial.pop(request.segment_id, None)
        await self._emit(FinalEvent(session_id=self.session_id, seq=0, segment=segment))
        await self._maybe_reconcile()

    async def _label_segment(self, segment: Segment, request: ChunkRequest) -> Segment:
        """Attach a live speaker label. Diarization failure must not lose the transcript."""

        if self._tagger is None:
            return segment
        try:
            audio = pcm16_to_float(self._buffer.read(request.start_sample, request.end_sample))
            assignment = await asyncio.to_thread(
                self._tagger.tag,
                audio,
                start_s=segment.start,
                end_s=segment.end,
                now_s=segment.end,
            )
        except Exception as exc:
            await self._warn("diarization_failed", repr(exc), degraded=True)
            return segment
        if assignment is None:
            return segment
        words = [
            word.model_copy(update={"speaker": assignment.speaker_id}) for word in segment.words
        ]
        return segment.model_copy(
            update={
                "speaker": assignment.speaker_id,
                "speaker_confidence": assignment.confidence,
                "words": words,
            }
        )

    async def _maybe_reconcile(self) -> None:
        """Repair live labels when reconciliation is due (ADR-0002)."""

        tagger = self._tagger
        if tagger is None:
            return
        now = self.audio_seconds
        if not tagger.should_reconcile(now):
            return
        try:
            remaps = await asyncio.to_thread(tagger.reconcile, now)
        except Exception as exc:
            await self._warn("reconciliation_failed", repr(exc), degraded=True)
            return
        for remap in remaps:
            log.info(
                "speaker remap",
                extra={"session_id": self.session_id, "old": remap.old, "new": remap.new},
            )
            self._apply_remap(remap.old, remap.new)
            await self._emit(
                RemapEvent(
                    session_id=self.session_id,
                    seq=0,
                    old_speaker=remap.old,
                    new_speaker=remap.new,
                    reason=remap.reason,
                )
            )

    def _apply_remap(self, old: str, new: str) -> None:
        """Keep the persisted document consistent with what the client was told.

        Without this, a reconciliation that fires after a segment was emitted would leave
        storage referring to a speaker id the client has already merged away.
        """

        updated: list[Segment] = []
        for segment in self._segments:
            if segment.speaker != old:
                updated.append(segment)
                continue
            words = [
                word.model_copy(update={"speaker": new}) if word.speaker == old else word
                for word in segment.words
            ]
            updated.append(segment.model_copy(update={"speaker": new, "words": words}))
        self._segments = updated

    def document(self) -> TranscriptDocument:
        """The session's finalized segments, ready to persist or serve."""

        speakers = sorted({segment.speaker for segment in self._segments if segment.speaker})
        return TranscriptDocument(
            session_id=self.session_id,
            segments=list(self._segments),
            speaker_ids=speakers,
            backend={
                "asr": f"{self._final.name}:{self._final.model}",
                "diarization": self._tagger.embedder.name if self._tagger else "disabled",
            },
            capabilities={
                "word_timestamps": any(segment.words for segment in self._segments),
                "diarization": bool(speakers),
                "streaming": True,
            },
        )

    def _build_segment(self, request: ChunkRequest, result: ASRResult) -> Segment:
        offset = request.start_sample / self._sr
        end = request.end_sample / self._sr
        words: list[WordTiming] = []
        for word in result.words:
            text = word.text.strip()
            if not text:
                continue
            start_s = min(max(offset + word.start, offset), end)
            end_s = min(max(offset + word.end, start_s), end)
            words.append(
                WordTiming(text=text, start=start_s, end=end_s, probability=word.probability)
            )
        return Segment(
            segment_id=request.segment_id,
            session_id=self.session_id,
            text=result.text.strip(),
            words=words,
            start=offset,
            end=end,
            language=result.language,
            language_probability=result.language_probability,
            complete=True,
        )

    async def _transcribe(self, backend: ASRBackend, request: ChunkRequest) -> ASRResult:
        audio = pcm16_to_float(self._buffer.read(request.start_sample, request.end_sample))
        language = self._config.asr.language
        timeout = self._config.session.final_flush_timeout_s
        return await asyncio.wait_for(
            asyncio.to_thread(backend.transcribe, audio, language=language),
            timeout=timeout,
        )

    # -- shutdown ----------------------------------------------------------------
    async def close(self, reason: str = "client_stop") -> None:
        if self._closed:
            return
        self._closed = True
        await self._cancel_interim()

        tail = self._splitter.flush()
        if tail is not None:
            self._buffer.append(tail.samples)
            self._now_sample = tail.end_sample
            await self._advance(tail.end_sample)

        final_event = self._segmenter.flush(self._now_sample)
        requests = self._chunker.observe(
            [final_event] if final_event is not None else [], self._now_sample
        )
        requests.extend(self._chunker.flush(self._now_sample))
        for request in requests:
            await self._decode_final(request)

        self.stats.audio_seconds = self.audio_seconds
        self.stats.speakers = len(self._tagger.clusterer.speaker_ids) if self._tagger else 0
        with contextlib.suppress(Exception):
            await self._emit(
                StoppedEvent(
                    session_id=self.session_id,
                    seq=0,
                    reason=reason,
                    totals=self.stats.as_totals(),
                )
            )

    # -- events ------------------------------------------------------------------
    async def _emit(self, event: EventT) -> EventT:
        event = event.model_copy(update={"seq": self._seq})
        self._seq += 1
        await self._sink.send(event)
        return event

    async def _warn(self, code: str, detail: str = "", *, degraded: bool = False) -> None:
        await self._emit(
            WarningEvent(
                session_id=self.session_id,
                seq=0,
                code=code,
                detail=detail,
                degraded=degraded,
            )
        )


class NullSink:
    """Sink that discards events. Used by the benchmark harness."""

    def __init__(self) -> None:
        self.events: list[BaseModel] = []

    async def send(self, event: BaseModel) -> None:
        self.events.append(event)
