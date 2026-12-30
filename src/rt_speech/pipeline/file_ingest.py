"""File-mode ingestion: audio → transcript document.

One function, used by both the CLI and the REST upload endpoint. Keeping a single
implementation is what makes "the API and the script produce the same artifact" true rather
than aspirational — and it is the path the intelligence layer will consume in Phase 4.
"""

from __future__ import annotations

import logging

import numpy as np

from rt_speech.asr.base import ASRBackend
from rt_speech.asr.factory import build_backend
from rt_speech.audio.resample import load_audio, load_audio_bytes
from rt_speech.config import AppConfig
from rt_speech.diarization.aligner import align_words, words_to_segments
from rt_speech.diarization.base import Diarizer, FloatArray
from rt_speech.diarization.offline import WindowedDiarizer
from rt_speech.diarization.pyannote_backend import PyannoteDiarizer
from rt_speech.types import TranscriptDocument, WordTiming

log = logging.getLogger(__name__)


def build_diarizer(config: AppConfig, kind: str = "auto") -> Diarizer:
    if kind == "windowed":
        return WindowedDiarizer(threshold=config.diarization.distance_threshold)
    if kind == "pyannote":
        return PyannoteDiarizer(config.diarization.model, device=config.asr.device)
    if kind == "auto":
        if config.diarization.embedder == "pyannote":
            return PyannoteDiarizer(config.diarization.model, device=config.asr.device)
        return WindowedDiarizer(threshold=config.diarization.distance_threshold)
    raise ValueError(f"unknown diarizer: {kind}")


def ingest_audio(
    audio: FloatArray,
    *,
    session_id: str,
    config: AppConfig,
    diarizer: Diarizer | None = None,
    backend: ASRBackend | None = None,
) -> TranscriptDocument:
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    diarizer = diarizer or build_diarizer(config)
    backend = backend or build_backend(config, interim=False)

    try:
        turns = diarizer.diarize(samples)
    except Exception:
        if isinstance(diarizer, WindowedDiarizer):
            raise
        log.warning("diarizer failed; falling back to the windowed baseline", exc_info=True)
        diarizer = WindowedDiarizer(threshold=config.diarization.distance_threshold)
        turns = diarizer.diarize(samples)

    result = backend.transcribe(samples, language=config.asr.language)
    words = [
        WordTiming(
            text=word.text.strip(),
            start=word.start,
            end=word.end,
            probability=word.probability,
        )
        for word in result.words
        if word.text.strip()
    ]
    aligned = align_words(words, turns, max_gap_s=config.diarization.align_max_gap_ms / 1000.0)

    return TranscriptDocument(
        session_id=session_id,
        segments=words_to_segments(aligned, session_id=session_id),
        turns=turns,
        speaker_ids=sorted({turn.speaker for turn in turns}),
        backend={
            "asr": f"{result.backend}:{result.model}",
            "diarizer": diarizer.name,
        },
        capabilities={
            "word_timestamps": bool(aligned),
            "diarization": bool(turns),
            "overlap_detection": any(turn.overlap for turn in turns),
        },
    )


def ingest_path(path: str, *, session_id: str, config: AppConfig) -> TranscriptDocument:
    pcm = load_audio(path)
    return ingest_audio(pcm.astype(np.float32) / 32768.0, session_id=session_id, config=config)


def ingest_bytes(payload: bytes, *, session_id: str, config: AppConfig) -> TranscriptDocument:
    pcm = load_audio_bytes(payload)
    return ingest_audio(pcm.astype(np.float32) / 32768.0, session_id=session_id, config=config)
