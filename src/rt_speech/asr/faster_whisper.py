"""faster-whisper (CTranslate2) backend — the default (ADR-0001).

Operational notes that matter in production and are easy to get wrong:

* **Models are cached per (name, device, compute_type).** Loading is ~1-3 s and allocates
  VRAM; doing it per request would destroy the latency budget.
* **Decoding is serialised per model instance.** CTranslate2 is thread-safe for inference
  in recent versions, but mixing concurrent calls with different prompt state has produced
  subtle quality regressions in the wild. We serialise and rely on batching for throughput
  (Phase 1 measures single-stream; batching is a follow-up item in ADR-0003).
* **``condition_on_previous_text=False``.** With chunked audio, conditioning makes output
  depend on decode order — which breaks the final-text invariance property we test.
* **``vad_filter=False``.** Our VAD is upstream and owns endpointing; a second VAD inside
  Whisper silently changes timestamps.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_speech.asr.base import ASRResult, Word
from rt_speech.errors import BackendUnavailableError, ModelLoadError

FloatArray = NDArray[np.float32]
log = logging.getLogger(__name__)

_MODELS: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:  # pragma: no cover - ctranslate2 is a hard dependency in prod
        return "cpu"


class FasterWhisperBackend:
    name = "faster-whisper"
    supports_word_timestamps = True

    def __init__(
        self,
        model: str,
        *,
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 5,
        cpu_threads: int = 0,
    ) -> None:
        self.model = model
        self._device = _resolve_device(device)
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._cpu_threads = cpu_threads
        self._key = (model, self._device, compute_type)
        self._lock = _INFERENCE_LOCKS.setdefault(self._key, threading.Lock())

    # -- lifecycle ---------------------------------------------------------------
    def _load(self) -> Any:
        with _MODEL_LOCK:
            cached = _MODELS.get(self._key)
            if cached is not None:
                return cached
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise BackendUnavailableError("faster-whisper is not installed") from exc

            log.info(
                "loading asr model",
                extra={
                    "model": self.model,
                    "device": self._device,
                    "compute_type": self._compute_type,
                },
            )
            try:
                instance = WhisperModel(
                    self.model,
                    device=self._device,
                    compute_type=self._compute_type,
                    cpu_threads=self._cpu_threads,
                )
            except Exception as exc:  # pragma: no cover - model/network dependent
                raise ModelLoadError(
                    f"failed to load whisper model {self.model!r}",
                    detail=f"device={self._device} compute_type={self._compute_type}: {exc}",
                ) from exc
            _MODELS[self._key] = instance
            return instance

    def warmup(self) -> None:
        self._load()
        silence = np.zeros(16_000, dtype=np.float32)
        try:
            self.transcribe(silence)
        except Exception:  # pragma: no cover - warmup must never be fatal
            log.warning("warmup decode failed", exc_info=True)

    # -- inference ---------------------------------------------------------------
    def transcribe(
        self,
        audio: FloatArray,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = True,
    ) -> ASRResult:
        model = self._load()
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        started = time.perf_counter()
        with self._lock:
            segments, info = model.transcribe(
                samples,
                language=language,
                beam_size=self._beam_size,
                word_timestamps=word_timestamps,
                condition_on_previous_text=False,
                vad_filter=False,
                initial_prompt=initial_prompt,
                without_timestamps=False,
            )
            collected = list(segments)  # generator: must be drained inside the lock

        words: list[Word] = []
        text_parts: list[str] = []
        for segment in collected:
            text_parts.append(segment.text.strip())
            for word in getattr(segment, "words", None) or []:
                words.append(
                    Word(
                        start=float(word.start),
                        end=float(word.end),
                        text=word.word,
                        probability=float(getattr(word, "probability", 1.0) or 1.0),
                    )
                )

        return ASRResult(
            text=" ".join(part for part in text_parts if part).strip(),
            words=tuple(words),
            language=getattr(info, "language", None),
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            audio_duration=float(samples.size) / 16_000.0,
            decode_seconds=time.perf_counter() - started,
            model=self.model,
            backend=self.name,
        )


def clear_model_cache() -> None:
    """Test hook: release VRAM between suites."""

    with _MODEL_LOCK:
        _MODELS.clear()
        _INFERENCE_LOCKS.clear()
