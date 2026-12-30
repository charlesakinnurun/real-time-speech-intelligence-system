"""Voice activity detection and endpointing.

Two layers, deliberately separated:

1. **A probability model** (Silero v5 ONNX, or an energy fallback) that scores 32 ms
   frames. Swappable, and the fallback keeps CI and laptops model-free.
2. **A hysteresis state machine** that turns probabilities into speech start/end events
   with minimum durations. This is where product behaviour lives: ``min_silence_ms`` *is*
   the endpointing latency in the budget, and ``min_speech_ms`` is what stops a door slam
   from opening a segment (and billing an LM call).

The state machine removes the two failure modes that plague naive thresholding:
mid-word dropouts (hysteresis) and clipped first phonemes (pre-roll padding).
"""

from __future__ import annotations

import logging
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from rt_speech.errors import ModelLoadError

FloatArray = NDArray[np.float32]
log = logging.getLogger(__name__)

SILERO_FRAME_SAMPLES = 512  # fixed by the v5 ONNX export at 16 kHz
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
_CACHE = Path(os.environ.get("RTSP_CACHE_DIR", Path.home() / ".cache" / "rt_speech"))


class VADModel(Protocol):
    frame_samples: int

    def probabilities(self, chunk: FloatArray) -> FloatArray: ...

    def reset(self) -> None: ...


class EnergyVAD:
    """Deterministic RMS-based VAD with an adaptive noise floor.

    Not a substitute for Silero on real audio — it exists so that unit tests, CI, and
    offline development never require a model download. It is honest about that: the
    backend name is reported in every ``ready`` event.
    """

    frame_samples = SILERO_FRAME_SAMPLES

    def __init__(self, *, threshold_dbfs: float = -35.0, floor_adaptation: float = 0.995) -> None:
        self._threshold = threshold_dbfs
        self._adaptation = floor_adaptation
        self._floor = threshold_dbfs
        self.reset()

    def reset(self) -> None:
        self._floor = self._threshold

    def probabilities(self, chunk: FloatArray) -> FloatArray:
        probs = np.empty(0, dtype=np.float32)
        for offset in range(0, chunk.size - self.frame_samples + 1, self.frame_samples):
            frame = chunk[offset : offset + self.frame_samples]
            rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-9)
            dbfs = 20.0 * math.log10(rms)
            # Fast attack downward, slow release upward: tracks quiet rooms, ignores speech.
            if dbfs < self._floor:
                self._floor = self._adaptation * self._floor + (1 - self._adaptation) * dbfs
            threshold = max(self._threshold, self._floor + 8.0)
            prob = 1.0 / (1.0 + math.exp(-(dbfs - threshold) / 2.0))
            probs = np.append(probs, np.float32(prob))
        return probs


class SileroVAD:
    """Silero v5 ONNX wrapper. Lazily loads, caches the 2 MB model on disk."""

    frame_samples = SILERO_FRAME_SAMPLES

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._model_path = Path(model_path) if model_path else _CACHE / "silero_vad.onnx"
        self._session: object | None = None
        self._state: NDArray[np.float32] | None = None

    def _ensure_model(self) -> None:
        if self._model_path.exists():
            return
        self._model_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading silero vad model", extra={"path": str(self._model_path)})
        try:
            urllib.request.urlretrieve(SILERO_URL, self._model_path)
        except Exception as exc:  # pragma: no cover - network dependent
            raise ModelLoadError(
                "could not download the Silero VAD model",
                detail=f"place silero_vad.onnx at {self._model_path} or set vad.model_path: {exc}",
            ) from exc

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        self._ensure_model()
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - dependency present in prod image
            raise ModelLoadError("onnxruntime is required for the silero VAD backend") from exc
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self._model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def probabilities(self, chunk: FloatArray) -> FloatArray:
        self._ensure_session()
        assert self._session is not None
        probs = np.empty(0, dtype=np.float32)
        for offset in range(0, chunk.size - self.frame_samples + 1, self.frame_samples):
            frame = chunk[offset : offset + self.frame_samples].reshape(1, -1)
            out, state = self._session.run(  # type: ignore[attr-defined]
                None,
                {"input": frame, "state": self._state, "sr": np.array(16_000, dtype=np.int64)},
            )
            self._state = state
            probs = np.append(probs, np.float32(np.asarray(out).reshape(-1)[0]))
        return probs


@dataclass(frozen=True, slots=True)
class VADEvent:
    kind: Literal["start", "end"]
    sample: int  # absolute sample index (padded)
    frame: int  # VAD frame index that caused the transition


class Segmenter:
    """Probability → speech segment state machine with hysteresis and duration rules."""

    def __init__(
        self,
        *,
        sample_rate: int,
        frame_samples: int,
        start_threshold: float,
        end_threshold: float,
        min_speech_ms: int,
        min_silence_ms: int,
        pad_ms: int,
    ) -> None:
        if not 0.0 <= end_threshold <= start_threshold <= 1.0:
            raise ValueError("require 0 <= end_threshold <= start_threshold <= 1")
        self._sr = sample_rate
        self._frame_samples = frame_samples
        self._frame_ms = frame_samples * 1000.0 / sample_rate
        self._start_threshold = start_threshold
        self._end_threshold = end_threshold
        self._min_speech_frames = max(1, math.ceil(min_speech_ms / self._frame_ms))
        self._min_silence_frames = max(1, math.ceil(min_silence_ms / self._frame_ms))
        self._pad_samples = round(pad_ms * sample_rate / 1000)
        self._state: Literal["idle", "pending", "speech"] = "idle"
        self._run_start_frame = 0
        self._run_len = 0
        self._speech_start_sample = 0
        self._last_speech_frame = 0
        self._low_run = 0
        self._last_event: VADEvent | None = None

    @property
    def in_speech(self) -> bool:
        return self._state == "speech"

    @property
    def speech_start_sample(self) -> int | None:
        return self._speech_start_sample if self._state == "speech" else None

    def push(self, prob: float, frame: int) -> VADEvent | None:
        if self._state == "idle":
            if prob >= self._start_threshold:
                self._state = "pending"
                self._run_start_frame = frame
                self._run_len = 1
                self._last_speech_frame = frame
            return None

        if self._state == "pending":
            if prob >= self._end_threshold:
                self._run_len += 1
                self._last_speech_frame = frame
                if self._run_len >= self._min_speech_frames:
                    start = max(0, self._run_start_frame * self._frame_samples - self._pad_samples)
                    self._state = "speech"
                    self._speech_start_sample = start
                    self._low_run = 0
                    return self._emit("start", start, frame)
            else:
                self._state = "idle"
                self._run_len = 0
            return None

        # state == "speech"
        if prob >= self._end_threshold:
            self._last_speech_frame = frame
            self._low_run = 0
            return None

        self._low_run += 1
        if self._low_run >= self._min_silence_frames:
            end_frame = self._last_speech_frame + 1
            end = end_frame * self._frame_samples + self._pad_samples
            self._state = "idle"
            self._run_len = 0
            self._low_run = 0
            return self._emit("end", end, frame)
        return None

    def flush(self, at_sample: int) -> VADEvent | None:
        """Force-close an open segment (client disconnect, end of file)."""

        if self._state != "speech":
            self._state = "idle"
            return None
        end = max(at_sample, self._speech_start_sample + 1)
        self._state = "idle"
        self._low_run = 0
        return self._emit("end", end, 0)

    def _emit(self, kind: Literal["start", "end"], sample: int, frame: int) -> VADEvent:
        event = VADEvent(kind=kind, sample=sample, frame=frame)
        self._last_event = event
        return event


def build_vad_model(
    backend: str,
    *,
    model_path: str | None = None,
    energy_threshold_dbfs: float = -35.0,
) -> VADModel:
    if backend == "silero":
        return SileroVAD(model_path)
    if backend == "energy":
        return EnergyVAD(threshold_dbfs=energy_threshold_dbfs)
    raise ValueError(f"unknown VAD backend: {backend}")
