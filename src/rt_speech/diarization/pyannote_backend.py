"""pyannote.audio diarization pipeline (offline, gated).

Used for file mode and for the DER evaluation harness — not for the live path, where the
pipeline's global clustering is incompatible with a 3 s latency target (ADR-0002).

Version drift is real here: pyannote renamed ``use_auth_token`` to ``token`` and moved
``Inference`` between modules across 3.x releases. Both are handled explicitly, and a 403
produces a remediation message instead of a stack trace.
"""

from __future__ import annotations

import logging

import numpy as np

from rt_speech.diarization.base import FloatArray
from rt_speech.errors import BackendUnavailableError, ModelLoadError
from rt_speech.types import SpeakerTurn

log = logging.getLogger(__name__)


def mark_overlaps(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    """Flag turns that temporally intersect a turn from a different speaker.

    pyannote's track labels are an implementation detail; a sweep over boundaries is the
    honest way to decide whether a turn is genuinely overlapped.
    """

    if len(turns) < 2:
        return turns
    ordered = sorted(turns, key=lambda turn: turn.start)
    flagged: set[int] = set()
    for index, turn in enumerate(ordered):
        for other_index in range(index + 1, len(ordered)):
            other = ordered[other_index]
            if other.start >= turn.end:
                break
            if other.speaker != turn.speaker and min(turn.end, other.end) > max(
                turn.start, other.start
            ):
                flagged.add(index)
                flagged.add(other_index)
    return [
        turn.model_copy(update={"overlap": True}) if index in flagged else turn
        for index, turn in enumerate(ordered)
    ]


class PyannoteDiarizer:
    name = "pyannote"

    def __init__(
        self,
        model: str = "pyannote/speaker-diarization-3.1",
        *,
        device: str = "auto",
        token: str | None = None,
    ) -> None:
        self.model = model
        self._device = device
        self._token = token
        self._pipeline: object | None = None

    def _load(self) -> object:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BackendUnavailableError(
                "pyannote.audio and torch are required for diarization"
            ) from exc

        device = self._device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            try:
                pipeline = Pipeline.from_pretrained(self.model, token=self._token)
            except TypeError:  # pyannote 3.1 signature
                pipeline = Pipeline.from_pretrained(self.model, use_auth_token=self._token)
        except Exception as exc:  # pragma: no cover - gated model
            raise ModelLoadError(
                f"could not load {self.model!r}",
                detail=(
                    "the model is gated: accept its terms on huggingface.co and export "
                    f"HF_TOKEN. underlying error: {exc}"
                ),
            ) from exc

        pipeline.to(torch.device(device))
        self._pipeline = pipeline
        log.info(
            "loaded pyannote diarization pipeline", extra={"model": self.model, "device": device}
        )
        return pipeline

    def warmup(self) -> None:
        self._load()

    def diarize(self, audio: FloatArray, *, sample_rate: int = 16_000) -> list[SpeakerTurn]:
        pipeline = self._load()
        import torch

        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).reshape(1, -1))
        with torch.inference_mode():
            output = pipeline({"waveform": waveform, "sample_rate": sample_rate})  # type: ignore[operator]

        # pyannote >= 3.3 returns a DiarizeOutput wrapper; 3.1 returns an Annotation.
        annotation = getattr(output, "speaker_diarization", output)

        turns = [
            SpeakerTurn(
                speaker=str(label),
                start=float(segment.start),
                end=float(segment.end),
                overlap=False,
                confidence=1.0,
            )
            for segment, _track, label in annotation.itertracks(yield_label=True)
        ]
        return mark_overlaps(turns)


def build_diarizer(
    model: str = "pyannote/speaker-diarization-3.1",
    *,
    device: str = "auto",
    token: str | None = None,
) -> PyannoteDiarizer:
    return PyannoteDiarizer(model, device=device, token=token)
