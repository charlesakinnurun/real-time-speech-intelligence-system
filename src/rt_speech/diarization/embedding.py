"""Speaker embedding backends.

``PyannoteEmbedder`` is the production path (gated model, needs a HF token).
``SpectralEmbedder`` is a deterministic, model-free double used by tests and the offline
demo. It is a *band-energy fingerprint*, not a learned speaker representation: it separates
synthetic fixtures reliably and would perform poorly on real conversations. Naming it
``spectral`` rather than ``fake`` is deliberate, because it is a real (if weak) feature
extractor and its behaviour is documented rather than hidden.
"""

from __future__ import annotations

import logging

import numpy as np

from rt_speech.diarization.base import Embedding, FloatArray, l2_normalize
from rt_speech.errors import BackendUnavailableError, ModelLoadError

log = logging.getLogger(__name__)


class SpectralEmbedder:
    """Log-spaced band-energy fingerprint over the speech band."""

    name = "spectral"

    def __init__(self, *, bands: int = 16, fmin: float = 80.0, fmax: float = 4000.0) -> None:
        if bands < 2:
            raise ValueError("bands must be >= 2")
        self._bands = bands
        self.dimension: int | None = bands
        self._edges = np.geomspace(fmin, fmax, bands + 1)

    def warmup(self) -> None:
        return None

    def embed(self, audio: FloatArray) -> Embedding:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size < 256:
            return np.zeros(self._bands, dtype=np.float32)

        window = 512
        hop = 256
        count = 1 + (samples.size - window) // hop
        frames = np.lib.stride_tricks.as_strided(
            samples,
            shape=(count, window),
            strides=(samples.strides[0] * hop, samples.strides[0]),
            writeable=False,
        )
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(window), axis=1)).mean(axis=0)
        freqs = np.fft.rfftfreq(window, d=1.0 / 16_000.0)

        energies = np.zeros(self._bands, dtype=np.float32)
        for index in range(self._bands):
            low, high = self._edges[index], self._edges[index + 1]
            mask = (freqs >= low) & (freqs < high)
            if np.any(mask):
                energies[index] = float(np.log1p(spectrum[mask].mean()))

        # Remove the mean so the vector encodes spectral *shape*, not loudness.
        centred = energies - energies.mean()
        return l2_normalize(centred.astype(np.float32))


class PyannoteEmbedder:
    """pyannote/embedding via ``pyannote.audio.Inference`` (gated)."""

    name = "pyannote"

    def __init__(self, model: str = "pyannote/embedding", *, device: str = "auto") -> None:
        self._model_id = model
        self._device = device
        self._inference: object | None = None
        self.dimension: int | None = None

    def _load(self) -> object:
        if self._inference is not None:
            return self._inference
        try:
            import torch
            from pyannote.audio import Model
            from pyannote.audio.pipelines.speaker_verification import Inference
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise BackendUnavailableError(
                "pyannote.audio and torch are required for the pyannote embedder"
            ) from exc

        device = self._device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = Model.from_pretrained(self._model_id)
        except Exception as exc:  # pragma: no cover - gated model, network dependent
            raise ModelLoadError(
                f"could not load {self._model_id!r}",
                detail=(
                    "accept the model terms on huggingface.co and set HF_TOKEN. "
                    f"underlying error: {exc}"
                ),
            ) from exc

        model.to(torch.device(device))
        self._inference = Inference(model, window="whole")
        log.info(
            "loaded pyannote embedding model", extra={"model": self._model_id, "device": device}
        )
        return self._inference

    def warmup(self) -> None:
        self._load()

    def embed(self, audio: FloatArray) -> Embedding:
        inference = self._load()
        import torch

        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).reshape(1, -1))
        with torch.inference_mode():
            raw = inference({"waveform": waveform, "sample_rate": 16_000})  # type: ignore[operator]
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if self.dimension is None:
            self.dimension = int(vector.size)
        return l2_normalize(vector)


def build_embedder(
    name: str,
    *,
    model: str = "pyannote/embedding",
    device: str = "auto",
) -> SpectralEmbedder | PyannoteEmbedder:
    if name == "spectral":
        return SpectralEmbedder()
    if name == "pyannote":
        return PyannoteEmbedder(model, device=device)
    raise ValueError(f"unknown embedder: {name}")


__all__ = ["PyannoteEmbedder", "SpectralEmbedder", "build_embedder"]
