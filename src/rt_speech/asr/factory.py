"""Backend construction from configuration.

One factory so the pipeline never imports a concrete backend, and so swapping in a
different model (or a test double) is a config change rather than a code edit.
"""

from __future__ import annotations

from rt_speech.asr.base import ASRBackend
from rt_speech.asr.fake import FakeASR
from rt_speech.asr.faster_whisper import FasterWhisperBackend
from rt_speech.config import AppConfig
from rt_speech.errors import ConfigError


def build_backend(config: AppConfig, *, interim: bool) -> ASRBackend:
    asr = config.asr
    kind = asr.interim_backend if interim else asr.final_backend
    model = asr.interim_model if interim else asr.final_model

    if kind == "fake":
        return FakeASR(model=model)
    if kind == "faster-whisper":
        return FasterWhisperBackend(
            model,
            device=asr.device,
            compute_type=asr.resolved_compute_type(interim=interim),
            beam_size=1 if interim else asr.beam_size,
        )
    raise ConfigError(f"unknown ASR backend: {kind}")


def build_backends(config: AppConfig) -> tuple[ASRBackend, ASRBackend]:
    """Return ``(interim, final)``. Reuses one instance when both point at the same model."""

    interim = build_backend(config, interim=True)
    final = build_backend(config, interim=False)
    if interim.name == final.name and interim.model == final.model and type(interim) is type(final):
        return interim, interim
    return interim, final
