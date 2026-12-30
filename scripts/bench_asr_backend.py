"""ASR backend benchmark — the script that replaces every assumed RTF in DESIGN.md §2.

It reports what it measures and nothing else:

* real-time factor (decode seconds / audio seconds), p50 and p95
* words-per-second coverage (a proxy for "did this backend actually emit word timings")
* model, device, compute type, and the exact command line used

Run it on the reference hardware before quoting any latency claim in the README::

    python scripts/bench_asr_backend.py --profile gpu --models large-v3 medium --repeats 3

Artifacts land in ``artifacts/`` with a hashable config so `make report` can build
``docs/BENCHMARKS.md`` without a human retyping numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow `python scripts/bench_asr_backend.py` from a clean clone without installation.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rt_speech.asr.base import ASRBackend
from rt_speech.asr.faster_whisper import FasterWhisperBackend
from rt_speech.audio.resample import load_audio
from rt_speech.config import AppConfig, load_config


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def _device_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    try:
        import ctranslate2

        report["ctranslate2"] = ctranslate2.__version__
        report["cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception:
        report["ctranslate2"] = None
        report["cuda_devices"] = 0
    return report


def _build(config: AppConfig, model: str, *, interim: bool = False) -> ASRBackend:
    return FasterWhisperBackend(
        model,
        device=config.asr.device,
        compute_type=config.asr.resolved_compute_type(interim=interim),
        beam_size=1 if interim else config.asr.beam_size,
    )


def _benchmark(backend: ASRBackend, audio: np.ndarray, *, repeats: int) -> dict[str, Any]:
    backend.warmup()
    rtfs: list[float] = []
    decode_seconds: list[float] = []
    word_rates: list[float] = []
    text_chars = 0

    for _ in range(repeats):
        started = time.perf_counter()
        result = backend.transcribe(audio, language=None)
        elapsed = time.perf_counter() - started
        rtfs.append(result.real_time_factor)
        decode_seconds.append(elapsed)
        text_chars = len(result.text)
        duration = result.audio_duration or 1.0
        word_rates.append(len(result.words) / duration)

    return {
        "model": backend.model,
        "backend": backend.name,
        "audio_seconds": round(audio.size / 16_000.0, 3),
        "rtf_p50": round(statistics.median(rtfs), 4),
        "rtf_p95": round(_percentile(rtfs, 95), 4),
        "decode_s_p50": round(statistics.median(decode_seconds), 4),
        "words_per_second_p50": round(statistics.median(word_rates), 3),
        "chars": text_chars,
        "repeats": repeats,
        "supports_word_timestamps": backend.supports_word_timestamps,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ASR backends (RTF, word coverage)")
    parser.add_argument("--profile", default="dev")
    parser.add_argument(
        "--audio", nargs="+", required=True, help="WAV/FLAC files with 10-20 s of speech each"
    )
    parser.add_argument("--models", nargs="+", default=None, help="defaults to the profile models")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="artifacts/asr_bench.json")
    args = parser.parse_args(argv)

    config = load_config(args.profile)
    models = args.models or sorted({config.asr.interim_model, config.asr.final_model})

    audio_clips = []
    for path in args.audio:
        pcm = load_audio(path)
        audio_clips.append((path, (pcm.astype(np.float32) / 32768.0).astype(np.float32)))

    rows: list[dict[str, Any]] = []
    for model in models:
        backend = _build(config, model)
        try:
            for path, audio in audio_clips:
                row = _benchmark(backend, audio, repeats=args.repeats)
                row["file"] = path
                row["model"] = model
                rows.append(row)
                print(
                    f"{model:>16s} {Path(path).name:>24s} "
                    f"rtf_p50={row['rtf_p50']:.4f} rtf_p95={row['rtf_p95']:.4f} "
                    f"wps={row['words_per_second_p50']:.2f}"
                )
        except Exception as exc:
            print(f"[skip] {model}: {exc}", file=sys.stderr)

    if not rows:
        print("no successful runs; nothing written", file=sys.stderr)
        return 1

    payload = {
        "generated_by": " ".join(sys.argv),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": args.profile,
        "device": _device_report(),
        "config_hash": hashlib.sha256(
            json.dumps(config.model_dump(), sort_keys=True, default=str).encode()
        ).hexdigest()[:16],
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
