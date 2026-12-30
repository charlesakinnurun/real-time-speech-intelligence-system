"""Generate deterministic test fixtures.

Synthetic audio is a plumbing fixture, not a speech corpus: it exercises VAD, chunking,
timestamping, and the agreement gate with zero downloads. Accuracy numbers from these
files would be meaningless, and ``BENCHMARKS.md`` does not accept them.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def tone(seconds: float, frequency: float, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    # 20 ms fade in/out avoids click energy that a VAD legitimately reads as an onset.
    envelope = np.ones_like(t)
    fade = int(0.02 * SAMPLE_RATE)
    if fade > 0 and t.size > 2 * fade:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (amplitude * envelope * np.sin(2 * math.pi * frequency * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def two_speaker_conversation() -> np.ndarray:
    samples, _ = conversation_with_turns()
    return samples


def conversation_with_turns() -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """Synthetic two-speaker conversation plus the ground-truth turn list.

    The ground truth is exact because we generate the audio, which is what makes the DER
    harness meaningful on this fixture — and meaningless as a claim about real speech.
    """

    plan: list[tuple[str | None, float, float]] = [
        (None, 0.6, 0.0),
        ("SPEAKER_00", 1.8, 180.0),
        (None, 0.8, 0.0),
        ("SPEAKER_01", 1.5, 240.0),
        (None, 0.7, 0.0),
        ("SPEAKER_00", 2.0, 180.0),
        (None, 1.0, 0.0),
    ]

    parts: list[np.ndarray] = []
    turns: list[tuple[str, float, float]] = []
    cursor = 0.0
    for speaker, seconds, frequency in plan:
        if speaker is None:
            parts.append(silence(seconds))
        else:
            parts.append(tone(seconds, frequency))
            turns.append((speaker, cursor, cursor + seconds))
        cursor += seconds
    return np.concatenate(parts), turns


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(path), samples, SAMPLE_RATE, subtype="PCM_16")
        return
    except ImportError:
        pass
    # stdlib fallback keeps fixture generation dependency-free.
    import wave

    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm16.tobytes())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write synthetic audio fixtures")
    parser.add_argument("--out", default="tests/fixtures/two_speaker_12s.wav")
    args = parser.parse_args(argv)

    samples, turns = conversation_with_turns()
    path = Path(args.out)
    write_wav(path, samples)
    rttm = path.with_suffix(".rttm")
    rttm.write_text(
        "".join(
            f"SPEAKER {path.stem} 1 {start:.3f} {end - start:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
            for speaker, start, end in turns
        ),
        encoding="utf-8",
    )
    print(f"wrote {path} ({samples.size / SAMPLE_RATE:.2f}s) and {rttm.name}")


if __name__ == "__main__":
    main()
