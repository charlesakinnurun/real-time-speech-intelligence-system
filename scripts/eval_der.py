"""Diarization error rate harness.

Runs with no GPU and no gated model: ``--synthetic`` generates the two-speaker fixture,
diarizes it with the model-free baseline, and scores it against exact ground truth. Results
from that mode are a **regression baseline for the pipeline**, not a claim about pyannote or
real conversational audio — ``docs/BENCHMARKS.md`` says so explicitly.

    python scripts/eval_der.py --synthetic
    python scripts/eval_der.py --reference ref.rttm --hypothesis hyp.rttm --collar 0.25
    python scripts/eval_der.py --reference ref.rttm --predict-windowed audio.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rt_speech.audio.resample import load_audio
from rt_speech.diarization.offline import WindowedDiarizer
from rt_speech.eval.der import DERResult, Turn, compute_der, read_rttm


def _print_result(name: str, result: DERResult) -> None:
    print(
        f"{name:<22s} DER={result.der * 100:6.2f}%  JER={result.jer * 100:6.2f}%  "
        f"miss={result.miss:6.2f}s  fa={result.false_alarm:6.2f}s  "
        f"confusion={result.confusion:6.2f}s  ref_speech={result.reference_speech:6.2f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute DER/JER from RTTM or audio")
    parser.add_argument("--reference", help="reference RTTM")
    parser.add_argument("--hypothesis", help="hypothesis RTTM")
    parser.add_argument("--predict-windowed", metavar="WAV", help="diarize this WAV first")
    parser.add_argument("--synthetic", action="store_true", help="use the generated fixture")
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--json", help="write results to this path")
    args = parser.parse_args(argv)

    if args.synthetic:
        from scripts.make_fixtures import conversation_with_turns

        samples, truth = conversation_with_turns()
        reference = [Turn(speaker, start, end) for speaker, start, end in truth]
        hypothesis = [
            Turn(turn.speaker, turn.start, turn.end) for turn in WindowedDiarizer().diarize(samples)
        ]
        source = "synthetic fixture"
    else:
        if not args.reference:
            parser.error("--reference is required unless --synthetic is used")
        reference = read_rttm(args.reference)
        if args.predict_windowed:
            pcm = load_audio(args.predict_windowed)
            audio = pcm.astype(np.float32) / 32768.0
            hypothesis = [
                Turn(turn.speaker, turn.start, turn.end)
                for turn in WindowedDiarizer().diarize(audio)
            ]
        elif args.hypothesis:
            hypothesis = read_rttm(args.hypothesis)
        else:
            parser.error("provide --hypothesis or --predict-windowed")
        source = args.reference

    scored = compute_der(reference, hypothesis, collar=args.collar, skip_overlap=False)
    overlap_skipped = compute_der(reference, hypothesis, collar=args.collar, skip_overlap=True)

    print(f"source: {source}  collar={args.collar}s  step=0.01s")
    _print_result("scored (overlap incl.)", scored)
    _print_result("scored (overlap excl.)", overlap_skipped)
    print(
        f"reference turns={len(reference)} hypothesis turns={len(hypothesis)} "
        f"speakers ref={len({t.speaker for t in reference})} "
        f"hyp={len({t.speaker for t in hypothesis})}"
    )

    if args.json:
        payload = {
            "source": str(source),
            "scored": scored.as_dict(),
            "overlap_skipped": overlap_skipped.as_dict(),
            "reference_turns": len(reference),
            "hypothesis_turns": len(hypothesis),
        }
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
