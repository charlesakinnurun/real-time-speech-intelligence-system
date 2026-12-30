"""File-mode pipeline: audio → transcript → speakers → searchable document.

Delegates to :func:`rt_speech.pipeline.file_ingest.ingest_path`, which is the same code the
HTTP upload endpoint runs. If these two paths ever diverge, the artifact this script writes
stops being evidence about the API.

    python scripts/diarize_file.py --file meeting.wav --profile dev --out artifacts/meeting.json

``--profile test`` runs fully offline (fake ASR + model-free diarizer), which proves the
plumbing while producing speaker labels that are demonstrably wrong on real speech. That
combination is recorded in the document's ``backend`` field.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rt_speech.config import load_config
from rt_speech.eval.der import Turn, write_rttm
from rt_speech.logging import configure_logging
from rt_speech.pipeline.file_ingest import build_diarizer, ingest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe and diarize an audio file")
    parser.add_argument("--file", required=True)
    parser.add_argument("--profile", default="test")
    parser.add_argument("--out", default="artifacts/transcript.json")
    parser.add_argument("--rttm", default=None, help="optional hypothesis RTTM output")
    parser.add_argument("--diarizer", choices=["auto", "windowed", "pyannote"], default="auto")
    args = parser.parse_args(argv)

    configure_logging()
    config = load_config(args.profile)
    session_id = Path(args.file).stem

    # Fail fast on a broken gated diarizer, but fall back inside ingest_path with a warning.
    build_diarizer(config, args.diarizer)
    document = ingest_path(args.file, session_id=session_id, config=config)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"wrote {out}: {len(document.segments)} segments, "
        f"{sum(len(segment.words) for segment in document.segments)} words, "
        f"{len(document.speaker_ids)} speakers ({document.backend.get('diarizer')})"
    )

    if args.rttm:
        rttm_path = Path(args.rttm)
        rttm_path.parent.mkdir(parents=True, exist_ok=True)
        write_rttm(
            [Turn(turn.speaker, turn.start, turn.end) for turn in document.turns],
            rttm_path,
            uri=session_id,
        )
        print(f"wrote {rttm_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
