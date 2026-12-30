"""One-command demo: start the API in-process, stream a fixture over WebSocket, print events.

Default profile is ``test`` (fake ASR + energy VAD) so this runs offline, with no model
downloads, and proves the streaming machinery end to end. Point it at a real recording and
a GPU profile for an actual transcription::

    python scripts/demo.py --profile dev --file path/to/meeting.wav
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
from pathlib import Path

import uvicorn

# Allow `python scripts/demo.py` from a clean clone without an editable install.
_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rt_speech.api.app import create_app
from rt_speech.audio.resample import load_audio
from rt_speech.cli.stream import stream_file
from rt_speech.config import load_config
from rt_speech.logging import configure_logging

DEFAULT_FIXTURE = Path("tests/fixtures/two_speaker_12s.wav")


def _ensure_fixture(path: Path) -> None:
    if path.exists():
        return
    from scripts.make_fixtures import two_speaker_conversation, write_wav

    write_wav(path, two_speaker_conversation())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream a WAV through the live API")
    parser.add_argument("--file", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--profile", default="test")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fast", action="store_true", help="do not pace to real time")
    args = parser.parse_args(argv)

    configure_logging(level="WARNING", json_output=False)
    fixture = Path(args.file)
    if args.profile == "test":
        _ensure_fixture(fixture)

    config = load_config(args.profile)
    application = create_app(config)
    server = uvicorn.Server(
        uvicorn.Config(application, host="127.0.0.1", port=args.port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 30.0
    while not server.started:
        if time.monotonic() > deadline:
            print("[demo] server failed to start", file=sys.stderr)
            return 1
        time.sleep(0.05)

    print(f"[demo] profile={args.profile} file={fixture} url=ws://127.0.0.1:{args.port}/ws/stream")
    try:
        pcm = load_audio(str(fixture))
        asyncio.run(
            stream_file(
                f"ws://127.0.0.1:{args.port}/ws/stream",
                pcm,
                realtime=not args.fast,
                timeout_s=180.0,
            )
        )
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
