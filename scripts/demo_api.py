"""One-command REST smoke test: upload → search → retrieve → delete, over real HTTP.

`TestClient` exercises the ASGI app in-process; this script exercises the socket, the
serialisation, and the actual uvicorn server. They fail differently, so both exist.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import uvicorn

from rt_speech.api.app import create_app
from rt_speech.config import load_config
from rt_speech.logging import configure_logging

FIXTURE = Path("tests/fixtures/two_speaker_12s.wav")


def call(
    method: str, url: str, *, body: bytes | None = None, headers: dict[str, str] | None = None
):
    request = Request(  # noqa: S310 - fixed localhost URL
        url, data=body, method=method, headers=headers or {}
    )
    with urlopen(request, timeout=60) as response:  # noqa: S310 - fixed localhost URL
        payload = response.read()
        if not payload:
            return response.status, None
        try:
            return response.status, json.loads(payload)
        except json.JSONDecodeError:
            return response.status, payload.decode("utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the REST API over HTTP")
    parser.add_argument("--profile", default="test")
    parser.add_argument("--file", default=str(FIXTURE))
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    configure_logging(level="WARNING", json_output=False)
    if not Path(args.file).exists():
        from scripts.make_fixtures import conversation_with_turns, write_wav

        samples, _ = conversation_with_turns()
        write_wav(Path(args.file), samples)

    config = load_config(args.profile)
    config.storage.sqlite_path = "artifacts/smoke_api.db"
    application = create_app(config, warmup=False)
    server = uvicorn.Server(
        uvicorn.Config(application, host="127.0.0.1", port=args.port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline:
            print("[smoke] server failed to start", file=sys.stderr)
            return 1
        time.sleep(0.05)

    base = f"http://127.0.0.1:{args.port}"
    try:
        status, health = call("GET", f"{base}/healthz")
        print(f"[health] {status} {health}")

        payload = Path(args.file).read_bytes()
        status, session = call(
            "POST",
            f"{base}/v1/sessions?title=Smoke%20test&session_id=smoke",
            body=payload,
            headers={"content-type": "audio/wav"},
        )
        print(f"[upload] {status} {session}")
        if status != 201:
            return 1

        status, transcript = call("GET", f"{base}/v1/sessions/smoke/transcript")
        segments = transcript["document"]["segments"] if status == 200 else []
        print(f"[transcript] {status} segments={len(segments)}")

        status, hits = call("GET", f"{base}/v1/search?q=quick&limit=3")
        print(f"[search] {status} hits={hits['count'] if status == 200 else 0}")
        if status == 200 and hits["hits"]:
            print(f"          {hits['hits'][0]['snippet']}")

        status, _ = call("DELETE", f"{base}/v1/sessions/smoke")
        print(f"[delete] {status}")

        try:
            call("GET", f"{base}/v1/sessions/smoke")
            print("[verify] session still present (unexpected)")
            return 1
        except HTTPError as exc:
            print(f"[verify] {exc.code} after delete (expected 404)")
            return 0 if exc.code == 404 else 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
