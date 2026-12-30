"""Command-line streaming client.

Sends a WAV file to ``/ws/stream`` the same way a browser would: 20 ms PCM16 frames,
optionally paced to real time. Renders partials in place and finals as timestamped lines.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Callable
from typing import Any, TextIO

import numpy as np

from rt_speech.audio.resample import load_audio

FRAME_BYTES = 640  # 20 ms of 16 kHz PCM16
FRAME_SECONDS = 0.02


def _ts(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes):02d}:{rest:05.2f}"


def render(event: dict[str, Any], *, stream: TextIO = sys.stdout) -> None:
    kind = event.get("type")

    if kind == "ready":
        models = event.get("models", {})
        print(
            f"[ready] interim={models.get('interim')} final={models.get('final')} "
            f"vad={event.get('vad_backend')}",
            file=stream,
        )
    elif kind == "partial":
        line = f"  ~ {event.get('text', '')}"
        print("\r" + line[:160].ljust(80), end="", file=stream, flush=True)
    elif kind == "final":
        segment = event.get("segment", {})
        speaker = segment.get("speaker") or "SPEAKER_?"
        print(
            f"\r[{_ts(segment.get('start', 0.0))} - {_ts(segment.get('end', 0.0))}] "
            f"{speaker}: {segment.get('text', '')}".ljust(80),
            file=stream,
        )
    elif kind == "warning":
        print(f"\n[warning] {event.get('code')}: {event.get('detail')}", file=stream)
    elif kind == "error":
        print(f"\n[error] {event.get('code')}: {event.get('message')}", file=sys.stderr)
    elif kind == "stopped":
        totals = event.get("totals", {})
        print(
            "\n[stopped] " + " ".join(f"{key}={value}" for key, value in totals.items()),
            file=stream,
        )


async def stream_file(
    url: str,
    pcm: np.ndarray,
    *,
    realtime: bool = True,
    timeout_s: float = 120.0,
    renderer: Callable[[dict[str, Any]], None] = render,
) -> dict[str, Any]:
    """Stream PCM to the server and return the final summary (or ``{}`` on timeout)."""

    import websockets

    payload = np.asarray(pcm, dtype="<i2").tobytes()
    summary: dict[str, Any] = {}
    done = asyncio.Event()

    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start"}))

        async def receiver() -> None:
            try:
                async for raw in ws:
                    event = json.loads(raw)
                    renderer(event)
                    if event.get("type") == "stopped":
                        summary.update(event)
                        return
            except Exception as exc:  # server closed the socket (error or shutdown)
                print(f"\n[client] connection closed: {exc}", file=sys.stderr)
            finally:
                done.set()

        task = asyncio.create_task(receiver())
        try:
            for offset in range(0, len(payload), FRAME_BYTES):
                await ws.send(payload[offset : offset + FRAME_BYTES])
                if realtime:
                    await asyncio.sleep(FRAME_SECONDS)
            await ws.send(json.dumps({"type": "stop"}))
            try:
                await asyncio.wait_for(done.wait(), timeout=timeout_s)
            except TimeoutError:
                print("\n[client] timed out waiting for the server to finish", file=sys.stderr)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stream a WAV file to the speech API")
    parser.add_argument("--file", required=True, help="path to a WAV/FLAC file")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/stream")
    parser.add_argument("--fast", action="store_true", help="send as fast as possible")
    args = parser.parse_args(argv)

    pcm = load_audio(args.file)
    asyncio.run(stream_file(args.url, pcm, realtime=not args.fast))


if __name__ == "__main__":
    main()
