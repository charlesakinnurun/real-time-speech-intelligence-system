from __future__ import annotations

import io

from rt_speech.cli.stream import render


def render_to_string(event: dict) -> str:
    buffer = io.StringIO()
    render(event, stream=buffer)
    return buffer.getvalue()


def test_render_ready_shows_models() -> None:
    output = render_to_string(
        {
            "type": "ready",
            "models": {"interim": "fake:small", "final": "fake:large"},
            "vad_backend": "energy",
        }
    )
    assert "fake:small" in output
    assert "energy" in output


def test_render_partial_uses_carriage_return() -> None:
    output = render_to_string({"type": "partial", "text": "the quick brown"})
    assert output.startswith("\r")
    assert "the quick brown" in output


def test_render_final_includes_timestamps_and_speaker() -> None:
    output = render_to_string(
        {
            "type": "final",
            "segment": {
                "start": 61.5,
                "end": 63.0,
                "text": "we ship on friday",
                "speaker": "SPEAKER_01",
            },
        }
    )
    assert "01:01.50" in output
    assert "01:03.00" in output
    assert "SPEAKER_01" in output
    assert "we ship on friday" in output


def test_render_final_without_speaker_uses_placeholder() -> None:
    output = render_to_string(
        {"type": "final", "segment": {"start": 0.0, "end": 1.0, "text": "hi"}}
    )
    assert "SPEAKER_?" in output


def test_render_stopped_prints_totals() -> None:
    output = render_to_string({"type": "stopped", "totals": {"segments": 3.0}})
    assert "segments=3.0" in output


def test_render_error_goes_to_stderr_only() -> None:
    import sys

    buffer = io.StringIO()
    original = sys.stderr
    sys.stderr = buffer
    try:
        stdout = io.StringIO()
        render({"type": "error", "code": "decode_failed", "message": "boom"}, stream=stdout)
    finally:
        sys.stderr = original
    assert stdout.getvalue() == ""
    assert "decode_failed" in buffer.getvalue()
