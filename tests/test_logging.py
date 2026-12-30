from __future__ import annotations

import json
import logging

from rt_speech.logging import JsonFormatter, Stopwatch, bind_context, current_context, reset_context


def make_record(message: str = "hello %s", args: tuple = ("world",)) -> logging.LogRecord:
    return logging.LogRecord("rt_speech.test", logging.INFO, __file__, 12, message, args, None)


def test_json_formatter_emits_one_line_with_context() -> None:
    token = bind_context(session_id="sess-1", segment_id="seg_00001")
    try:
        payload = json.loads(JsonFormatter().format(make_record()))
    finally:
        reset_context(token)

    assert payload["level"] == "INFO"
    assert payload["msg"] == "hello world"
    assert payload["session_id"] == "sess-1"
    assert payload["segment_id"] == "seg_00001"
    assert "\n" not in json.dumps(payload)


def test_context_is_scoped_and_restored() -> None:
    assert current_context() == {}
    token = bind_context(session_id="a")
    assert current_context()["session_id"] == "a"
    reset_context(token)
    assert current_context() == {}


def test_extra_fields_are_serialised() -> None:
    record = make_record()
    record.rtf = 0.123  # type: ignore[attr-defined]
    payload = json.loads(JsonFormatter().format(record))
    assert payload["rtf"] == 0.123


def test_formatter_includes_exception_text() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            "rt_speech.test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    payload = json.loads(JsonFormatter().format(record))
    assert "RuntimeError: boom" in payload["exc"]


def test_stopwatch_measures_and_resets() -> None:
    watch = Stopwatch()
    elapsed = watch.reset()
    assert elapsed >= 0.0
    assert watch.elapsed >= 0.0
