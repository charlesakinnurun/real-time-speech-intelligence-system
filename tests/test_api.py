from __future__ import annotations

import json

import numpy as np
from fastapi.testclient import TestClient
from scripts.make_fixtures import conversation_with_turns, write_wav

from rt_speech.api.app import create_app
from rt_speech.asr.factory import build_backends
from rt_speech.config import AppConfig, load_config


def make_config(tmp_path, **overrides) -> AppConfig:
    config = load_config("test").model_copy(deep=True)
    config.storage.sqlite_path = str(tmp_path / "api.db")
    for dotted, value in overrides.items():
        section, _, field = dotted.partition("__")
        setattr(getattr(config, section), field, value)
    return config


def make_client(config: AppConfig) -> TestClient:
    app = create_app(config, backends=build_backends(config), warmup=False)
    return TestClient(app)


def wav_bytes(tmp_path) -> bytes:
    path = tmp_path / "fixture.wav"
    samples, _ = conversation_with_turns()
    write_wav(path, samples)
    return path.read_bytes()


def upload(client: TestClient, payload: bytes, **params) -> dict:
    query = "&".join(f"{key}={value}" for key, value in params.items())
    response = client.post(
        f"/v1/sessions?{query}" if query else "/v1/sessions",
        content=payload,
        headers={"content-type": "audio/wav"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_upload_transcript_search_delete_roundtrip(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    payload = wav_bytes(tmp_path)

    created = upload(client, payload, title="Demo%20call", session_id="demo")
    assert created["session_id"] == "demo"
    assert created["segment_count"] > 0
    assert len(created["speakers"]) == 2

    # Metadata
    assert client.get("/v1/sessions/demo").json()["title"] == "Demo call"

    # Transcript
    transcript = client.get("/v1/sessions/demo/transcript").json()
    document = transcript["document"]
    assert document["session_id"] == "demo"
    assert document["segments"]
    assert document["segments"][0]["words"]

    text = client.get("/v1/sessions/demo/transcript.txt").text
    assert "SPEAKER_" in text

    # Search
    hits = client.get("/v1/search", params={"q": "quick"}).json()
    assert hits["count"] >= 1
    assert hits["hits"][0]["session_id"] == "demo"
    assert hits["hits"][0]["snippet"]

    # Filtered search
    filtered = client.get("/v1/search", params={"q": "quick", "speaker": "SPEAKER_00"}).json()
    assert all(hit["speaker"] == "SPEAKER_00" for hit in filtered["hits"])

    # Delete
    assert client.delete("/v1/sessions/demo").status_code == 204
    assert client.get("/v1/sessions/demo").status_code == 404
    assert client.get("/v1/search", params={"q": "quick"}).json()["count"] == 0


def test_list_sessions(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    upload(client, wav_bytes(tmp_path), session_id="one")
    response = client.get("/v1/sessions", params={"limit": 10})
    body = response.json()
    assert body["count"] >= 1
    assert body["sessions"][0]["session_id"] == "one"


def test_duplicate_session_id_conflicts(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    payload = wav_bytes(tmp_path)
    upload(client, payload, session_id="dup")
    response = client.post(
        "/v1/sessions?session_id=dup", content=payload, headers={"content-type": "audio/wav"}
    )
    assert response.status_code == 409


def test_empty_body_is_rejected(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    response = client.post("/v1/sessions", content=b"", headers={"content-type": "audio/wav"})
    assert response.status_code == 400


def test_unsupported_content_type_is_rejected(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    response = client.post(
        "/v1/sessions", content=b"not audio", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415


def test_upload_size_limit(tmp_path) -> None:
    client = make_client(make_config(tmp_path, security__max_upload_mb=1))
    response = client.post(
        "/v1/sessions",
        content=b"\x00" * (1024 * 1024 + 8),
        headers={"content-type": "audio/wav"},
    )
    assert response.status_code == 413


def test_invalid_audio_is_a_client_error(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    response = client.post(
        "/v1/sessions", content=b"definitely not a wav", headers={"content-type": "audio/wav"}
    )
    assert response.status_code == 400


def test_search_filters_validation(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    assert client.get("/v1/search", params={"q": ""}).status_code == 422
    assert client.get("/v1/search", params={"q": "x", "start": 5.0, "end": 1.0}).status_code == 400


def test_auth_required_when_keys_configured(tmp_path) -> None:
    client = make_client(make_config(tmp_path, security__api_keys=["secret-key"]))
    payload = wav_bytes(tmp_path)

    assert client.get("/v1/sessions").status_code == 401
    assert client.get("/v1/sessions", headers={"x-api-key": "wrong"}).status_code == 401

    ok = client.post(
        "/v1/sessions",
        content=payload,
        headers={"content-type": "audio/wav", "x-api-key": "secret-key"},
    )
    assert ok.status_code == 201

    bearer = client.get("/v1/sessions", headers={"authorization": "Bearer secret-key"})
    assert bearer.status_code == 200


def test_rate_limit_per_key(tmp_path) -> None:
    config = make_config(tmp_path, security__api_keys=["k"], security__rate_limit_per_minute=2)
    client = make_client(config)
    headers = {"x-api-key": "k"}

    statuses = [client.get("/v1/sessions", headers=headers).status_code for _ in range(3)]
    assert statuses[:2] == [200, 200]
    assert statuses[2] == 429


def test_websocket_session_is_persisted(tmp_path) -> None:
    client = make_client(make_config(tmp_path))
    from tests.conftest import pcm_bytes, silence, tone

    audio = np.concatenate([silence(0.4), tone(1.2, 180.0), silence(0.8)])
    payload = pcm_bytes(audio)

    with client.websocket_connect("/ws/stream?session_id=live") as ws:
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "ready"
        for offset in range(0, len(payload), 640):
            ws.send_bytes(payload[offset : offset + 640])
        ws.send_text(json.dumps({"type": "stop"}))
        for _ in range(300):
            event = json.loads(ws.receive_text())
            if event["type"] == "stopped":
                break

    response = client.get("/v1/sessions/live")
    assert response.status_code == 200
    assert response.json()["segment_count"] >= 1
