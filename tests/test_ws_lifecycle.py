"""Session open/close on the audio WebSocket."""

import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from pipeline.event import Event
from pipeline.stages.audio_in import AudioInHandler
from server.app import create_app
from server.config import Settings
from server.transport import MsgType, encode_close
from tests.ws_helpers import SESSION_A, hello_bytes, pcm_message, receive_until_disconnect


def test_session_is_gone_after_close(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as ws:
        ws.send_bytes(hello_bytes())
        ws.send_bytes(encode_close())
    assert SESSION_A not in app.container.sessions
    assert len(app.container.sessions) == 0


def test_second_hello_is_rejected(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as ws:
        ws.send_bytes(hello_bytes())
        ws.send_bytes(hello_bytes(session_id="bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"))
        with pytest.raises(WebSocketDisconnect):
            receive_until_disconnect(ws.receive_bytes)
    assert len(app.container.sessions) == 0


def test_pcm_before_hello_is_rejected(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as ws:
        ws.send_bytes(pcm_message(0, settings))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()
    assert len(app.container.sessions) == 0


def test_max_sessions(settings: Settings) -> None:
    capped = settings.model_copy(update={"ws_max_sessions": 1})
    app = create_app(capped)
    with TestClient(app) as client, client.websocket_connect(capped.ws_path) as first:
        first.send_bytes(hello_bytes())
        with client.websocket_connect(capped.ws_path) as second:
            second.send_bytes(hello_bytes(session_id="bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"))
            with pytest.raises(WebSocketDisconnect):
                receive_until_disconnect(second.receive_bytes)
        first.send_bytes(encode_close())
    assert len(app.container.sessions) == 0


class _CrashingHandler(AudioInHandler):
    async def __call__(self, event: Event) -> None:
        raise RuntimeError("stage bug")


def test_a_crashed_stage_hangs_up_and_frees_the_line(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"ws_max_sessions": 1}))
    app.container.make_audio_handler = _CrashingHandler
    with TestClient(app) as client:
        for _ in range(2):
            with client.websocket_connect(settings.ws_path) as ws:
                ws.send_bytes(hello_bytes())
                ws.send_bytes(pcm_message(0, settings))
                with pytest.raises(WebSocketDisconnect) as closed:
                    receive_until_disconnect(ws.receive_bytes)
                assert closed.value.code == 1011
    assert len(app.container.sessions) == 0


def test_a_failed_start_frees_the_line(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken_start(_self: object) -> None:
        raise RuntimeError("start bug")

    monkeypatch.setattr("pipeline.stages.dialogue.DialogueHandler.start", broken_start)
    app = create_app(settings)
    with (
        TestClient(app) as client,
        pytest.raises(RuntimeError, match="start bug"),
        client.websocket_connect(settings.ws_path) as ws,
    ):
        ws.send_bytes(hello_bytes())
        receive_until_disconnect(ws.receive_bytes)
    assert len(app.container.sessions) == 0


def test_a_live_session_id_cannot_be_taken_over(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as first:
        first.send_bytes(hello_bytes())
        first.receive_bytes()
        with client.websocket_connect(settings.ws_path) as second:
            second.send_bytes(hello_bytes())
            with pytest.raises(WebSocketDisconnect):
                receive_until_disconnect(second.receive_bytes)
        assert SESSION_A in app.container.sessions
        first.send_bytes(encode_close())


def test_a_socket_that_never_says_hello_is_closed(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"ws_hello_timeout_s": 0.05}))
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_bytes()
        assert closed.value.code == 1008


def test_the_greeting_is_captioned(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(settings.ws_path) as ws:
        ws.send_bytes(hello_bytes())
        message = ws.receive_bytes()
        while message[0] != MsgType.INFO:
            message = ws.receive_bytes()
        info = json.loads(message[5:])
        assert info["who"] == "agent"
        assert "Turnwise Clinic" in info["text"]
        ws.send_bytes(encode_close())


def test_client_files_are_served_with_a_policy(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        for path in ("/", "/main.js", "/audio.js", "/capture-worklet.js", "/style.css"):
            response = client.get(path)
            assert response.status_code == 200
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
        assert "javascript" in client.get("/audio.js").headers["content-type"]
