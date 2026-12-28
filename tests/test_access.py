"""Who gets in, and what the server says about itself before anyone does."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import structlog
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from starlette.websockets import WebSocketDisconnect

from server.access import OpenAccessError, bearer_matches, check_bind, origin_allowed
from server.app import ModelsMissingError, create_app
from server.config import Settings
from server.log_setup import configure_logging
from server.maintenance import prepare_calendar
from server.pii import PiiRedactor
from server.transport import AudioHello, encode_close
from tests.ws_helpers import hello_bytes, receive_until_disconnect
from tools.calendar import list_appointments, offer_slot


def _close_code(settings: Settings, *, token: str = "", origin: str | None = None) -> int:
    headers = {"origin": origin} if origin is not None else {}
    app = create_app(settings)
    with TestClient(app) as client, pytest.raises(WebSocketDisconnect) as closed:  # noqa: SIM117
        with client.websocket_connect(settings.ws_path, headers=headers) as ws:
            ws.send_bytes(hello_bytes(token=token))
            ws.send_bytes(encode_close())
            receive_until_disconnect(ws.receive_bytes)
    assert len(app.container.sessions) == 0
    return closed.value.code


@pytest.fixture
def guarded(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"access_token": SecretStr("open-sesame"), "metrics_token": SecretStr("scrape")}
    )


def test_a_call_needs_the_right_token(guarded: Settings) -> None:
    assert _close_code(guarded, token="open-sesame") == 1000
    assert _close_code(guarded, token="open-sesam") == 1008
    assert _close_code(guarded) == 1008


def test_another_site_cannot_open_a_call(settings: Settings) -> None:
    assert _close_code(settings, origin="https://evil.example") == 1008
    assert _close_code(settings, origin="http://testserver") == 1000
    listed = settings.model_copy(update={"allowed_origins": "https://clinic.example"})
    assert _close_code(listed, origin="https://clinic.example") == 1000


@pytest.mark.parametrize(
    ("origin", "host", "allowed"),
    [
        (None, "clinic.example", True),
        ("https://clinic.example", "clinic.example", True),
        ("https://clinic.example:8443", "clinic.example", False),
        ("https://clinic.example.evil.example", "clinic.example", False),
        ("null", "clinic.example", False),
        ("https://clinic.example", None, False),
    ],
)
def test_origin_is_compared_whole(origin: str | None, host: str | None, allowed: bool) -> None:
    assert origin_allowed(origin, host, frozenset()) is allowed


def test_metrics_need_the_bearer_token(guarded: Settings) -> None:
    with TestClient(create_app(guarded)) as client:
        assert client.get("/metrics").status_code == 401
        wrong = client.get("/metrics", headers={"Authorization": "Bearer open-sesame"})
        assert wrong.status_code == 401
        right = client.get("/metrics", headers={"Authorization": "Bearer scrape"})
        assert right.status_code == 200
    assert not bearer_matches(SecretStr("scrape"), "Basic scrape")


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.0.5", "clinic.example"])
def test_the_network_needs_a_token(host: str) -> None:
    with pytest.raises(OpenAccessError):
        check_bind(Settings(http_host=host))
    check_bind(Settings(http_host=host, access_token=SecretStr("t")))
    check_bind(Settings(http_host=host, allow_open_access=True))


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_this_machine_does_not(host: str) -> None:
    check_bind(Settings(http_host=host))


def test_a_blank_token_is_no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TURNWISE_ACCESS_TOKEN", " ")
    assert Settings().access_token is None


@pytest.mark.parametrize("session_id", ["a b", "a\nb", "x" * 65, "Ada<script>"])
def test_a_session_id_carries_no_free_text(session_id: str) -> None:
    with pytest.raises(ValidationError):
        AudioHello(
            session_id=session_id, sample_rate_hz=16000, frame_samples=320, aec=True, ns=True
        )


def test_a_token_stays_out_of_printed_messages() -> None:
    hello = AudioHello(
        session_id="s", sample_rate_hz=16000, frame_samples=320, aec=True, ns=True, token="secret"
    )
    assert "secret" not in repr(hello)


def test_ready_names_what_is_missing(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        answer = client.get("/ready")
        assert client.get("/health").status_code == 200
    assert answer.status_code == 503
    assert answer.json()["problems"] == [
        "speech detection is not loaded",
        "speech recognition is not loaded",
        "voice is not loaded",
    ]


def test_required_models_stop_the_start(settings: Settings) -> None:
    with pytest.raises(ModelsMissingError, match="download_models"):
        create_app(settings.model_copy(update={"require_models": True}))


def test_startup_opens_the_schedule_and_survives_a_broken_calendar(
    settings: Settings, tmp_path: Path
) -> None:
    with TestClient(create_app(settings)) as client:
        assert "calendar does not answer" not in client.get("/ready").json()["problems"]
    assert list_appointments(Path(settings.calendar_db_path)) == []
    broken = settings.model_copy(update={"calendar_db_path": str(tmp_path)})
    with TestClient(create_app(broken)) as client:
        assert "calendar does not answer" in client.get("/ready").json()["problems"]


def test_the_schedule_moves_forward_with_the_days(settings: Settings) -> None:
    zone = ZoneInfo(settings.clinic_timezone)
    path = Path(settings.calendar_db_path)
    monday = datetime(2026, 3, 9, 8, 0, tzinfo=zone)
    ahead = monday + timedelta(days=settings.clinic_schedule_days, hours=2)
    prepare_calendar(settings, monday)
    assert not offer_slot(path, doctor_id="", start_iso=ahead.isoformat()).ok
    prepare_calendar(settings, monday + timedelta(days=1))
    assert offer_slot(path, doctor_id="", start_iso=ahead.isoformat()).ok


@pytest.fixture
def json_log(settings: Settings) -> Iterator[io.StringIO]:
    stream = io.StringIO()
    configure_logging(
        settings.model_copy(update={"log_json": True, "log_level": "INFO"}), PiiRedactor(settings)
    )
    root = logging.getLogger()
    kept = root.handlers[:]
    root.handlers = [logging.StreamHandler(stream)]
    yield stream
    root.handlers = kept
    structlog.reset_defaults()


def test_a_json_log_keeps_the_traceback_and_not_the_values(json_log: io.StringIO) -> None:
    caller_said = "five five five zero one zero"
    try:
        raise RuntimeError("stage bug")
    except RuntimeError:
        structlog.get_logger("t").exception("stage_failed", phone=caller_said)
    line = json.loads(json_log.getvalue())
    assert "RuntimeError: stage bug" in line["exception"]
    assert caller_said not in json_log.getvalue()
