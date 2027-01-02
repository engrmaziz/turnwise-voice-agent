"""A callback request reaches the front desk, and survives when the webhook does not."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from evals.text_call import TextCall
from server.config import Settings
from tests.support import counter_value
from tools.calendar import list_handoffs
from tools.handoff import HandoffError, post_handoff


class _Desk(HTTPServer):
    status = 200

    def __init__(self) -> None:
        self.bodies: list[dict[str, object]] = []
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/callbacks"


class _Handler(BaseHTTPRequestHandler):
    server: _Desk

    def do_POST(self) -> None:
        length = int(self.headers["content-length"])
        self.server.bodies.append(json.loads(self.rfile.read(length)))
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        del args


@pytest.fixture
def desk() -> Iterator[_Desk]:
    server = _Desk()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


async def _until(condition: object, tries: int = 200) -> None:
    assert callable(condition)
    for _ in range(tries):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


async def test_the_webhook_gets_one_post_once_there_is_a_number(
    desk: _Desk, tmp_path: Path
) -> None:
    call = TextCall(tmp_path / "db.sqlite", settings=Settings(handoff_webhook_url=desk.url))
    await call.run("i want to talk to a person")
    assert desk.bodies == []
    await call.say("five five five zero one zero zero one two three")
    assert desk.bodies == []
    await call.say("yes")
    await _until(lambda: desk.bodies)
    (body,) = desk.bodies
    assert body["phone"] == "5550100123"
    assert body["urgent"] is False
    assert body["reason"] == "asked for a person"
    assert body["phone_confirmed"] is True


async def test_hanging_up_before_the_yes_still_gets_a_callback(desk: _Desk, tmp_path: Path) -> None:
    call = TextCall(tmp_path / "db.sqlite", settings=Settings(handoff_webhook_url=desk.url))
    await call.run("i want to talk to a person", "five five five zero one zero zero one two three")
    await call.dialogue.aclose()
    await _until(lambda: desk.bodies)
    assert desk.bodies[0]["reason"] == "asked for a person, number not confirmed"
    assert desk.bodies[0]["phone_confirmed"] is False


async def test_a_number_nobody_confirmed_is_posted_as_such(desk: _Desk, tmp_path: Path) -> None:
    call = TextCall(tmp_path / "db.sqlite", settings=Settings(handoff_webhook_url=desk.url))
    await call.run("i want to talk to a person", "five five five zero one zero zero one two three")
    await call.run("for paul", "for paul", "for paul")
    await _until(lambda: desk.bodies)
    assert desk.bodies[0]["phone_confirmed"] is False


async def test_an_emergency_is_posted_without_waiting_for_a_number(
    desk: _Desk, tmp_path: Path
) -> None:
    call = TextCall(tmp_path / "db.sqlite", settings=Settings(handoff_webhook_url=desk.url))
    await call.run("i have chest pain")
    await _until(lambda: desk.bodies)
    assert desk.bodies[0]["urgent"] is True


async def test_a_refusing_webhook_keeps_the_row_and_the_call(desk: _Desk, tmp_path: Path) -> None:
    desk.status = 500
    db = tmp_path / "db.sqlite"
    call = TextCall(db, settings=Settings(handoff_webhook_url=desk.url))
    await call.run(
        "i want to talk to a person", "five five five zero one zero zero one two three", "yes"
    )
    await _until(lambda: counter_value(call.metrics.handoff_webhook_errors) == 1.0)
    assert call.ended
    assert len(list_handoffs(db)) == 1


def test_only_web_addresses_are_accepted() -> None:
    with pytest.raises(HandoffError):
        post_handoff("file:///etc/passwd", {}, timeout_s=1.0)
