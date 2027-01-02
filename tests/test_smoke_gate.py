"""One scripted scenario that ends wrong fails the build. So does a slow voice."""

from pathlib import Path

import pytest

from evals.smoke_gate import SmokeGateError, apply_gate, main

GOOD: dict[str, object] = {"rows": [{"id": "book_happy", "success": True, "reason": "booked"}]}


def test_one_failed_scenario_fails() -> None:
    bad = {"rows": [{"id": "book_happy", "success": False, "reason": "wrong_time"}]}
    with pytest.raises(SmokeGateError, match="book_happy"):
        apply_gate(bad, None)


def test_missing_realtime_does_not_fail_ttfa() -> None:
    apply_gate(GOOD, {"status": "skipped", "n": 0})


def test_realtime_p95_over_cap_fails() -> None:
    with pytest.raises(SmokeGateError):
        apply_gate(GOOD, {"status": "ok", "n": 30, "ttfa_p95_s": 1.5})


def test_every_smoke_scenario_passes_today(tmp_path: Path) -> None:
    assert main(["--artifact", f"{tmp_path}/smoke.json", "--realtime", "/nonexistent"]) == 0
