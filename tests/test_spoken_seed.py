"""Two evaluation callers may want the same doctor and day. Neither may stop the run."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from evals.spoken.caller import make_plan
from evals.spoken.run import seed_visit
from tools.calendar import list_appointments, migrate, seed_schedule

ZONE = ZoneInfo("America/New_York")


def test_a_second_caller_gets_the_next_free_time(tmp_path: Path) -> None:
    db = tmp_path / "clinic.sqlite"
    today = date(2026, 3, 2)
    migrate(db, ("Dr. Khan",))
    seed_schedule(
        db,
        ("Dr. Khan",),
        today=today,
        zone=ZONE,
        days=60,
        open_hour=9,
        close_hour=17,
        slot_minutes=30,
    )
    first = make_plan("move", 0, today, ("Dr. Khan",))
    second = replace(first, name="Alan Turing", phone="5550100199")
    starts = [seed_visit(plan, db, ZONE)[1] for plan in (first, second)]
    assert [start[11:16] for start in starts] == ["12:00", "12:30"]
    assert len(list_appointments(db)) == 2
