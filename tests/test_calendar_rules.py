"""What the calendar guarantees when calls race, retry, or name the wrong visit."""

from __future__ import annotations

import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tools.calendar import (
    CalendarError,
    CalendarResult,
    appointment_count,
    cancel_visit,
    execute_book,
    find_visits,
    list_appointments,
    migrate,
    move_visit,
    offer_slot,
    purge_before,
    record_handoff,
    same_name,
    seed_schedule,
)

ZONE = ZoneInfo("America/New_York")
ROSTER = ("Dr. Chen", "Dr. Patel")
TEN = "2026-03-10T10:00:00-04:00"
ELEVEN = "2026-03-10T11:00:00-04:00"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "clinic.sqlite"
    migrate(path, ROSTER)
    _seed(path)
    return path


def _seed(path: Path, days: int = 7) -> int:
    return seed_schedule(
        path,
        ROSTER,
        today=date(2026, 3, 9),
        zone=ZONE,
        days=days,
        open_hour=9,
        close_hour=17,
        slot_minutes=30,
    )


def _book(
    path: Path, key: str, *, start: str = TEN, name: str = "Ada Lovelace", phone: str = "5550100123"
) -> CalendarResult:
    offered = offer_slot(path, doctor_id="Dr. Chen", start_iso=start)
    return execute_book(
        path,
        key=key,
        patient_name=name,
        phone=phone,
        doctor_id="Dr. Chen",
        start_iso=start,
        offered_slot_id=offered.slot_id,
        offered_version=offered.version,
        slots_json={},
    )


def test_many_callers_for_one_slot_make_one_booking(db: Path) -> None:
    offered = offer_slot(db, doctor_id="Dr. Chen", start_iso=TEN)

    def book(index: int) -> CalendarResult:
        return execute_book(
            db,
            key=f"call-{index}",
            patient_name=f"Caller {index}",
            phone=f"55501001{index:02d}",
            doctor_id="Dr. Chen",
            start_iso=TEN,
            offered_slot_id=offered.slot_id,
            offered_version=offered.version,
            slots_json={},
        )

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(book, range(32)))
    assert sum(result.ok for result in results) == 1
    assert all(result.conflict and result.openings for result in results if not result.ok)
    assert appointment_count(db) == 1


def test_a_restart_adds_nothing_and_frees_nothing(db: Path) -> None:
    _book(db, "k1")
    assert _seed(db) == 0
    assert offer_slot(db, doctor_id="Dr. Chen", start_iso=TEN).conflict
    # Two more weekdays, two doctors, sixteen half hours.
    assert _seed(db, days=9) == 2 * 2 * 16


def test_a_day_closed_later_keeps_its_booking_and_offers_nothing(db: Path) -> None:
    _book(db, "k1")
    seed_schedule(
        db,
        ROSTER,
        today=date(2026, 3, 9),
        zone=ZONE,
        days=7,
        open_hour=9,
        close_hour=17,
        slot_minutes=30,
        closed=frozenset({"2026-03-10"}),
    )
    assert not offer_slot(db, doctor_id="Dr. Patel", start_iso=TEN).ok
    assert appointment_count(db) == 1


def test_times_already_gone_are_not_offered(db: Path) -> None:
    result = offer_slot(db, doctor_id="Dr. Chen", start_iso=TEN, not_before=ELEVEN)
    assert result.conflict
    assert min(item.start_iso for item in result.openings) == ELEVEN


def test_a_failed_move_changes_nothing(db: Path) -> None:
    first = _book(db, "k1")
    _book(db, "k2", start=ELEVEN, name="Alan Turing", phone="5550100199")
    moved = move_visit(
        db,
        key="k3",
        appointment_id=first.appointment_id,
        doctor_id="Dr. Chen",
        start_iso=ELEVEN,
        offered_slot_id=f"Dr. Chen@{ELEVEN}",
        offered_version=1,
    )
    assert moved.conflict
    assert list_appointments(db)[0]["start_iso"] == TEN
    assert offer_slot(db, doctor_id="Dr. Chen", start_iso=TEN).conflict


def test_cancel_frees_the_time_and_a_retry_is_harmless(db: Path) -> None:
    booked = _book(db, "k1")
    for _ in range(2):
        assert cancel_visit(db, key="k2", appointment_id=booked.appointment_id).ok
    assert offer_slot(db, doctor_id="Dr. Chen", start_iso=TEN).ok
    assert not cancel_visit(db, key="k3", appointment_id=booked.appointment_id).ok


def test_a_visit_needs_the_name_and_the_number(db: Path) -> None:
    _book(db, "k1")

    def count(name: str, phone: str) -> int:
        return len(find_visits(db, patient_name=name, phone=phone, not_before="").visits)

    assert count("Ada Lovelace", "5550100123") == 1
    assert count("ada love lace", "5550100123") == 1
    assert count("Alan Turing", "5550100123") == 0
    assert count("Ada Lovelace", "5550100124") == 0


def test_a_shared_number_finds_only_the_closest_name(db: Path) -> None:
    _book(db, "k1", name="Fatima Hassan")
    _book(db, "k2", start=ELEVEN, name="Ada Lovelace")
    heard = find_visits(db, patient_name="Daddena Hasan", phone="5550100123", not_before="")
    assert [item.start_iso for item in heard.visits] == [TEN]


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ("Ada Lovelace", "ADA LOVE LACE", True),
        ("Jon Smith", "John Smith", True),
        ("Ada Lovelace", "Alan Turing", False),
        ("Maria Garcia", "Mario Rossi", False),
    ],
)
def test_same_name(left: str, right: str, same: bool) -> None:
    assert same_name(left, right) is same


def test_references_cannot_be_guessed_from_one_another(db: Path) -> None:
    first = _book(db, "k1").appointment_id
    second = _book(db, "k2", start=ELEVEN).appointment_id
    assert len(first) == len(second) == 7
    assert first != second


def test_old_records_are_deleted_with_their_people(db: Path) -> None:
    _book(db, "k1")
    _book(db, "k2", start=ELEVEN.replace("-10T", "-12T"), name="Alan Turing", phone="5550100199")
    record_handoff(
        db,
        call_id="c1",
        created_iso="2026-03-10T09:00:00-04:00",
        reason="asked for a person",
        urgent=False,
        patient_name="Ada Lovelace",
        phone="5550100123",
        request="",
    )
    assert purge_before(db, datetime(2026, 3, 11, tzinfo=ZONE).isoformat()) > 0
    assert appointment_count(db) == 1
    left = find_visits(db, patient_name="Alan Turing", phone="5550100199", not_before="")
    assert len(left.visits) == 1


def test_only_the_owner_can_read_the_file(db: Path) -> None:
    assert stat.S_IMODE(db.stat().st_mode) == 0o600


def test_a_path_that_cannot_be_opened_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(CalendarError):
        find_visits(tmp_path, patient_name="Ada", phone="5550100123", not_before="")
