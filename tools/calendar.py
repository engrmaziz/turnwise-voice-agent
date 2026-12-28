"""SQLite calendar. Writes use BEGIN IMMEDIATE and an idempotency key."""

from __future__ import annotations

import contextlib
import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from nlp.phonetic import phonetic_score

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# No 0/O or 1/I: a reference may be read out over the phone.
_ID_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
# Two transcriptions of one name ("Lovelace", "Love Lace") score well above this.
_SAME_NAME = 0.82
# With the whole number right, a noisy "Fatima Hassan" ("Daddena Hasan", 0.78) is
# still her. Two unrelated names score under 0.70.
_LIKELY_NAME = 0.72


class CalendarError(Exception):
    """Typed calendar failure. Disk full and schema errors use this class."""


@dataclass(frozen=True, slots=True)
class Visit:
    """One booked appointment, as much of it as a caller may hear."""

    id: str
    doctor_id: str
    start_iso: str


@dataclass(frozen=True, slots=True)
class Opening:
    """One free slot."""

    doctor_id: str
    start_iso: str


@dataclass(frozen=True, slots=True)
class CalendarResult:
    ok: bool
    appointment_id: str = ""
    slot_id: str = ""
    version: int = 0
    doctor_id: str = ""
    start_iso: str = ""
    conflict: bool = False
    alternatives: tuple[str, ...] = ()
    openings: tuple[Opening, ...] = ()
    visits: tuple[Visit, ...] = ()
    error: str = ""


def migrate(path: Path, roster: tuple[str, ...]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CalendarError("open failed") from exc
    with _connection(path, "migrate failed") as conn:
        # WAL lets a caller read openings while another call commits a booking.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        for name in roster:
            conn.execute("INSERT OR IGNORE INTO doctors(id, name) VALUES (?, ?)", (name, name))
        conn.commit()
    with contextlib.suppress(OSError):
        # Names and phone numbers: the owner's account only.
        path.chmod(0o600)


def seed_slot(
    path: Path, *, doctor_id: str, start_iso: str, slot_id: str, version: int = 1
) -> None:
    with _connection(path, "seed failed") as conn:
        conn.execute(
            "INSERT OR REPLACE INTO slots(id, doctor_id, start_iso, version, taken) "
            "VALUES (?, ?, ?, ?, 0)",
            (slot_id, doctor_id, start_iso, version),
        )
        conn.commit()


def seed_schedule(
    path: Path,
    roster: tuple[str, ...],
    *,
    today: date,
    zone: ZoneInfo,
    days: int,
    open_hour: int,
    close_hour: int,
    slot_minutes: int,
    closed: frozenset[str] = frozenset(),
) -> int:
    """Open weekday slots for every doctor up to ``days`` ahead. Returns rows added.

    Existing rows are left alone, so a restart neither frees a taken slot nor
    duplicates one. Free slots on a ``closed`` ISO date are taken back.
    """
    rows: list[tuple[str, str, str]] = []
    for ahead in range(days):
        day = today + timedelta(days=ahead)
        if day.weekday() >= 5 or day.isoformat() in closed:
            continue
        start = datetime.combine(day, time(open_hour), tzinfo=zone)
        end = datetime.combine(day, time(close_hour), tzinfo=zone)
        while start < end:
            iso = start.isoformat()
            rows.extend((f"{name}@{iso}", name, iso) for name in roster)
            start += timedelta(minutes=slot_minutes)
    with _connection(path, "seed failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        before = conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO slots(id, doctor_id, start_iso) VALUES (?, ?, ?)", rows
        )
        added = conn.total_changes - before
        conn.executemany(
            "DELETE FROM slots WHERE start_iso LIKE ? AND taken = 0",
            [(f"{day}T%",) for day in closed],
        )
        conn.commit()
    return added


def bump_version(path: Path, slot_id: str) -> int:
    with _connection(path, "bump failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT version FROM slots WHERE id = ?", (slot_id,)).fetchone()
        if row is None:
            raise CalendarError("missing slot")
        version = int(row[0]) + 1
        conn.execute("UPDATE slots SET version = ? WHERE id = ?", (version, slot_id))
        conn.commit()
        return version


def offer_slot(
    path: Path, *, doctor_id: str, start_iso: str, not_before: str = ""
) -> CalendarResult:
    """Read-only offer. An empty ``doctor_id`` accepts any doctor who is free then."""
    with _connection(path, "offer failed") as conn:
        row = conn.execute(
            "SELECT id, version, doctor_id FROM slots WHERE (doctor_id = ? OR ? = '') "
            "AND start_iso = ? AND start_iso >= ? AND taken = 0 ORDER BY doctor_id LIMIT 1",
            (doctor_id, doctor_id, start_iso, not_before),
        ).fetchone()
        if row is None:
            return _conflict(conn, doctor_id, start_iso, not_before)
        return CalendarResult(
            ok=True,
            slot_id=str(row[0]),
            version=int(row[1]),
            doctor_id=str(row[2]),
            start_iso=start_iso,
        )


def execute_book(
    path: Path,
    *,
    key: str,
    patient_name: str,
    phone: str,
    doctor_id: str,
    start_iso: str,
    offered_slot_id: str,
    offered_version: int,
    slots_json: dict[str, str],
) -> CalendarResult:
    """Insert one appointment. A second call with the same key returns the first row."""
    with _connection(path, "write failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        done = _already_done(conn, key)
        if done is not None:
            return done
        if not _take_slot(conn, offered_slot_id, offered_version):
            return _conflict(conn, doctor_id, start_iso, "")
        patient_id = _upsert_patient(conn, patient_name, phone)
        appt_id = _new_id(conn, "appointments", "A")
        conn.execute(
            "INSERT INTO appointments(id, patient_id, doctor_id, start_iso, status, slots_json) "
            "VALUES (?, ?, ?, ?, 'booked', ?)",
            (appt_id, patient_id, doctor_id, start_iso, json.dumps(slots_json)),
        )
        return _finish(conn, key, appt_id)


def find_visits(path: Path, *, patient_name: str, phone: str, not_before: str) -> CalendarResult:
    """Upcoming visits for a caller who gave the right name and number together.

    The number must match exactly. The name may differ in spelling, because the
    recognizer does not write the same name the same way twice. When a household
    shares a number, only the closest name counts.
    """
    with _connection(path, "read failed") as conn:
        rows = conn.execute(
            "SELECT a.id, a.doctor_id, a.start_iso, p.name FROM appointments a "
            "JOIN patients p ON p.id = a.patient_id "
            "WHERE p.phone = ? AND a.status = 'booked' AND a.start_iso >= ? ORDER BY a.start_iso",
            (phone, not_before),
        ).fetchall()
    likeness = {name: _likeness(patient_name, name) for name in {str(row[3]) for row in rows}}
    closest = max(likeness, key=lambda name: likeness[name], default="")
    if likeness.get(closest, 0.0) < _LIKELY_NAME:
        return CalendarResult(ok=True)
    visits = tuple(
        Visit(id=str(row[0]), doctor_id=str(row[1]), start_iso=str(row[2]))
        for row in rows
        if same_name(closest, str(row[3]))
    )
    return CalendarResult(ok=True, visits=visits)


def cancel_visit(path: Path, *, key: str, appointment_id: str) -> CalendarResult:
    """Cancel one visit and free its slot."""
    with _connection(path, "write failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        done = _already_done(conn, key)
        if done is not None:
            return done
        visit = _booked(conn, appointment_id)
        if visit is None:
            return CalendarResult(ok=False, error="missing")
        conn.execute("UPDATE appointments SET status = 'cancelled' WHERE id = ?", (appointment_id,))
        _free_slot(conn, visit)
        return _finish(conn, key, appointment_id)


def move_visit(
    path: Path,
    *,
    key: str,
    appointment_id: str,
    doctor_id: str,
    start_iso: str,
    offered_slot_id: str,
    offered_version: int,
) -> CalendarResult:
    """Take the new slot and free the old one in one transaction, or do neither."""
    with _connection(path, "write failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        done = _already_done(conn, key)
        if done is not None:
            return done
        visit = _booked(conn, appointment_id)
        if visit is None:
            return CalendarResult(ok=False, error="missing")
        if not _take_slot(conn, offered_slot_id, offered_version):
            return _conflict(conn, doctor_id, start_iso, "")
        _free_slot(conn, visit)
        conn.execute(
            "UPDATE appointments SET doctor_id = ?, start_iso = ? WHERE id = ?",
            (doctor_id, start_iso, appointment_id),
        )
        return _finish(conn, key, appointment_id)


def record_handoff(
    path: Path,
    *,
    call_id: str,
    created_iso: str,
    reason: str,
    urgent: bool,
    patient_name: str,
    phone: str,
    request: str,
) -> None:
    """One open row per call for the front desk. A later detail updates the same row."""
    with _connection(path, "handoff failed") as conn:
        conn.execute(
            "INSERT INTO handoffs(call_id, created_iso, reason, urgent, patient_name, phone, "
            "request) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(call_id) DO UPDATE SET "
            "reason = excluded.reason, urgent = max(urgent, excluded.urgent), "
            "patient_name = excluded.patient_name, "
            "phone = excluded.phone, request = excluded.request",
            (call_id, created_iso, reason, int(urgent), patient_name, phone, request),
        )
        conn.commit()


def list_handoffs(path: Path) -> list[dict[str, str]]:
    columns = (
        "call_id",
        "created_iso",
        "reason",
        "urgent",
        "patient_name",
        "phone",
        "request",
        "status",
    )
    with _connection(path, "read failed") as conn:
        rows = conn.execute(
            f"SELECT {', '.join(columns)} FROM handoffs ORDER BY created_iso"
        ).fetchall()
    return [{key: str(value) for key, value in zip(columns, row, strict=True)} for row in rows]


def list_appointments(path: Path) -> list[dict[str, str]]:
    """Return every appointment row. Used by the eval DB judge, not by the FSM."""
    with _connection(path, "read failed") as conn:
        rows = conn.execute(
            "SELECT id, doctor_id, start_iso, status, slots_json FROM appointments ORDER BY rowid"
        ).fetchall()
    return [_row(row) for row in rows]


def appointment_count(path: Path) -> int:
    with _connection(path, "read failed") as conn:
        row = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()
        return int(row[0]) if row else 0


def load_appointment(path: Path, appointment_id: str) -> dict[str, str]:
    with _connection(path, "read failed") as conn:
        row = conn.execute(
            "SELECT id, doctor_id, start_iso, status, slots_json FROM appointments WHERE id = ?",
            (appointment_id,),
        ).fetchone()
    if row is None:
        raise CalendarError("missing appointment")
    return _row(row)


def purge_before(path: Path, cutoff_iso: str) -> int:
    """Delete visits, handoffs, and patients that ended before ``cutoff_iso``."""
    with _connection(path, "purge failed") as conn:
        conn.execute("BEGIN IMMEDIATE")
        before = conn.total_changes
        conn.execute(
            "DELETE FROM idempotency WHERE appointment_id IN "
            "(SELECT id FROM appointments WHERE start_iso < ?)",
            (cutoff_iso,),
        )
        conn.execute("DELETE FROM appointments WHERE start_iso < ?", (cutoff_iso,))
        conn.execute("DELETE FROM handoffs WHERE created_iso < ?", (cutoff_iso,))
        conn.execute("DELETE FROM patients WHERE id NOT IN (SELECT patient_id FROM appointments)")
        conn.execute("DELETE FROM slots WHERE start_iso < ? AND taken = 0", (cutoff_iso,))
        removed = conn.total_changes - before
        conn.commit()
    return removed


def same_name(left: str, right: str) -> bool:
    return _likeness(left, right) >= _SAME_NAME


def _likeness(left: str, right: str) -> float:
    a, b = "".join(left.lower().split()), "".join(right.lower().split())
    return 1.0 if a == b else phonetic_score(a, b)


@contextmanager
def _connection(path: Path, failure: str) -> Iterator[sqlite3.Connection]:
    """Open, hand out, and always close. Anything not committed is rolled back."""
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
    except sqlite3.Error as exc:
        raise CalendarError("open failed") from exc
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
    except sqlite3.Error as exc:
        raise CalendarError(failure) from exc
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.rollback()
        conn.close()


def _row(row: tuple[object, ...]) -> dict[str, str]:
    keys = ("id", "doctor_id", "start_iso", "status", "slots_json")
    return {key: str(value) for key, value in zip(keys, row, strict=True)}


def _already_done(conn: sqlite3.Connection, key: str) -> CalendarResult | None:
    existing = conn.execute(
        "SELECT appointment_id FROM idempotency WHERE key = ?", (key,)
    ).fetchone()
    return None if existing is None else CalendarResult(ok=True, appointment_id=str(existing[0]))


def _finish(conn: sqlite3.Connection, key: str, appointment_id: str) -> CalendarResult:
    conn.execute(
        "INSERT INTO idempotency(key, appointment_id) VALUES (?, ?)", (key, appointment_id)
    )
    conn.commit()
    return CalendarResult(ok=True, appointment_id=appointment_id)


def _take_slot(conn: sqlite3.Connection, slot_id: str, version: int) -> bool:
    changed = conn.execute(
        "UPDATE slots SET taken = 1, version = version + 1 "
        "WHERE id = ? AND version = ? AND taken = 0",
        (slot_id, version),
    )
    return changed.rowcount == 1


def _free_slot(conn: sqlite3.Connection, visit: Visit) -> None:
    conn.execute(
        "UPDATE slots SET taken = 0, version = version + 1 WHERE doctor_id = ? AND start_iso = ?",
        (visit.doctor_id, visit.start_iso),
    )


def _booked(conn: sqlite3.Connection, appointment_id: str) -> Visit | None:
    row = conn.execute(
        "SELECT id, doctor_id, start_iso FROM appointments WHERE id = ? AND status = 'booked'",
        (appointment_id,),
    ).fetchone()
    return None if row is None else Visit(str(row[0]), str(row[1]), str(row[2]))


def _upsert_patient(conn: sqlite3.Connection, name: str, phone: str) -> str:
    for row in conn.execute("SELECT id, name FROM patients WHERE phone = ?", (phone,)):
        if same_name(name, str(row[1])):
            return str(row[0])
    patient_id = _new_id(conn, "patients", "P")
    conn.execute(
        "INSERT INTO patients(id, name, phone, dob) VALUES (?, ?, ?, '')",
        (patient_id, name, phone),
    )
    return patient_id


def _new_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    """Random, so an id cannot be guessed and a deleted row's id is not reused."""
    while True:
        candidate = prefix + "".join(secrets.choice(_ID_ALPHABET) for _ in range(6))
        if conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (candidate,)).fetchone() is None:
            return candidate


def _conflict(
    conn: sqlite3.Connection, doctor_id: str, start_iso: str, not_before: str
) -> CalendarResult:
    openings = _nearest_openings(conn, doctor_id, start_iso, not_before)
    return CalendarResult(
        ok=False,
        conflict=True,
        openings=openings,
        alternatives=tuple(item.start_iso for item in openings),
    )


def _nearest_openings(
    conn: sqlite3.Connection, doctor_id: str, start_iso: str, not_before: str
) -> tuple[Opening, ...]:
    """Three free times near the one asked for, before and after it, in calendar order."""
    where = "(doctor_id = ? OR ? = '') AND taken = 0 AND start_iso != ? AND start_iso >= ?"
    args = (doctor_id, doctor_id, start_iso, not_before)
    earlier = conn.execute(
        f"SELECT min(doctor_id), start_iso FROM slots WHERE {where} AND start_iso < ? "
        "GROUP BY start_iso ORDER BY start_iso DESC LIMIT 3",
        (*args, start_iso),
    ).fetchall()
    later = conn.execute(
        f"SELECT min(doctor_id), start_iso FROM slots WHERE {where} AND start_iso > ? "
        "GROUP BY start_iso ORDER BY start_iso LIMIT 3",
        (*args, start_iso),
    ).fetchall()
    wanted = datetime.fromisoformat(start_iso)
    # The nearest on each side first, so a closed day offers the day after as well.
    found = [Opening(str(row[0]), str(row[1])) for row in [*earlier[:1], *later[:1]]]
    rest = [Opening(str(row[0]), str(row[1])) for row in [*earlier[1:], *later[1:]]]
    rest.sort(key=lambda item: abs(datetime.fromisoformat(item.start_iso) - wanted))
    return tuple(sorted([*found, *rest][:3], key=lambda item: item.start_iso))
