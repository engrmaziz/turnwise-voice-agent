"""Keep the calendar usable while the process runs: schema, open slots, old records."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog

from nlp.hotwords import load_roster
from server.config import Settings
from tools.calendar import CalendarError, appointment_count, migrate, purge_before, seed_schedule

_LOG = structlog.get_logger("server.maintenance")

INTERVAL_S = 6 * 3600.0


def prepare_calendar(settings: Settings, now: datetime | None = None) -> None:
    """Create the schema, extend the open slots, and delete what is past keeping.

    Safe to run again at any time, and from more than one process.
    """
    zone = ZoneInfo(settings.clinic_timezone)
    moment = now if now is not None else datetime.now(zone)
    path = Path(settings.calendar_db_path)
    roster = load_roster(Path(settings.doctor_roster_path))
    migrate(path, roster)
    added = 0
    if settings.clinic_schedule_seed:
        added = seed_schedule(
            path,
            roster,
            today=moment.astimezone(zone).date(),
            zone=zone,
            days=settings.clinic_schedule_days,
            open_hour=settings.clinic_open_hour,
            close_hour=settings.clinic_close_hour,
            slot_minutes=settings.clinic_slot_minutes,
            closed=settings.closed_dates,
        )
    removed = 0
    if settings.data_retention_days > 0:
        cutoff = moment.astimezone(zone) - timedelta(days=settings.data_retention_days)
        removed = purge_before(path, cutoff.isoformat())
    _LOG.info("calendar_ready", slots_added=added, rows_removed=removed)


def calendar_answers(settings: Settings) -> bool:
    try:
        appointment_count(Path(settings.calendar_db_path))
    except CalendarError:
        return False
    return True


async def keep_calendar(settings: Settings, *, interval_s: float = INTERVAL_S) -> None:
    """Run ``prepare_calendar`` every few hours. A failure is logged and retried."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(prepare_calendar, settings)
        except CalendarError as exc:
            _LOG.error("calendar_maintenance_failed", error=str(exc))
