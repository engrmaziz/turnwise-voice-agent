"""Book and cancel required slots. Past dates are invalid."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dialogue.slots import SlotValue, missing_required, required_for_intent
from dialogue.validators import validate_date, validate_doctor, validate_phone


def test_book_requires_core_slots() -> None:
    required = required_for_intent("book")
    assert required == {"patient_name", "phone", "doctor", "date", "time"}


def test_a_visit_is_found_by_name_and_number() -> None:
    for intent in ("cancel", "check_appointment"):
        assert required_for_intent(intent) == {"patient_name", "phone"}
    assert required_for_intent("reschedule") == {"patient_name", "phone", "date", "time"}
    missing = missing_required("reschedule", {"phone": SlotValue(value="5550100123")})
    assert missing == ["patient_name", "date", "time"]


def test_past_date_is_invalid() -> None:
    today = datetime(2026, 11, 26, tzinfo=ZoneInfo("America/New_York")).date()
    assert validate_date("2026-11-25", today=today) is not None
    assert validate_date("2026-12-15", today=today) is None


def test_doctor_must_be_roster_id() -> None:
    assert validate_doctor("Lan", ("Dr. Avery Lang",)) is not None
    assert validate_doctor("any", ("Dr. Avery Lang",)) is None
    assert validate_doctor("Dr. Avery Lang", ("Dr. Avery Lang",)) is None


def test_phone_ten_digits() -> None:
    assert validate_phone("5550101234") is None
    assert validate_phone("123") is not None


def test_validators_do_not_call_the_llm() -> None:
    text = Path("dialogue/validators.py").read_text(encoding="utf-8")
    imports = [line for line in text.splitlines() if line.startswith(("import ", "from "))]
    assert not any("llm" in line.casefold() for line in imports)
