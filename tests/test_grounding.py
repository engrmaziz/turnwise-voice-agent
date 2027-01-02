"""Slot values come from typed parsers. Most lines here are real Zipformer output."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from nlp.fold import fold_spoken
from nlp.grounding import Grounded, ground, parse_doctor
from nlp.hotwords import load_heard_as, load_roster
from nlp.intent_rules import rule_intent
from nlp.phone_number import read_number
from server.config import Settings

_ZONE = ZoneInfo("America/New_York")
_MONDAY = datetime(2026, 3, 2, 9, 0, tzinfo=_ZONE)
_ROSTER = load_roster(Path("data/doctors.txt"))


def _ground(text: str, expected: str = "none", tagged: dict[str, str] | None = None) -> Grounded:
    return ground(
        text,
        tagged=tagged or {},
        expected_slot=expected,
        now=_MONDAY,
        zone=_ZONE,
        roster=_ROSTER,
        settings=Settings(),
    )


def test_a_whole_request_in_one_breath() -> None:
    heard = _ground("I'D LIKE TO BOOK AN APPOINTMENT WITH DOCTOR CONNE NEXT TUESDAY AT THREE")
    assert heard.values == {"doctor": "Dr. Khan", "date": "2026-03-10", "time": "15:00"}


def test_a_phone_number_is_not_also_a_time() -> None:
    heard = _ground(
        "book doctor lang tuesday two thirty for quinn harlow "
        "five five five zero one zero one two three four"
    )
    assert heard.values == {
        "doctor": "Dr. Avery Lang",
        "date": "2026-03-03",
        "time": "14:30",
        "patient_name": "Quinn Harlow",
        "phone": "5550101234",
    }


@pytest.mark.parametrize(
    "spoken",
    [
        "FIVE FIVE FIVE ZERO ONE ZERO ZERO ONE TWO THREE",
        "FIVE FIVE FIVE SIERO ONE ZERO SERRO ONE TWO THREE",
        "BY FIVE FIVE CYRIL WON ZERO ZERO ONE TWO THREE",
        "FIVE HUNDRED FIFTY FIVE SIERRA TEN ZERO ONE TWO THREE",
        "triple five oh one oh oh one two three",
        "one five five five zero one zero zero one to three",
        "my number is 555-010-0123",
        "five five five um zero one zero and zero one two three",
    ],
)
def test_phone_numbers(spoken: str) -> None:
    assert _ground(spoken, "phone").values == {"phone": "5550100123"}


def test_a_short_phone_number_is_kept_apart() -> None:
    heard = _ground("FIVE FIVE ZERO ONE ZERO ZERO ONE TO THREE", "phone")
    assert heard.values == {}
    assert heard.phone_partial == "550100123"


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("TWO THIRTY", "14:30"),
        ("POOR THIRTY IN THE AFTERNOON", "16:30"),
        ("FREE IN THE AFTERNOON", "15:00"),
        ("THEN THIRTY IN THE MORNING", "10:30"),
        ("um or in the afternoon", "16:00"),
        ("TEN A M", "10:00"),
        ("nine", "09:00"),
        ("at twelve", "12:00"),
        ("noon", "12:00"),
        ("three in the afternoon", "15:00"),
        ("quarter to four", "15:45"),
        ("half past two", "14:30"),
        ("14:05", "14:05"),
        ("eleven o clock", "11:00"),
        ("two no three thirty", "15:30"),
    ],
)
def test_times(spoken: str, expected: str) -> None:
    assert _ground(spoken, "time").values.get("time") == expected


@pytest.mark.parametrize(
    "spoken",
    ["I have two kids", "what time do you close", "march tenth", "in three days", "two visits"],
)
def test_numbers_that_are_not_times(spoken: str) -> None:
    assert "time" not in _ground(spoken).values


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("MY NAME IS ADA LOVELACE", "Ada Lovelace"),
        ("ADA LOVELACE", "Ada Lovelace"),
        ("um it's ada lovelace please", "Ada Lovelace"),
        ("first name ada last name lovelace", "Ada Lovelace"),
        ("ada l o v e l a c e", "Ada Lovelace"),
        ("April Jones", "April Jones"),
        ("no it's Mary-Ann Pike", "Mary-Ann Pike"),
        ("it's for my son Tom Baker", "Tom Baker"),
    ],
)
def test_names(spoken: str, expected: str) -> None:
    assert _ground(spoken, "patient_name").values.get("patient_name") == expected


@pytest.mark.parametrize(
    "spoken", ["I'd like to book an appointment", "yes", "tuesday at two", "what are your hours"]
)
def test_a_request_is_not_a_name(spoken: str) -> None:
    assert "patient_name" not in _ground(spoken, "patient_name").values


def test_the_tagger_can_supply_a_name_but_not_a_weekday() -> None:
    assert _ground("quinn harlow here", tagged={"patient_name": "quinn harlow"}).values == {
        "patient_name": "Quinn Harlow"
    }
    assert (
        _ground("tuesday at two", tagged={"patient_name": "tuesday at"}).values.get("patient_name")
        is None
    )


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("DOCTOR O CONQUO PLEASE", "Dr. Nia Okonkwo"),
        ("OCONKULL", "Dr. Nia Okonkwo"),
        ("SORENSON", "Dr. Mei Sorenson"),
        ("doctor new yen", "Dr. Lila Nguyen"),
        ("anyone is fine", "any"),
        ("the first available", "any"),
    ],
)
def test_doctors(spoken: str, expected: str) -> None:
    assert _ground(spoken, "doctor").values == {"doctor": expected}


def test_an_unknown_doctor_is_never_forced_onto_the_roster() -> None:
    heard = _ground("doctor smith", "doctor")
    assert heard.values == {}
    assert heard.doctor_candidates == ()


def test_a_close_call_between_doctors_offers_both() -> None:
    heard = _ground("DOCTOR ARKONQUAL PLEASE", "doctor")
    assert heard.values == {}
    assert len(heard.doctor_candidates) == 2


def test_a_correction_wins() -> None:
    assert _ground("tuesday no wednesday").values["date"] == "2026-03-04"


def test_two_days_are_offered_back() -> None:
    heard = _ground("tuesday or wednesday", "date")
    assert "date" not in heard.values
    assert heard.date_choices == ("2026-03-03", "2026-03-04")


def test_moving_a_visit_uses_the_new_day() -> None:
    assert _ground("move my tuesday appointment to friday at two").values == {
        "date": "2026-03-06",
        "time": "14:00",
    }
    assert "date" not in _ground("I need to move my tuesday appointment").values


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("I'D LIKE TO BOOK AN APPOINTMENT", "book"),
        ("can I see doctor khan", "book"),
        ("I need to see a doctor", "book"),
        ("I need to schedule my appointment", "reschedule"),
        ("I NEED TO RASCEDULE MY APPOINTMENT", "reschedule"),
        ("WAS MY APPOINTMENT", "check_appointment"),
        ("ONE OF MY APPOINTMENT", "check_appointment"),
        ("I NEED TO RISKEDULE MY APPOINTMENT", "reschedule"),
        ("WHERE'S MY APPOINTMENT", "check_appointment"),
        ("I NEED TO RESCHED ALL MY APPOINTMENT", "reschedule"),
        # Heard over a phone line.
        ("I WANT TO CARE FOR MY APPOINTMENT", "cancel"),
        ("I WANT TO CAMP FOR MY APPOINTMENT", "cancel"),
        ("I CAN'T WAIT FOR MY APPOINTMENT", ""),
        ("WHAT CAN I BRING FOR MY APPOINTMENT", ""),
        ("AND I SCHED YOU A VISIT", "book"),
        ("COUNSEL MY APPOINTMENT", "cancel"),
        ("THESE CANDLE MY APPOINTMENT", "cancel"),
        ("I NEED TO RISCHEDULE MY APPOINTMENT", "reschedule"),
        ("THE TIME IS MY APPOINTMENT", "check_appointment"),
        ("CAN I TALK TO SOME ONE", "speak_to_human"),
        ("CASPIC TO A PERSON PLEASE", "speak_to_human"),
        ("I can't make it on tuesday", "cancel"),
        ("cancel the visit I booked", "cancel"),
        ("I NEED TO MOVE MY VISIT TO THURSDAY", "reschedule"),
        ("RE SCHEDULE", "reschedule"),
        ("WHEN IS MY APPOINTMENT", "check_appointment"),
        ("do I have an appointment tomorrow", "check_appointment"),
        ("CAN I SPEAK TO A PERSON", "speak_to_human"),
        ("WHAT ARE YOUR OPENING HOURS", "faq"),
        ("do you take walk ins", "faq"),
        ("yes", ""),
    ],
)
def test_request_phrases(spoken: str, expected: str) -> None:
    assert rule_intent(spoken) == expected


def test_free_in_the_afternoon_is_not_three_oclock() -> None:
    for spoken in ("I'm free in the afternoon", "any time then in the morning"):
        assert "time" not in _ground(spoken, "time").values


@pytest.mark.parametrize(
    ("spoken", "name"),
    [
        ("MY NAME IS FED IN THE HASSAN", "Fed Hassan"),
        ("my name is ada and my phone number is", "Ada"),
        ("my name is ada and i want to book", "Ada"),
        ("ada lovelace in boston", "Ada Lovelace"),
    ],
)
def test_small_words_inside_a_name(spoken: str, name: str) -> None:
    assert _ground(spoken, "patient_name").values.get("patient_name") == name


def test_a_doctor_is_found_by_what_the_recognizer_writes() -> None:
    roster = Path("data/doctors.txt")
    assert "Dr. Lila Nguyen" in load_roster(roster)
    doctor, _ = parse_doctor(
        "doctor lennuian",
        tagged="",
        expected=True,
        roster=load_roster(roster),
        settings=Settings(),
        heard_as=load_heard_as(roster),
    )
    assert doctor == "Dr. Lila Nguyen"


def test_twelfth_without_its_last_sound() -> None:
    assert fold_spoken("JANUARY TWELF") == "january twelfth"
    assert fold_spoken("JANUARY FIF") == "january fifth"


def test_other_spellings_of_zero() -> None:
    for zero in ("theo", "thir", "dearer", "tierra"):
        assert read_number(f"seven eight nine five five five {zero} one three three", 10) == (
            "7895550133"
        )


def test_a_corrected_number_heard_badly_is_never_a_time() -> None:
    # Over a phone line "zero" loses its hiss. The "one" after it is not one o'clock.
    said = "NO MY NUMBER IS SEVEN FOUR FIVE FIVE FIVE FIVE FEAR OR ONE NINE EIGHT"
    assert _ground(said, "confirm").values == {}
    said = "my number is seven four five five five zero one nine and tuesday at three"
    assert _ground(said).values == {"date": "2026-03-03", "time": "15:00"}


@pytest.mark.parametrize("zero", ["THEO", "THIR", "ZERO", "CYRU"])
def test_a_zero_that_is_spelled_like_a_three(zero: str) -> None:
    said = f"EIGHT NINE ONE FIVE FIVE FIVE {zero} ONE FIVE FIVE"
    assert _ground(said, "phone").values == {"phone": "8915550155"}
    assert _ground(f"NO MY NUMBER IS {said}", "confirm").values == {"phone": "8915550155"}
