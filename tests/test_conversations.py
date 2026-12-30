"""Whole calls in text: what is said, what is stored, and when the agent must not act."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from evals.text_call import NOW, TextCall
from models.llm_client import LlmClient
from server.config import Settings
from tests.support import counter_value
from tools.calendar import list_handoffs

ADA = ("my name is ada lovelace", "five five five zero one zero zero one two three")
ONE_BREATH = (
    "i need to book a visit with doctor chen on tuesday at ten a m "
    "my name is ada lovelace and my number is five five five zero one zero zero one two three"
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "clinic.sqlite"


async def _booked(db: Path, *, day: str = "tuesday", doctor: str = "chen") -> TextCall:
    call = TextCall(db)
    await call.run(
        f"i need to book a visit with doctor {doctor} on {day} at ten a m",
        *ADA,
        "yes",
    )
    assert call.state == "CLOSE"
    return call


def _break(db: Path) -> None:
    """A directory where the database should be: every call to it fails."""
    db.unlink()
    db.mkdir()


# Booking


async def test_a_booking_one_answer_at_a_time(db: Path) -> None:
    call = TextCall(db)
    await call.run("hi i'd like to book an appointment", *ADA, "doctor patel", "next tuesday")
    readback = await call.say("at three thirty in the afternoon")
    for part in ("Dr. Patel", "Tuesday, March 10", "3:30 PM", "Ada Lovelace", "555-010-0123"):
        assert part in readback
    assert call.booked() == []
    assert "You're booked with Dr. Patel" in await call.say("yes")
    assert call.booked() == [("Dr. Patel", "2026-03-10T15:30", "booked")]
    assert "Goodbye" in await call.say("no thank you")
    assert call.ended


async def test_a_booking_in_one_breath(db: Path) -> None:
    call = TextCall(db)
    assert "Shall I book it?" in await call.run(ONE_BREATH)
    await call.say("yes please")
    assert call.booked() == [("Dr. Chen", "2026-03-10T10:00", "booked")]


async def test_the_first_available_doctor_is_named_before_the_yes(db: Path) -> None:
    call = TextCall(db)
    readback = await call.run(
        "book an appointment", *ADA, "first available", "monday", "nine in the morning"
    )
    assert "Dr. " in readback
    await call.say("yes")
    ((doctor, start, _),) = call.booked()
    assert doctor in readback
    assert start == "2026-03-09T09:00"


async def test_a_phone_number_said_in_parts(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five five")
    assert call.last == "Got it. What are the next three digits?"
    assert await call.say("zero one zero") == "And the last four?"
    await call.say("zero one two three")
    assert call.dialogue.machine.state.slots["phone"].value == "5550100123"


async def test_one_repeat_too_many_is_dropped(db: Path) -> None:
    call = TextCall(db)
    await call.run("i want to talk to a person", "two one", "uh", "two one nine")
    assert call.last == "Got it. What are the next three digits?"
    assert await call.say("five five five five") == "And the last four?"
    assert "219-555-0174" in await call.say("zero one seven four")


async def test_a_five_heard_as_bye_does_not_end_the_call(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace")
    await call.say("four six bye five five five zero one four two")
    assert call.dialogue.machine.state.slots["phone"].value == "4655550142"
    assert not call.ended
    await call.say("bye")
    assert call.ended


async def test_a_number_missing_a_digit_is_taken_in_parts(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace")
    said = await call.say("five five zero one zero zero one two three")
    assert said == "Let's take the number in parts. What is the area code?"
    await call.say("five five five")
    # A part that did not come through is asked for again, not the whole number.
    assert await call.say("what") == "Got it. What are the next three digits?"
    await call.say("zero one zero")
    await call.say("zero one two three")
    assert call.dialogue.machine.state.slots["phone"].value == "5550100123"


async def test_a_later_part_that_keeps_failing_reaches_a_person_too(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five five")
    for _ in range(3):
        assert "next three digits" in call.last
        await call.say("by and by farther")
    assert call.state == "HANDOFF"


async def test_a_part_that_keeps_failing_reaches_a_person(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five zero one", "two five eight")
    await call.say("five five five")
    for _ in range(4):
        await call.say("zero one")
    assert call.state == "HANDOFF"


async def test_a_double_heard_once_becomes_a_yes_or_no_question(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five zero one")
    assert await call.say("six three") == "Was that 6 6 3?"
    assert await call.say("no") == "Was that 6 3 3?"
    assert await call.say("yes") == "Got it. What are the next three digits?"
    await call.say("five five five")
    assert await call.say("zero one two") == "Was that 0 0 1 2?"
    assert await call.say("zero one two two") == "Which doctor would you like to see?"
    assert call.dialogue.machine.state.slots["phone"].value == "6335550122"


async def test_the_whole_number_still_works_after_a_part(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five five", ADA[1])
    assert call.dialogue.machine.state.slots["phone"].value == "5550100123"


async def test_a_no_with_the_fix_reads_back_the_new_value(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    assert "10:30 AM" in await call.say("no make it ten thirty")
    assert call.booked() == []
    await call.say("yes")
    assert call.booked() == [("Dr. Chen", "2026-03-10T10:30", "booked")]


async def test_a_bare_no_costs_one_answer_not_all_of_them(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    assert await call.say("no") == "Okay. What should I change?"
    assert await call.say("the time") == "What time would you like?"
    readback = await call.say("eleven")
    assert "11 AM" in readback
    assert "Dr. Chen on Tuesday, March 10" in readback


async def test_a_no_that_names_the_detail_is_asked_for_it(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    assert await call.say("no the time is wrong") == "What time would you like?"
    assert "11 AM" in await call.say("eleven")


async def test_a_corrected_number_misheard_at_its_start(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    said = await call.say("no my number is too five eight five five five zero one two seven")
    assert "258-555-0127" in said


async def test_a_merged_repeat_is_filled_in_when_three_digits_were_asked(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", "ada lovelace", "five five zero one", "two five eight")
    assert await call.say("five five") == "And the last four?"
    await call.say("zero one two seven")
    assert call.dialogue.machine.state.slots["phone"].value == "2585550127"


async def test_change_the_time_edits_this_booking(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    readback = await call.say("change the time to eleven")
    assert readback.startswith("Let me check that. Dr. Chen on Tuesday, March 10 at 11 AM")


@pytest.mark.parametrize("answer", ["um", "tuesday maybe", "yes no wait", "not yet"])
async def test_an_unclear_answer_never_books(db: Path, answer: str) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH, answer)
    assert call.booked() == []


async def test_a_yes_to_a_readback_cut_short_does_not_book(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    await call.interrupt("Let me check that. Doctor Chen on")
    assert "Shall I book it?" in await call.say("yes")
    assert call.booked() == []
    await call.say("yes")
    assert len(call.booked()) == 1


async def test_a_yes_over_the_closing_question_books(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    await call.interrupt(
        "Let me check that. Doctor Chen on Tuesday, March tenth at ten a.m., for Ada Lovelace, "
        "phone number five five five, zero one zero, zero one two three. Shall"
    )
    await call.say("yes")
    assert len(call.booked()) == 1


async def test_a_taken_time_is_never_read_back(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2", seed=False)
    offer = await call.run(ONE_BREATH.replace("ada lovelace", "alan turing"))
    assert offer.startswith("I don't have that time with Dr. Chen.")
    assert "9:30 AM" in offer
    assert "10:30 AM" in offer
    assert "10:30 AM" in await call.say("ten thirty")
    await call.say("yes")
    assert len(call.booked()) == 2


async def test_an_offered_time_can_be_picked_by_position(db: Path) -> None:
    call = TextCall(db)
    offer = await call.run("book an appointment", *ADA, "doctor patel", "saturday", "ten")
    assert "Friday, March 6 at 4 PM" in offer
    assert "Monday, March 9 at 9 AM" in offer
    assert "Monday, March 9 at 9 AM" in await call.say("the last one")


async def test_a_slot_lost_between_readback_and_yes(db: Path) -> None:
    slow, fast = TextCall(db), TextCall(db, session_id="s2", seed=False)
    await slow.run(ONE_BREATH)
    await fast.run(ONE_BREATH.replace("ada lovelace", "alan turing"), "yes")
    assert (await slow.say("yes")).startswith("I don't have that time")
    assert len(slow.booked()) == 1


async def test_two_calls_with_one_session_id_do_not_share_a_booking(db: Path) -> None:
    first = await _booked(db)
    second = TextCall(db, session_id=first.session.session_id, seed=False)
    await second.run(
        ONE_BREATH.replace("ada lovelace", "alan turing").replace("tuesday", "wednesday"), "yes"
    )
    assert len(second.booked()) == 2


async def test_a_past_day_is_refused_with_the_reason(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", *ADA, "doctor patel")
    assert "already passed" in await call.say("yesterday")


# Move, cancel, check


async def test_move_keeps_one_visit_and_frees_the_old_time(db: Path) -> None:
    call = await _booked(db)
    readback = await call.say("move my appointment to thursday at two")
    assert "from Tuesday, March 10 at 10 AM to Thursday, March 12 at 2 PM" in readback
    await call.say("yes")
    assert call.booked() == [("Dr. Chen", "2026-03-12T14:00", "booked")]
    other = TextCall(db, session_id="s2", seed=False)
    assert "Shall I book it?" in await other.run(ONE_BREATH)


async def test_a_later_call_finds_the_visit_by_name_and_number(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2", seed=False)
    found = await call.run("cancel my appointment", *ADA)
    assert found == (
        "I found your visit with Dr. Chen on Tuesday, March 10 at 10 AM. Shall I cancel it?"
    )
    await call.say("yes")
    assert call.booked() == [("Dr. Chen", "2026-03-10T10:00", "cancelled")]


async def test_no_keeps_the_visit(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2", seed=False)
    await call.run("cancel my appointment", *ADA, "never mind")
    assert "left everything as it was" in call.last
    assert call.booked()[0][2] == "booked"


async def test_the_right_number_with_another_name_finds_nothing(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2", seed=False)
    said = await call.run("when is my appointment", "my name is alan turing", ADA[1])
    assert "can't find" in said
    assert "Dr. Chen" not in said


async def test_one_of_several_visits_is_chosen_by_the_caller(db: Path) -> None:
    call = await _booked(db)
    await call.say("book another appointment")
    for line in ("doctor patel", "wednesday", "two", "yes"):
        await call.say(line)
    assert "Which one do you mean?" in await call.say("cancel my appointment")
    assert "Dr. Patel on Wednesday" in await call.say("the wednesday one")
    await call.say("yes")
    assert [row[2] for row in call.booked()] == ["booked", "cancelled"]


async def test_check_reads_every_upcoming_visit(db: Path) -> None:
    call = await _booked(db)
    said = await call.say("when is my appointment")
    assert "Tuesday, March 10 at 10 AM with Dr. Chen" in said
    assert call.booked()[0][2] == "booked"


async def test_a_misheard_name_gets_a_second_chance(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2", seed=False)
    await call.run("cancel my appointment", "my name is ferdy mahasan", ADA[1])
    await call.say(ADA[0])
    assert "Shall I cancel it?" in await call.say(ADA[1])


async def test_an_unknown_visit_is_retried_once_then_goes_to_a_person(db: Path) -> None:
    call = TextCall(db)
    assert "can't find an upcoming visit under Ada Lovelace" in await call.run(
        "cancel my appointment", *ADA
    )
    assert "phone number" in await call.say(ADA[0])
    assert "555-010-0123. Is that right?" in await call.say(ADA[1])
    assert "asked our front desk" in await call.say("yes")
    assert call.ended
    (row,) = list_handoffs(db)
    assert row["phone"] == "5550100123"
    assert row["reason"] == "visit not found"


# Safety


@pytest.mark.parametrize(
    "opening", [(), ("book an appointment",), (ONE_BREATH,), (ONE_BREATH, "yes")]
)
async def test_an_emergency_interrupts_any_state(db: Path, opening: tuple[str, ...]) -> None:
    call = TextCall(db)
    await call.run(*opening)
    said = await call.say("i have chest pain and i can't breathe")
    assert "call 911" in said
    assert call.state == "URGENT"
    assert list_handoffs(db)[0]["urgent"] == "1"


async def test_a_crisis_gets_the_crisis_line(db: Path) -> None:
    call = TextCall(db)
    said = await call.run("i want to kill myself")
    assert "988" in said
    assert not call.ended


async def test_a_yes_after_an_emergency_does_not_book(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH, "i have chest pain", "yes")
    assert call.booked() == []
    assert call.state == "URGENT"


async def test_the_caller_can_say_it_is_not_an_emergency(db: Path) -> None:
    call = TextCall(db)
    await call.run("i have chest pain", "it's not an emergency")
    assert call.state == "COLLECT_INTENT"
    assert "name" in await call.say("i want to book a visit")


async def test_a_person_needs_a_number_and_leaves_a_note(db: Path) -> None:
    call = TextCall(db)
    assert "What number" in await call.run("i want to talk to a person")
    assert not call.ended
    assert "555-010-0123. Is that right?" in await call.say(ADA[1])
    (row,) = list_handoffs(db)
    assert row["reason"] == "asked for a person, number not confirmed"
    await call.say("that's right")
    assert call.ended
    (row,) = list_handoffs(db)
    assert (row["phone"], row["reason"]) == ("5550100123", "asked for a person")


async def test_a_wrong_callback_number_is_put_right(db: Path) -> None:
    call = TextCall(db)
    await call.run("i want to talk to a person", ADA[1])
    assert "What number" in await call.say("no")
    said = await call.say("two one nine five five five zero one seven four")
    assert "219-555-0174. Is that right?" in said
    assert "258-555-0127" in await call.say(
        "no it's two five eight five five five zero one two seven"
    )
    await call.say("yes")
    assert call.ended
    (row,) = list_handoffs(db)
    assert row["phone"] == "2585550127"


async def test_a_number_the_caller_refused_is_never_used(db: Path) -> None:
    call = TextCall(db)
    wrong = "two or nine five five five zero one seven four"
    await call.run("i want to talk to a person", wrong)
    assert "249-555-0174. Is that right?" in call.last
    await call.say("no")
    assert "area code" in await call.say(wrong)
    await call.run("two one nine", "five five five", "zero one seven four")
    assert "219-555-0174. Is that right?" in call.last
    await call.say("yes")
    (row,) = list_handoffs(db)
    assert row["phone"] == "2195550174"


async def test_an_unclear_answer_about_the_number_does_not_go_on_forever(db: Path) -> None:
    call = TextCall(db)
    await call.run("i want to talk to a person", ADA[1], "um", "uh", "hmm")
    assert "couldn't be sure of your number" in call.last
    assert "please call us again" in call.last
    (row,) = list_handoffs(db)
    assert row["reason"] == "asked for a person, number not confirmed"
    assert call.ended


async def test_no_number_after_three_tries_ends_with_an_honest_line(db: Path) -> None:
    call = TextCall(db)
    await call.run("i want to talk to a person", "uh", "well", "um")
    assert "call the front desk directly" in call.last
    assert call.ended


async def test_a_broken_calendar_never_says_booked(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", *ADA, "doctor patel", "monday")
    _break(db)
    said = await call.say("ten")
    assert "booking system isn't answering" in said
    assert call.state == "HANDOFF"


# Hearing


async def test_words_not_heard_are_not_an_answer(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    assert "didn't catch that" in await call.say("", asr_ok=0)
    assert call.booked() == []


async def test_three_turns_not_heard_go_to_a_person(db: Path) -> None:
    call = TextCall(db)
    await call.start()
    for _ in range(3):
        await call.say("mumble", asr_conf=0.1)
    assert "trouble hearing you" in call.last
    assert call.state == "HANDOFF"


async def test_no_score_is_not_a_bad_score(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", *ADA)
    assert call.state == "COLLECT_SLOTS"


async def test_repeat_says_the_same_thing_again(db: Path) -> None:
    call = TextCall(db)
    asked = await call.run("book an appointment")
    attempts = call.dialogue.machine.state.attempts
    assert await call.say("sorry can you repeat that") == asked
    assert call.dialogue.machine.state.attempts == attempts


async def test_silence_prompts_twice_then_hangs_up(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment")
    assert (await call.silence(1)).startswith("Are you still there?")
    assert not call.ended
    await call.silence(2)
    assert "hang up" in await call.silence(3)
    assert call.ended


async def test_silence_in_an_emergency_repeats_the_number(db: Path) -> None:
    call = TextCall(db)
    await call.run("i have chest pain")
    assert "911" in await call.silence(1)


async def test_the_same_unanswered_question_reaches_a_person(db: Path) -> None:
    call = TextCall(db)
    await call.run("book an appointment", ADA[0])
    said = [await call.say("uh") for _ in range(3)]
    assert said[0] != said[-1]
    assert call.state == "HANDOFF"


# Questions


async def test_a_question_in_the_middle_keeps_the_booking(db: Path) -> None:
    call = TextCall(db)
    await call.run(ONE_BREATH)
    said = await call.say("do you have parking")
    assert said == (
        "Turnwise Clinic is at 100 Example Street. Parking is behind the building. "
        "Shall we carry on with your visit?"
    )
    assert "Shall I book it?" in await call.say("yes")


async def test_an_unknown_question_is_not_guessed(db: Path) -> None:
    call = TextCall(db)
    said = await call.run("do you take my insurance")
    assert said.startswith("I don't have that information.")
    assert counter_value(call.metrics.faq_total, outcome="refused") == 1.0


async def test_the_llm_may_name_the_request_but_not_make_it(db: Path) -> None:
    llm = LlmClient.stub(timeout_ms=500, response='{"intent": "book"}')
    call = TextCall(db, llm=llm)
    assert "name" in await call.run("my knee has been bugging me and i figured i'd ring")
    assert call.dialogue.machine.state.intent == "book"
    assert call.booked() == []
    llm.close()


async def test_a_dead_llm_costs_nothing_but_the_guess(db: Path) -> None:
    def broken(_prompt: str, _schema: object = None) -> str:
        raise OSError("connection refused")

    llm = LlmClient(timeout_s=0.5, complete_sync=broken, available=True)
    call = TextCall(db, llm=llm, settings=Settings(paraphrase_enabled=True))
    assert "What do you need?" in await call.run("my knee has been bugging me")
    llm.close()


async def test_goodbye_in_the_middle_says_nothing_was_booked(db: Path) -> None:
    call = TextCall(db)
    assert "Nothing has been booked" in await call.run("book an appointment", *ADA, "bye")
    assert call.ended


async def test_thank_you_ends_the_call_once_the_request_is_done(db: Path) -> None:
    call = await _booked(db)
    assert "Goodbye" in await call.say("thank you")


async def test_a_second_request_starts_clean_but_knows_the_caller(db: Path) -> None:
    call = await _booked(db)
    assert await call.say("book another appointment") == "Which doctor would you like to see?"


async def test_yesterdays_visit_is_not_upcoming(db: Path) -> None:
    await _booked(db)
    later = TextCall(db, session_id="s2", now=NOW + timedelta(days=7), seed=False)
    assert "can't find" in await later.run("when is my appointment", *ADA)


@pytest.mark.parametrize("answer", ["no that's all thank you", "KNOW THAT'LL THANK YOU", "no"])
async def test_a_question_and_a_no_ends_the_call(db: Path, answer: str) -> None:
    call = TextCall(db)
    assert "anything else" in await call.run("what are your opening hours")
    assert "Goodbye" in await call.say(answer)
    assert call.ended


async def test_another_question_after_a_question(db: Path) -> None:
    call = TextCall(db)
    await call.run("what are your opening hours")
    assert "Example Street" in await call.say("where are you located")
    assert "What name" in await call.say("i'd like to book an appointment")


# "Reschedule" heard as "schedule"


async def test_schedule_my_appointment_moves_the_visit_that_exists(db: Path) -> None:
    await _booked(db)
    call = TextCall(db, session_id="s2")
    await call.run("i need to schedule my appointment", *ADA, "wednesday")
    readback = await call.say("two in the afternoon")
    assert "I'll move your visit" in readback
    await call.say("yes")
    assert [status for *_, status in call.booked()].count("booked") == 1


async def test_schedule_my_appointment_books_when_there_is_none(db: Path) -> None:
    call = TextCall(db)
    await call.run("i need to schedule my appointment", *ADA, "doctor chen", "tuesday")
    assert "Shall I book it?" in await call.say("ten in the morning")


async def test_schedule_my_appointment_in_one_breath(db: Path) -> None:
    call = TextCall(db)
    said = "schedule my appointment with doctor chen on tuesday at ten a m"
    assert "Shall I book it?" in await call.run(said, *ADA)


async def test_a_verb_that_was_not_understood_is_asked_about(db: Path) -> None:
    call = TextCall(db)
    assert "I can book, move, cancel" in await call.run("i need to escape on my appointment")
