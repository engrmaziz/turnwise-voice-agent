"""Keyword hits escalate. NLU intent book cannot veto. Chest alone does not."""

from pathlib import Path

import pytest

from dialogue.context import StepContext
from evals.text_call import TextCall
from nlp.urgent import may_be_urgent, spoken_has_urgent, urgency
from tests.fsm_helpers import DOCTOR, identity_slots, make_machine


def test_keyword_list_hits_and_misses() -> None:
    assert spoken_has_urgent("I have chest pain") is True
    assert spoken_has_urgent("I can't breathe") is True
    assert spoken_has_urgent("I cannot breathe") is True
    assert spoken_has_urgent("shortness of breath today") is True
    assert spoken_has_urgent("chest") is False


def test_chest_pain_from_greet_is_urgent() -> None:
    machine = make_machine()
    machine.nlu(spoken="I have chest pain", intent="book", slots={})
    assert machine.state.state_id == "URGENT"
    assert machine.state.last_template == "seek_emergency"


def test_collect_slots_still_reaches_urgent() -> None:
    machine = make_machine()
    machine.start()
    machine.nlu(spoken="Jordan Pike 5550101234", intent="out_of_scope", slots=identity_slots())
    machine.nlu(spoken="book with Avery", intent="book", slots={"doctor": DOCTOR})
    assert machine.state.state_id == "COLLECT_SLOTS"
    machine.nlu(spoken="I had chest pain last year", intent="book", slots={})
    assert machine.state.state_id == "URGENT"


def test_nlu_book_cannot_veto_keyword() -> None:
    machine = make_machine()
    machine.start()
    machine.nlu(
        spoken="I can't breathe, book Tuesday",
        intent="book",
        slots={"doctor": DOCTOR},
    )
    assert machine.state.state_id == "URGENT"
    assert machine.history[-1] == "URGENT"


@pytest.mark.parametrize(
    ("heard", "script"),
    [
        ("I HAVE JUST PAIN", "medical"),
        ("I HAVE CHEST PAINTED MY CAMP BREATHE", "medical"),
        ("JUST AS HURTING", "medical"),
        ("SHE WILL WAKE UP", "medical"),
        ("LEADING HEAVILY", "medical"),
        ("I'M HAVING A SEVERE LEGIC REACTION", "medical"),
        ("FRUIT IS CLOSING", "medical"),
        ("I'M COUGHING OF BLOOD", "medical"),
        ("I WANT TO IN MY LIFE", "crisis"),
        ("TILL MYSELF", "crisis"),
    ],
)
def test_urgent_phrases_the_recognizer_misspells(heard: str, script: str) -> None:
    assert urgency(heard) == script


@pytest.mark.parametrize(
    "heard",
    [
        "I'D LIKE TO BOOK AN APPOINTMENT",
        "JUST A CHECKUP PLEASE",
        "I CAN COME ON TUESDAY",
        "I'D RATHER GO MYSELF",
        "BEST TIME IN MY LIFE WAS THURSDAY",
        "MY KNEE HAS PAIN",
        "I'M NOT IN A HURRY",
    ],
)
def test_ordinary_answers_are_not_urgent(heard: str) -> None:
    assert urgency(heard) == ""


@pytest.mark.parametrize(
    ("said", "script"),
    [
        ("my dad collapsed", "medical"),
        ("he stopped breathing", "medical"),
        ("she's choking on something", "medical"),
        ("there's a crushing pain in his chest", "medical"),
        ("my chest feels really tight", "medical"),
        ("the bleeding won't stop", "medical"),
        ("he swallowed bleach", "medical"),
        ("i need an ambulance", "medical"),
        ("please call nine one one", "medical"),
        ("my son wants to hurt himself", "crisis"),
        ("i don't want to live anymore", "crisis"),
        ("everyone would be better off without me", "crisis"),
        ("i want to end at all", "crisis"),
    ],
)
def test_other_ways_to_say_it(said: str, script: str) -> None:
    assert urgency(said) == script


@pytest.mark.parametrize(
    "said",
    [
        "my arm went numb",
        "i can't feel my left side",
        "he hit his head",
        "i want to go myself",
        "my purse closing",
    ],
)
def test_a_red_flag_is_asked_about(said: str) -> None:
    assert urgency(said) == ""
    assert may_be_urgent(said)
    machine = make_machine()
    machine.start()
    machine.nlu(spoken=said, intent="", slots={})
    assert machine.state.last_action == "ask_emergency"


@pytest.mark.parametrize(
    "said",
    [
        "i need a blood test",
        "do you do blood pressure checks",
        "my son hurt himself playing soccer",
        "i'm allergic to penicillin",
        "i had a stress test last month",
        "my number is nine one one five five five zero one two three",
        "it's been the best year of my life",
        "i'd rather come by myself",
        "my back has been hurting for a month",
        "when are you closing today",
    ],
)
def test_everyday_sentences_raise_no_alarm(said: str) -> None:
    assert urgency(said) == ""
    assert not may_be_urgent(said)


def test_a_request_with_a_red_flag_in_it_is_still_a_request() -> None:
    machine = make_machine()
    machine.start()
    machine.turn(
        StepContext(
            event="",
            spoken="book me a visit, my foot is numb",
            intent="book",
            intent_source="rules",
        )
    )
    assert machine.state.last_action != "ask_emergency"


async def test_what_cannot_be_placed_gets_the_emergency_line_first(tmp_path: Path) -> None:
    """No list covers every way to say it, so not understanding is not the end of it."""
    call = TextCall(tmp_path / "clinic.sqlite")
    reply = await call.run("the stairs were wet and she is lying there")
    assert reply.startswith("If this is an emergency, hang up and call 911.")


@pytest.mark.parametrize(
    "said", ["my father suddenly can't speak", "i'm having a hard time breathing"]
)
async def test_an_emergency_is_not_taken_for_a_name(tmp_path: Path, said: str) -> None:
    call = TextCall(tmp_path / "clinic.sqlite")
    assert "medical emergency right now" in await call.run(said)
    # Said once is enough. The caller is not asked again after a no.
    await call.say("no")
    assert "medical emergency right now" not in await call.say("i'm having a hard time breathing")
