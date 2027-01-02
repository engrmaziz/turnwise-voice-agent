"""Short answers as the recognizer wrote them for real people."""

import pytest

from nlp.yes_no import is_goodbye, read_answer


@pytest.mark.parametrize(
    ("heard", "answer"),
    [
        ("YET", "yes"),
        ("NOT YET", "no"),
        ("JUST PLEASE", "yes"),
        ("THIS PLEASE", "yes"),
        ("KNOW", "no"),
        # "Are you having an emergency right now?" "Now" must not be read as a no.
        ("NOW", ""),
        ("I HAVEN'T YET", ""),
    ],
)
def test_reads_an_answer(heard: str, answer: str) -> None:
    assert read_answer(heard) == answer


@pytest.mark.parametrize(
    ("heard", "ends"),
    [
        ("BYE", True),
        ("OKAY GOOD BYE", True),
        ("THANK YOU BYE BYE", True),
        ("FOUR SIX BYE FIVE FIVE FIVE ZERO ONE FOUR TWO", False),
        ("SEVEN GOOD BYE FIVE", False),
    ],
)
def test_a_five_heard_as_bye_is_no_farewell(heard: str, ends: bool) -> None:
    assert is_goodbye(heard) is ends
