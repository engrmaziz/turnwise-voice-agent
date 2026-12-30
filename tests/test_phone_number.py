from __future__ import annotations

import pytest

from nlp.phone_number import read_number


@pytest.mark.parametrize(
    ("heard", "wanted", "digits"),
    [
        ("FOUR SIX THREE FIVE FIVE FIVE ZERO ONE FOUR TWO", 10, "4635550142"),
        ("BEAT ONE EIGHTH BY FIVE FIVE CIRRO ONE SEVEN FIVE", 10, "8185550175"),
        ("OR FIVE SEVEN FIVE FIVE FIVE ZERO ONE TWO SIX", 10, "4575550126"),
        ("FOR NINE SIX FIVE FIVE FIVE YOU ARE ONE ONE'S ERA", 10, "4965550110"),
        ("FOUR OR FIVE SEVEN", 3, "457"),
        ("FIVE BY FIVE", 3, "555"),
        ("HERE ARE ONE SIX TWO", 4, "0162"),
        ("CYRIL ONE EIGHTH SEVEN", 4, "0187"),
        ("forty two ninety nine", 4, "4299"),
        ("double five one", 3, "551"),
        ("it's 0142", 4, "0142"),
        # Heard in recordings of people.
        ("SEVEN ZADO FOUR FIVE FIVE FIVE ZERO ONE NINE ONE", 10, "7045550191"),
        ("FIRE CYRO ZERO FIVE FIVE FIVE ZO ONE SEVEN SIX", 10, "5005550176"),
        ("WHY EIGHT SEVEN", 3, "587"),
        ("EIGHT I SIX", 3, "856"),
        ("TAKES ONE TAKES", 3, "616"),
    ],
)
def test_reads_through_the_recognizers_mistakes(heard: str, wanted: int, digits: str) -> None:
    assert read_number(heard, wanted) == digits


@pytest.mark.parametrize(
    ("heard", "wanted"),
    [
        ("", 10),
        ("I'D LIKE TO SPEAK TO A PERSON PLEASE", 10),
        ("TO BE FOR", 3),
        ("CANCEL", 3),
        ("I WANT TO BOOK A VISIT FOR TWO", 4),
        ("FIVE FIVE FIVE ZERO ONE SEVEN FIVE", 10),
        ("I DON'T KNOW WHY", 3),
        ("I WANT ONE", 3),
        # "Several" is a zero as often as a seven.
        ("SIX THREE SEVERAL", 3),
        # Nine digits, and any of three repeats could be the missing one.
        ("THREE SEVEN FIVE FIVE FIVE ZERO ONE SEVEN TWO", 10),
    ],
)
def test_says_nothing_when_no_reading_stands_out(heard: str, wanted: int) -> None:
    assert read_number(heard, wanted) == ""
