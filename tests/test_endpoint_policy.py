"""Locked order of should_end_turn, including digit patience before p_complete."""

import pytest

from models.onnx_pool import TurnScorer
from nlp.complete import answer_complete
from pipeline.event import Event, EventKind
from pipeline.stages.endpoint import EndpointHandler, should_end_turn
from server.config import Settings
from tests.conftest import Harness
from tests.support import counter_value


def test_non_digit_hard_ceiling_does_not_cut_a_phone_slot() -> None:
    """The 1200 ms ceiling used to run before digit patience. That was the bug."""
    settings = Settings()
    assert not should_end_turn(1200.0, "five five five one two", 0.0, "phone", settings)


def test_empty_text_never_ends() -> None:
    settings = Settings()
    assert not should_end_turn(5000.0, "  ", 1.0, "none", settings)
    assert not should_end_turn(5000.0, "", 1.0, "phone", settings)


def test_digit_patience_beats_high_p_complete() -> None:
    """Digit patience runs before p_complete so a high score cannot cut a phone."""
    settings = Settings()
    assert not should_end_turn(300.0, "five", 0.99, "phone", settings)
    assert not should_end_turn(700.0, "five five five", 0.99, "phone", settings)
    assert not should_end_turn(700.0, "march third nineteen ninety", 0.99, "dob", settings)


def test_phone_700ms_holds_open_question_800ms_ends() -> None:
    settings = Settings()
    assert not should_end_turn(700.0, "five five five", 0.0, "phone", settings)
    assert should_end_turn(800.0, "what time do you open", 0.3, "none", settings)


def test_digit_hard_ceiling_at_2000() -> None:
    settings = Settings()
    assert not should_end_turn(1999.0, "five five five", 0.0, "phone", settings)
    assert should_end_turn(2000.0, "five five five", 0.0, "phone", settings)


def test_non_digit_hard_ceiling() -> None:
    settings = Settings()
    assert should_end_turn(1200.0, "book tuesday", 0.0, "none", settings)


def test_high_p_complete_after_200ms_on_open_slot() -> None:
    settings = Settings()
    assert not should_end_turn(199.0, "book tuesday", 0.99, "none", settings)
    assert should_end_turn(200.0, "book tuesday", 0.99, "none", settings)


def test_mid_p_complete_after_500ms() -> None:
    settings = Settings()
    assert not should_end_turn(499.0, "book tuesday", 0.5, "none", settings)
    assert should_end_turn(500.0, "book tuesday", 0.5, "none", settings)


def test_default_800ms_when_nothing_says_more_is_coming() -> None:
    settings = Settings()
    assert not should_end_turn(799.0, "book tuesday", 0.3, "none", settings)
    assert should_end_turn(800.0, "book tuesday", 0.3, "none", settings)


def test_a_sentence_left_hanging_waits_for_the_ceiling() -> None:
    settings = Settings()
    assert answer_complete("my name is", "patient_name") == 0.0
    assert not should_end_turn(1100.0, "my name is", 0.0, "patient_name", settings)
    assert should_end_turn(1200.0, "my name is", 0.0, "patient_name", settings)


def test_a_whole_phone_number_ends_at_once() -> None:
    settings = Settings()
    said = "two one two five five five zero one four seven"
    assert answer_complete(said, "phone") == 1.0
    assert should_end_turn(200.0, said, 1.0, "phone", settings)
    assert answer_complete("two one two", "phone") == 0.0
    assert answer_complete("two one two", "phone", digits=3) == 1.0


@pytest.mark.parametrize(
    ("text", "slot", "score"),
    [
        ("yes please", "confirm", 1.0),
        ("no", "confirm", 1.0),
        ("no make it ten thirty", "confirm", 0.3),
        ("next tuesday", "date", 0.6),
        ("january fifth", "date", 0.6),
        ("at three in the afternoon", "time", 0.6),
        ("ten", "time", 0.3),
        ("doctor", "doctor", 0.0),
        ("doctor nia okonkwo", "doctor", 0.6),
        ("i'd like to", "none", 0.0),
        ("i can't breathe and", "phone", 0.9),
        ("no that's all thank you", "none", 0.9),
        ("i want to cancel my appointment", "none", 0.6),
        ("i'd like to see doctor khan on friday at ten in the morning", "none", 0.6),
        # A doctor or a day often follows, so this one waits.
        ("i'd like to book an appointment", "none", 0.3),
        ("i need to see a doctor", "none", 0.3),
        ("i need to see doctor", "none", 0.0),
        ("", "confirm", 0.0),
    ],
)
def test_completeness_depends_on_the_question(text: str, slot: str, score: float) -> None:
    assert answer_complete(text, slot) == score


def test_digit_skips_default_800_after_patience() -> None:
    settings = Settings()
    assert not should_end_turn(1300.0, "five five five", 0.0, "phone", settings)


def test_session_expected_slot_default_is_none(harness: Harness) -> None:
    assert harness.session.expected_slot == "none"
    harness.session.expected_slot = "phone"
    assert harness.session.expected_slot == "phone"
    settings = Settings()
    assert not should_end_turn(800.0, "five", 0.0, harness.session.expected_slot, settings)


async def test_turn_end_latches_until_next_speech(harness: Harness) -> None:
    emitted: list[EventKind] = []

    async def forward(event: Event) -> None:
        emitted.append(event.kind)

    handler = EndpointHandler(
        session=harness.session,
        settings=harness.settings,
        metrics=harness.metrics,
        scorer=TurnScorer.unavailable(timeout_ms=20),
        forward=forward,
    )
    handler.note_text("book tuesday")
    first = await handler.evaluate_silence(800.0)
    second = await handler.evaluate_silence(900.0)
    assert first is not None
    assert first.kind is EventKind.TURN_END
    assert second is None
    assert handler.turn_ends == 1
    assert emitted == [EventKind.TURN_END]
    handler.note_speech()
    handler.note_text("book tuesday")
    third = await handler.evaluate_silence(800.0)
    assert third is not None
    assert handler.turn_ends == 2


async def test_timeout_zeroes_p_complete_and_silence_still_ends(harness: Harness) -> None:
    settings = harness.settings.model_copy(
        update={"turn_model_enabled": True, "turn_timeout_ms": 20}
    )
    handler = EndpointHandler(
        session=harness.session,
        settings=settings,
        metrics=harness.metrics,
        scorer=TurnScorer.stub(timeout_ms=20, score=0.99, sleep_s=0.2),
    )
    handler.note_text("book tuesday")
    ended = await handler.evaluate_silence(800.0)
    assert ended is not None

    assert counter_value(harness.metrics.turn_model_timeouts) == 1.0


def _heard(harness: Harness, frame: int, *, speech: bool) -> Event:
    return harness.session.create_event(EventKind.AUDIO, {"speech": int(speech)}, frame_index=frame)


def _handler(harness: Harness, seen: list[Event]) -> EndpointHandler:
    async def forward(event: Event) -> None:
        seen.append(event)

    return EndpointHandler(
        session=harness.session,
        settings=harness.settings,
        metrics=harness.metrics,
        scorer=TurnScorer.unavailable(timeout_ms=20),
        forward=forward,
    )


async def test_silence_is_counted_in_audio_frames(harness: Harness) -> None:
    seen: list[Event] = []
    handler = _handler(harness, seen)
    await handler(_heard(harness, 100, speech=True))
    handler.note_text("book tuesday")
    for frame in range(101, 140):
        await handler(_heard(harness, frame, speech=False))
    assert seen == []
    await handler(_heard(harness, 140, speech=False))
    assert [event.kind for event in seen] == [EventKind.TURN_END]
    assert seen[0].payload["silence_ms"] == 800
    assert harness.session.turn_id == 1


async def test_speech_without_words_still_releases_the_line(harness: Harness) -> None:
    seen: list[Event] = []
    handler = _handler(harness, seen)
    await handler(_heard(harness, 0, speech=True))
    for frame in range(1, 90):
        await handler(_heard(harness, frame, speech=False))
    assert [event.payload["reason"] for event in seen] == ["no_text"]
    assert harness.session.turn_id == 0


@pytest.mark.parametrize(("pause", "cut_offs"), [(20, 1.0), (200, 0.0)])
async def test_words_right_after_a_turn_ended_count_as_cutting_in(
    harness: Harness, pause: int, cut_offs: float
) -> None:
    handler = _handler(harness, [])
    await handler(_heard(harness, 100, speech=True))
    handler.note_text("book tuesday")
    for frame in range(101, 141):
        await handler(_heard(harness, frame, speech=False))
    await handler(_heard(harness, 140 + pause, speech=True))
    assert counter_value(harness.metrics.early_cutoff) == cut_offs


@pytest.mark.parametrize(
    ("text", "digits", "ends"),
    [
        ("five five five zero one", 10, False),
        ("my number is five five five zero one", 10, False),
        ("two one six five five five one three eight", 10, True),
        # Ten words, though not all of them can be read as digits.
        ("he won six five by five your one three eight", 10, True),
        ("three five", 3, True),
        ("i want to speak to a person", 10, True),
    ],
)
def test_a_misheard_number_does_not_wait_two_seconds(text: str, digits: int, ends: bool) -> None:
    settings = Settings()
    score = answer_complete(text, "phone", digits=digits)
    assert not should_end_turn(990.0, text, score, "phone", settings) or score == 1.0
    assert should_end_turn(1000.0, text, score, "phone", settings) is ends
