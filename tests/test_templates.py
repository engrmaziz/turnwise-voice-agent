"""Every FSM action has a template. Missing keys fail at load."""

from pathlib import Path

import pytest

from dialogue.actions import ACTIONS
from dialogue.planner import compose
from dialogue.slots import BOOK_REQUIRED, DialogueState, SlotValue
from dialogue.templates import load_templates
from server.config import Settings
from tests.fsm_helpers import NOW


def test_every_action_has_a_template() -> None:
    catalog = load_templates()
    assert set(catalog.by_action) == set(ACTIONS)
    for action in ACTIONS:
        tmpl = catalog.require_action(action)
        assert tmpl.text.strip()


def test_missing_action_fails_load(tmp_path: Path) -> None:
    src = Path("dialogue/templates.toml").read_text(encoding="utf-8")
    src = src.replace('[ask_change]\nid = "ask_change"\ntext = "Okay. What should I change?"\n', "")
    path = tmp_path / "templates.toml"
    path.write_text(src, encoding="utf-8")
    with pytest.raises(ValueError, match="missing template"):
        load_templates(path)


def test_unknown_action_fails_load(tmp_path: Path) -> None:
    src = Path("dialogue/templates.toml").read_text(encoding="utf-8")
    src += '\n[not_an_action]\nid = "x"\ntext = "nope"\n'
    path = tmp_path / "templates.toml"
    path.write_text(src, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown template"):
        load_templates(path)


def test_no_action_leaves_an_unfilled_brace() -> None:
    values = {
        "patient_name": "Ada Lovelace",
        "phone": "5550100123",
        "doctor": "Dr. Patel",
        "date": "2026-12-15",
        "time": "15:00",
    }
    state = DialogueState(
        intent="book", slots={key: SlotValue(value=value) for key, value in values.items()}
    )
    for action in ACTIONS:
        _, text = compose(state.model_copy(update={"last_action": action}), Settings(), NOW)
        assert text, action
        assert "{" not in text, action
        assert "  " not in text, action


def test_every_question_can_be_asked_three_ways() -> None:
    catalog = load_templates()
    assert set(catalog.ask) >= {*BOOK_REQUIRED, "intent", "visit", "more", "confirm", "continue"}
    for wording in catalog.ask.values():
        assert wording.first.endswith(("?", "."))
        assert wording.again
        assert wording.short.endswith("?")


def test_a_person_is_offered_as_a_question() -> None:
    assert load_templates().require_action("offer_human").text.endswith("?")
