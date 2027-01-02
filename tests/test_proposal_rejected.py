"""The LLM may name an intent from the closed set. It may not supply a value."""

from pathlib import Path

import pytest

from dialogue.proposal import ProposalRejected, parse_proposal, propose_intent
from models.llm_client import LlmClient


def test_a_known_intent_is_accepted() -> None:
    assert parse_proposal({"intent": "book"}) == "book"


def test_a_value_is_rejected() -> None:
    with pytest.raises(ProposalRejected, match="extra field"):
        parse_proposal({"intent": "book", "slots": {"date": "2026-12-20"}})


def test_an_unknown_intent_is_rejected() -> None:
    with pytest.raises(ProposalRejected, match="unknown intent"):
        parse_proposal({"intent": "wire_money"})


@pytest.mark.parametrize("response", ["not json", '{"intent": "wire_money"}', '{"date": "x"}'])
async def test_a_bad_answer_is_no_answer(response: str) -> None:
    rejected: list[int] = []
    llm = LlmClient.stub(timeout_ms=500, response=response)
    assert await propose_intent(llm, "hello", on_reject=lambda: rejected.append(1)) == ""
    assert rejected == [1]
    llm.close()


async def test_no_model_means_no_question_to_it() -> None:
    assert await propose_intent(LlmClient.unavailable(timeout_ms=10), "hello") == ""


def test_this_module_does_not_import_calendar() -> None:
    src = Path("dialogue/proposal.py").read_text(encoding="utf-8")
    imports = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
    assert not any("calendar" in line for line in imports)
