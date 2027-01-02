"""Ask the LLM what a caller wants when neither the rules nor the small model can tell.

It may only pick from the closed intent set. It never supplies a value: names,
dates, times, and numbers come from the caller's own words through typed parsers.
"""

from __future__ import annotations

from collections.abc import Callable

from models.llm_client import LlmClient, LlmError, ProposalSchema
from nlp.nlu_vocab import INTENTS


class ProposalRejected(ValueError):
    """Proposal failed the closed schema."""


def parse_proposal(payload: dict[str, object]) -> str:
    extra = set(payload) - {"intent"}
    if extra:
        raise ProposalRejected(f"extra field {sorted(extra)[0]}")
    parsed = ProposalSchema.model_validate(payload)
    if parsed.intent not in INTENTS:
        raise ProposalRejected("unknown intent")
    return parsed.intent


async def propose_intent(
    llm: LlmClient, spoken: str, *, on_reject: Callable[[], object] | None = None
) -> str:
    """An intent name, or an empty string when the model is absent, late, or wrong."""
    if not llm.available or not spoken.strip():
        return ""
    prompt = (
        "A caller to a medical clinic said something. Pick what they want from this list: "
        f"{', '.join(INTENTS)}. Answer with JSON only. The caller said: {spoken!r}"
    )
    try:
        return parse_proposal(await llm.complete_json(prompt, ProposalSchema, speaking=True))
    except (LlmError, ProposalRejected):
        if on_reject is not None:
            on_reject()
        return ""
