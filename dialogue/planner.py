"""Compose what the agent says from state and templates. Code owns every value spoken."""

from __future__ import annotations

import re
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from dialogue.guards import open_question
from dialogue.slots import BOOKING_INTENTS, DialogueState, SlotValue, confirmed_only
from dialogue.templates import TemplateCatalog, load_templates
from models.llm_client import LlmClient, LlmError
from nlp.say import say_date, say_doctor, say_list, say_phone, say_time, say_when
from nlp.tn import TnContext, normalize_for_tts
from pipeline.metrics import StageMetrics
from pipeline.session import Session
from server.config import Settings
from tools.calendar import Opening, Visit

_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")

# Questions a rewording cannot make wrong. Never a readback, a safety line, or a fact.
PARAPHRASABLE = frozenset({"ask_slot", "ask_intent", "ask_more"})

_VOICED = frozenset({"patient_name", "phone", "doctor", "date", "time"})

_BAD_VALUE = (
    ("date is in the past", "bad_date_past"),
    ("date", "bad_date"),
    ("time must land", "bad_time_grid"),
    ("time", "bad_time"),
    ("phone", "bad_phone"),
    ("doctor", "bad_doctor"),
)


class ParaphraseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)


def fill_template(text: str, values: dict[str, str]) -> str:
    """Substitute values. Missing keys become empty strings."""

    def repl(match: re.Match[str]) -> str:
        return values.get(match.group(1), "")

    filled = _PLACEHOLDER.sub(repl, text)
    return re.sub(r"\s+", " ", filled).strip()


def compose(
    state: DialogueState,
    settings: Settings,
    now: datetime,
    *,
    catalog: TemplateCatalog | None = None,
    short: bool = False,
) -> tuple[str, str]:
    """Template id and finished sentence for the state's last action."""
    loaded = catalog if catalog is not None else load_templates()
    today = now.date()
    action = state.last_action or "say_greeting"
    template_id = (state.last_template or loaded.require_action(action).id).split(":")[0]
    values = _slot_values(state, today)
    values |= {
        "clinic": settings.clinic_name,
        "emergency_number": settings.emergency_number,
        "crisis_number": settings.crisis_number,
        "faq": state.faq_reply,
        "notice": notice_text(state, loaded, today),
        "unfinished": loaded.phrase["unfinished"] if state.intent in BOOKING_INTENTS else "",
        "question": question(state, loaded, today, short=short),
        "readback": _readback(state, loaded, today),
        "openings": _openings(state, loaded, today),
        "visits": _visits(state, loaded, today),
        "done": _done(state, loaded, today),
        "callback": _callback(state, loaded, today),
    }
    text = loaded.require_action(action).text
    if action == "urgent_message":
        if state.urgency == "crisis":
            text = loaded.phrase["crisis_line"]
        elif state.last_guard == "none":
            text = loaded.phrase["seek_emergency_again"]
    elif action == "handoff" and "phone" not in state.slots:
        notice = values["notice"]
        text = notice if notice.endswith("?") else f"{notice} {loaded.phrase['callback_ask']}"
    return template_id, fill_template(text, values)


def question(
    state: DialogueState, catalog: TemplateCatalog, today: date, *, short: bool = False
) -> str:
    """The open question, after one sentence on why it is being asked again."""
    notice = notice_text(state, catalog, today)
    if notice.endswith("?"):
        return notice
    if state.state_id == "CONFIRM" and state.last_action == "resume":
        return _readback(state, catalog, today)
    slot = _asked_slot(state)
    ask = catalog.ask[slot]
    asked_before = state.attempts.get(slot, 0) >= 2
    text = ask.short if short else (ask.again if asked_before else ask.first)
    return f"{notice} {text}".strip()


def _asked_slot(state: DialogueState) -> str:
    if state.state_id == "CONFIRM":
        return "confirm"
    if state.state_id == "CLOSE":
        return "more"
    if state.state_id == "HANDOFF":
        return "phone"
    if state.intent not in BOOKING_INTENTS:
        if state.last_action in {"say_faq", "say_faq_refuse"} or state.request_no > 0:
            return "more"
        if not state.slots or state.state_id == "COLLECT_INTENT":
            return "intent"
    slot = open_question(state)
    return "continue" if slot == "intent" and state.intent in BOOKING_INTENTS else slot


def expected_answer(state: DialogueState) -> tuple[str, str]:
    """Slot the next answer should fill, and the hotword list that helps hear it."""
    action = state.last_action
    checks_number = action == "handoff" and "phone" in state.slots
    if action in {"ask_emergency", "offer_human"} or state.state_id == "CONFIRM" or checks_number:
        return "confirm", "confirm"
    if action == "reoffer":
        return "time", "time"
    if action == "ask_which":
        return "date", "date"
    if action == "not_found":
        return "patient_name", "patient_name"
    if action == "ask_change":
        return "none", "date"
    if action == "say_greeting" or state.state_id in {"CLOSE", "URGENT"}:
        return "none", "greet"
    slot = _asked_slot(state)
    if slot == "continue":
        return "confirm", "confirm"
    if slot == "visit":
        return "date", "date"
    return (slot, slot) if slot in _VOICED else ("none", "greet")


def ends_call(state: DialogueState) -> bool:
    """Hang up after this sentence has played."""
    if state.last_action == "handoff_asr":
        return "phone" in state.slots
    return state.last_action in {
        "say_goodbye",
        "hang_up_quiet",
        "handoff_done",
        "handoff_unsure",
        "handoff_no_phone",
    }


def notice_text(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    if state.notice.startswith("why_"):
        return catalog.phrase[state.notice]
    kind, _, detail = state.notice.partition(":")
    if kind == "phone_digits":
        return catalog.phrase[f"phone_part_{detail}"]
    if kind == "phone_guess":
        return fill_template(catalog.phrase["phone_guess"], {"digits": " ".join(detail)})
    if kind in {"doctor_candidates", "date_choices"}:
        first, _, second = detail.partition("|")
        if kind == "doctor_candidates":
            return fill_template(catalog.phrase["which_doctor"], {"first": first, "second": second})
        return fill_template(
            catalog.phrase["which_date"],
            {"first": say_date(first, today), "second": say_date(second, today)},
        )
    if kind == "name":
        return detail
    for prefix, phrase in _BAD_VALUE:
        if state.notice.startswith(prefix):
            return catalog.phrase[phrase]
    return ""


def _slot_values(state: DialogueState, today: date) -> dict[str, str]:
    raw = {key: item.value for key, item in state.slots.items()}
    return {
        "patient_name": raw.get("patient_name", ""),
        "phone": say_phone(raw.get("phone", "")),
        "doctor": say_doctor(raw.get("doctor", "")),
        "date": say_date(raw["date"], today) if "date" in raw else "",
        "time": say_time(raw["time"]) if "time" in raw else "",
    }


def _visit_values(visit: Visit | None, today: date) -> dict[str, str]:
    if visit is None:
        return {}
    return {
        "visit_doctor": visit.doctor_id,
        "visit_when": say_when(visit.start_iso, today),
    }


def _readback(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    phrase = catalog.phrase.get(f"confirm_{state.intent}", "")
    values = _slot_values(state, today) | _visit_values(state.visit, today)
    doctor = state.slots.get("doctor")
    if doctor is not None and state.visit is not None and doctor.value != state.visit.doctor_id:
        values["new_doctor"] = f" with {say_doctor(doctor.value)}"
    return fill_template(phrase, values)


def _done(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    phrase = catalog.phrase.get(state.last_template, "")
    visit = state.last_visits[0] if state.last_visits else None
    return fill_template(phrase, _visit_values(visit, today))


def _visits(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    shown = state.visits or state.last_visits
    if not shown:
        return catalog.phrase["no_visits"]
    items = [f"{say_when(item.start_iso, today)} with {item.doctor_id}" for item in shown[:3]]
    prefix = "a visit on " if len(items) == 1 else ""
    if state.last_action == "say_visits" and len(shown) > 1:
        prefix = f"{len(shown)} visits: "
    return prefix + say_list(items, "and")


def _openings(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    doctor = state.slots.get("doctor")
    named = doctor is not None and doctor.value.startswith("Dr")
    values = {"with_doctor": f" with {doctor.value}" if named and doctor is not None else ""}
    if not state.openings:
        return fill_template(catalog.phrase["no_openings"], values)
    values["choices"] = say_list([*_opening_names(state.openings, today)])
    return fill_template(catalog.phrase["openings"], values)


def _opening_names(openings: tuple[Opening, ...], today: date) -> list[str]:
    """Say a shared day once: "Tuesday, March 10 at 2 PM, 2:30 PM, or 4 PM"."""
    names: list[str] = []
    previous = ""
    for item in openings:
        day = item.start_iso[:10]
        full = say_when(item.start_iso, today)
        names.append(full.rsplit(" at ", 1)[1] if day == previous else full)
        previous = day
    return names


def _callback(state: DialogueState, catalog: TemplateCatalog, today: date) -> str:
    key = "callback_known" if "phone" in state.slots else "callback_ask"
    return fill_template(catalog.phrase[key], _slot_values(state, today))


def request_summary(state: DialogueState) -> str:
    """The request so far, for the person who calls back. Names and numbers have their own field."""
    if state.intent not in BOOKING_INTENTS:
        return ""
    parts = [str(state.intent)]
    parts += [
        f"{key} {state.slots[key].value}"
        for key in ("doctor", "date", "time")
        if key in state.slots
    ]
    if state.visit is not None:
        parts.append(f"visit {state.visit.doctor_id} {state.visit.start_iso[:16]}")
    return ", ".join(parts)


def readback_heard(text: str, played: str) -> bool:
    """Did the caller hear the whole readback before interrupting?

    ``played`` is the acked prefix in spoken form. The closing question itself
    may be cut off: people often answer before it ends.
    """
    spoken = normalize_for_tts(text, TnContext())
    details = re.split(r"(?<=\.)\s+(?=[A-Z][^.]*\?$)", spoken)[0]
    return len(played.strip()) >= 0.95 * len(details)


def required_surface_forms(slots: dict[str, str], context: TnContext) -> set[str]:
    """TN forms that a paraphrase must still contain."""
    forms: set[str] = set()
    for key in ("doctor", "date", "time", "phone", "appointment_id"):
        value = slots.get(key, "").strip()
        if not value:
            continue
        spoken = normalize_for_tts(value, context)
        if spoken:
            forms.add(spoken.casefold())
    return forms


async def speak(
    template_id: str,
    *,
    fallback: str,
    settings: Settings,
    llm: LlmClient | None,
    paraphrase: bool = False,
    slots: dict[str, SlotValue] | None = None,
    metrics: StageMetrics | None = None,
    catalog: TemplateCatalog | None = None,
    session: Session | None = None,
) -> str:
    """Optionally reword ``fallback``. Any model failure or lost value speaks the template."""
    loaded = catalog if catalog is not None else load_templates()
    template = fallback if fallback else loaded.text_for_id(template_id, fallback)
    if not paraphrase or llm is None or not llm.available:
        return template
    if session is not None and session.tracer is not None:
        session.turn_span.mark(session.tracer, "llm_ttft")
    try:
        payload = await llm.complete_json(
            f"Paraphrase in under {settings.paraphrase_max_chars} characters: {template}",
            ParaphraseSchema,
            speaking=True,
        )
    except LlmError:
        return template
    text = str(payload.get("text", "")).strip()
    if not text or len(text) > settings.paraphrase_max_chars:
        if metrics is not None:
            metrics.planner_paraphrase_discard.labels(reason="length").inc()
        return template
    context = TnContext(spell_name=False, digit_mode=False, confirm=False)
    needed = required_surface_forms(confirmed_only(slots or {}), context)
    spoken_para = normalize_for_tts(text, context).casefold()
    if any(form not in spoken_para for form in needed):
        if metrics is not None:
            metrics.planner_paraphrase_discard.labels(reason="missing_slot").inc()
        return template
    return text
