"""Spoken NLU stage: rules, then the small model for intent, then typed grounding for slots."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import structlog
from opentelemetry.trace import get_current_span

from models.nlu_pool import NluHypothesis, NluScorer, NluUnavailableError
from nlp.disfluency import SlotSpan, apply_repairs
from nlp.grounding import ground
from nlp.hotwords import load_heard_as, load_roster
from nlp.intent_rules import rule_intent
from nlp.nlu_features import tokenize
from pipeline.event import Event, EventKind, JsonValue
from pipeline.metrics import StageMetrics
from pipeline.session import Session
from server.config import Settings

_LOG = structlog.get_logger("pipeline.stages.nlu")

Forward = Callable[[Event], Awaitable[None]]


class NluHandler:
    """One instance per call.

    A missing or slow model costs the tagger's hints, not the turn: request
    phrases and typed slot parsers need no weights. ``nlu_ok`` still says
    whether the model answered.
    """

    __slots__ = (
        "_forward",
        "_heard_as",
        "_metrics",
        "_roster",
        "_scorer",
        "_session",
        "_settings",
        "emitted",
    )

    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        scorer: NluScorer,
        metrics: StageMetrics,
        forward: Forward | None = None,
        roster: tuple[str, ...] | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._scorer = scorer
        self._metrics = metrics
        self._forward = forward
        if roster is not None:
            self._roster = roster
            self._heard_as: dict[str, tuple[str, ...]] = {}
        else:
            self._roster = load_roster(Path(settings.doctor_roster_path))
            self._heard_as = load_heard_as(Path(settings.doctor_roster_path))
        self.emitted = 0

    def set_forward(self, forward: Forward) -> None:
        self._forward = forward

    async def __call__(self, event: Event) -> None:
        if event.kind is not EventKind.FINAL:
            return
        spoken = event.payload.get("spoken")
        text = spoken if isinstance(spoken, str) else ""
        started = time.perf_counter()
        try:
            hypo = await self._scorer.predict(text)
        except TimeoutError:
            self._metrics.nlu_reject.inc()
            get_current_span().set_attribute("model", self._scorer.model_name)
            await self._emit(event, nlu_ok=0, hypo=None, spans=(), repairs=0)
            return
        except NluUnavailableError:
            self._metrics.nlu_reject.inc()
            get_current_span().set_attribute("model", self._scorer.model_name)
            await self._emit(event, nlu_ok=0, hypo=None, spans=(), repairs=0)
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._metrics.nlu_seconds.observe(elapsed_ms / 1000.0)
        span = get_current_span()
        span.set_attribute("model", self._scorer.model_name)
        span.set_attribute("latency_ms", elapsed_ms)
        tokens = list(hypo.tokens) if hypo.tokens else tokenize(text)
        tags = list(hypo.tags)
        spans, repairs = apply_repairs(tokens, tags, self._settings)
        if repairs:
            self._metrics.repair_applied.inc()
        await self._emit(event, nlu_ok=1, hypo=hypo, spans=tuple(spans), repairs=repairs)

    async def _emit(
        self,
        event: Event,
        *,
        nlu_ok: int,
        hypo: NluHypothesis | None,
        spans: tuple[SlotSpan, ...],
        repairs: int,
    ) -> None:
        spoken = str(event.payload.get("spoken") or "")
        tagged = {span.slot: span.text for span in spans}
        grounded = ground(
            spoken,
            tagged=tagged,
            expected_slot=self._session.expected_slot,
            now=self._session.now,
            zone=self._session.timezone,
            roster=self._roster,
            settings=self._settings,
            heard_as=self._heard_as,
        )
        if grounded.doctor_candidates:
            self._metrics.disambiguation.inc()
        intent, source, intent_p = self._intent(spoken, hypo)
        self._metrics.intent_source.labels(source=source).inc()
        payload: dict[str, JsonValue] = {
            "spoken": spoken,
            "nlu_ok": nlu_ok,
            "asr_ok": event.payload.get("asr_ok", 1),
            "asr_conf": event.payload.get("asr_conf"),
            "intent": intent,
            "intent_source": source,
            "intent_p": intent_p,
            "slots": json.dumps(grounded.values),
            "doctor_candidates": json.dumps(grounded.doctor_candidates),
            "date_choices": json.dumps(grounded.date_choices),
            "phone_partial": grounded.phone_partial,
            "repairs": repairs,
        }
        tracer = self._session.tracer
        if tracer is not None:
            self._session.turn_span.mark(tracer, "nlu")
        nlu = self._session.create_event(EventKind.NLU, payload, frame_index=event.frame_index)
        self.emitted += 1
        _LOG.info(
            "nlu",
            session_id=self._session.session_id,
            nlu_ok=nlu_ok,
            intent=payload["intent"],
        )
        if self._forward is not None:
            await self._forward(nlu)

    def _intent(self, spoken: str, hypo: NluHypothesis | None) -> tuple[str, str, float]:
        ruled = rule_intent(spoken)
        if ruled:
            return ruled, "rules", 1.0
        if hypo is None:
            return "", "none", 0.0
        if hypo.intent_confidence < self._settings.nlu_min_intent_confidence:
            return "", "low_confidence", hypo.intent_confidence
        return hypo.intent, "model", hypo.intent_confidence
