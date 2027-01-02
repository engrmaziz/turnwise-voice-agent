# ADR-015: Rules first, trained models off by default

- Status: Accepted
- Date: 2026-12-28

## Context

Phase 4 and 5 trained a turn classifier and a small student for requests and slots. The
student scored 0.72 slot F1 on recognizer text ([phase5.md](../results/phase5.md)), and its
weights are not published with the repository. A fresh clone ran without either and
understood nothing. The language model was worse as an authority: it can be slow, absent,
or sure of something false.

## Decision

Typed parsers and phrase rules do the work and need no weights. The student and the turn
classifier can be turned on, and then add a guess where the rules found nothing. Ollama may
name the request in an unusual sentence. No model fills a slot, picks a slot in the
calendar, decides an emergency, or changes a request that is under way.

## Consequences

- A fresh clone behaves the same as the measured system.
- The parsers know this recognizer's habits: "or" for four, "then" for ten, "rischedule".
  Another recognizer needs them measured again, which `evals/spoken/entities.py` does.
- Phrases nobody thought of are asked about again, and after three tries reach a person.
- English only.
