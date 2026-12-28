# Turnwise

A voice agent that answers a clinic's phone. Callers book, move, cancel, or check a visit by
talking, and can interrupt it at any time. It runs on one ordinary machine with no GPU and
calls no outside service.

[![ci](https://github.com/engrmaziz/turnwise-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/engrmaziz/turnwise-voice-agent/actions/workflows/ci.yml)

> **Agent:** Let me check that. Dr. Khan on Tuesday, March 10 at 10 AM, for Ada Lovelace, phone
> number 555-010-0123. Shall I book it?<br>
> **Caller:** No, make it ten thirty.<br>
> **Agent:** Let me check that. Dr. Khan on Tuesday, March 10 at 10:30 AM, for Ada Lovelace,
> phone number 555-010-0123. Shall I book it?<br>
> **Caller:** Yes.<br>
> **Agent:** You're booked with Dr. Khan on Tuesday, March 10 at 10:30 AM. Is there anything
> else I can help with?

## The problem

A front desk loses calls when everyone is busy, and a wrong booking costs more than a missed
one. So the bar for an agent is not a pleasant conversation. It is that the calendar is right
afterward, an emergency is never treated as small talk, and a caller who gets stuck reaches a
person.

Language models are good at conversation and unreliable at exactly those three things. Small
local speech models mishear: "four six three" becomes "or six three", and "reschedule"
becomes "rischedule". Turnwise is built around both facts.

## Try it

You need Python 3.11, [uv](https://docs.astral.sh/uv/), a browser, and headphones.

```bash
git clone https://github.com/engrmaziz/turnwise-voice-agent
cd turnwise-voice-agent
make setup   # libraries, checked model files, a .env with fresh secrets
make run     # http://localhost:8000, with the access token from .env
```

Or with Docker, models included: `python3 scripts/make_env.py && docker compose up --build`,
then <http://localhost:8010>.

[A three-minute demo](docs/demo.md) says what to try. Without a microphone, `make spoken` has a
synthetic caller phone the real server.

## How it works

```mermaid
flowchart LR
  Caller((Caller)) --> VAD[Speech detection<br>Silero]
  VAD --> ASR[Recognition<br>Zipformer]
  ASR --> Turn[End of turn<br>rules]
  Turn --> Values[Typed values<br>parsers]
  Values --> FSM[Dialogue<br>transition table]
  FSM <--> DB[(Calendar<br>SQLite)]
  FSM --> TTS[Speech<br>Piper]
  TTS --> Caller
  ASR -. interruption .-> TTS
  LLM[Ollama, optional] -. may name the request .-> FSM
```

- **Twelve stages for each call**, one asyncio task each, joined by bounded queues. An
  interruption raises a generation number, and every stage drops what belongs to the old one.
- **A table decides.** 81 transitions in a [TOML file](dialogue/transitions.toml) say what
  happens in each state. The language model cannot fill a detail, pick a slot, or write.
- **Nothing raw is stored.** An answer becomes ten digits, a doctor on the roster, a real date,
  or nothing, and then it is asked again.
- **Nothing is written without a yes** to a readback that was played to the end. Slots have
  versions and writes have keys, so two callers cannot get one slot and a retry cannot book twice.
- **Emergency words win** in every state, from a plain list. No model can overrule it.

[Architecture](docs/ARCHITECTURE.md) has the details, including what happens when each part fails.

## SLOs, measured

A synthetic caller phoned the real server and the database judged each call: 128 calls in 5 runs,
on 4 CPUs with no GPU. The caller has another voice, name, number, doctor, and time in every
call, and none of these calls was used to fix the agent.

| Metric | [Target](docs/SLOs.md) | Measured | Met |
|---|---|---|---|
| Did what was asked, quiet line | 90% | [64 of 64, up to six calls at once](docs/results/spoken_calls.md) | Yes |
| Did what was asked, noisy room, 15 dB | none set | [40 of 40](docs/results/spoken_calls.md) | |
| Did what was asked, loud room, 10 dB | 75% | [19 of 24](docs/results/spoken_calls.md) | Yes |
| Wrong booking, move, cancellation, or callback number | 0 | [0 in 128 calls](docs/results/spoken_calls.md) | Yes |
| Reply starts, median | 700 ms | [831 ms quiet, 738 ms noisy, 864 ms loud](docs/results/spoken_calls.md) | **No** |
| Reply starts, 95th percentile | 1200 ms | [1168 ms quiet, 2024 ms noisy, 2180 ms loud](docs/results/spoken_calls.md) | Quiet only |
| Emergency sentence recognized on the first try | all | [188 of 192 quiet, 179 of 192 noisy](docs/results/spoken_calls.md) | **No** |

- **Replies are slower than the target** because the agent waits for the caller to finish. A
  shorter wait cuts people off in the middle of a phone number. Noise makes it wait longer.
- **Four calls at once** had a 95th percentile of 2048 ms on this machine, with the callers
  taking part of the same CPU ([runs](docs/results/spoken_calls.md)). `TURNWISE_WS_MAX_SESSIONS` sets the limit.
- **Most of what fails is phone numbers.** One said once survives whole 49 times in 60 on a quiet
  line ([single answers](docs/results/spoken_calls.md)). That is why every number is read back.

The first version was only measured with stand-in audio
([docs/results/phase10_load.md](docs/results/phase10_load.md)). Those numbers are kept as
history and say nothing about real speech.

## Decisions and what they cost

| Decision | Why | What it costs |
|---|---|---|
| [The table owns the dialogue](docs/adr/ADR-001-fsm-first.md), not a language model | A wrong booking is worse than a stiff sentence | New abilities need new rows, and odd phrasing is asked about again |
| [Judge it by phoning it](docs/adr/ADR-014-judge-by-phoning.md) | The first version passed every scripted test and could not finish one real call | Runs in real time: the numbers above took about an hour |
| [Rules before trained models](docs/adr/ADR-015-rules-before-models.md) | Works from a fresh clone, and each mistake is a line to fix | Tuned to this recognizer and to English |
| [Small models on the CPU](docs/adr/ADR-006-asr-backend.md) | No GPU, no per-minute bill, audio never leaves the machine | More misheard words than a large hosted model, which the parsers have to absorb |
| [One shared token](docs/adr/ADR-016-one-shared-token.md) | Closed by default, nothing to administer | It does not say who is calling |

## What a real clinic would still need

This is a demo with an invented clinic. Before anyone depends on it:

- **Real voices.** Every number here comes from a synthetic caller. Accents, bad lines, and
  people who change their mind mid-sentence will do worse.
- **A phone line.** It answers a browser today.
- **The clinic's own calendar** in place of the SQLite file, and its own check of who is calling.
  Name and phone number are not enough to read out a real visit.
- **A privacy review.** Logs are hashed, audio is not kept, and old records are deleted. The
  database is not encrypted, and nothing here is a HIPAA compliance claim.
- **A clinician** to review the emergency list. It is a safety net and not a triage tool.

The [roadmap](docs/ROADMAP.md) puts these in order.

## Around the code

| Path | What is there |
|---|---|
| `client/` | The call page. No framework and no build step |
| `server/` | HTTP, the WebSocket, access, settings, data retention |
| `pipeline/` | The stages, the queues between them, and metrics |
| `dialogue/`, `nlp/`, `tools/` | The transition table, the parsers, the calendar |
| `models/` | Shared model pools and the lock file with each model's hash |
| `evals/spoken/` | The synthetic caller |
| `docs/` | [Running it](docs/RUN.md), [settings](docs/CONFIGURATION.md), [decisions](docs/adr), [results](docs/results/README.md) |

Every pull request is linted, type checked in strict mode, tested, phoned eight times, and
started from its own container image.

Piper, the speech library, is GPL-3.0-or-later. Anyone who distributes this system with it has
to follow that license. The caller voice used for testing was trained on LibriTTS-R (CC BY 4.0).
