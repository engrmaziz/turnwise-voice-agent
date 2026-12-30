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

A synthetic caller phoned the real server and the database judged each call: 240 calls in 8 runs,
on 4 CPUs with no GPU. The caller has another voice, name, number, doctor, and time in every
call, and none of these calls was used to fix the agent before it was phoned. Real people and
phone lines are harder and have [their own table](#real-people-and-phone-lines). The rows with
noise and pauses were measured just before the changes made for those.

| Metric | [Target](docs/SLOs.md) | Before | Measured now | Met |
|---|---|---|---|---|
| Did what was asked, quiet line | 90% | 62 of 64 | [101 of 104, up to six calls at once](docs/results/spoken_calls.md) | Yes |
| Did what was asked, noisy room, 15 dB | none set | 39 of 40 | [39 of 40](docs/results/spoken_calls.md) | |
| Did what was asked, loud room, 10 dB | 75% | 18 of 24 | [20 of 24](docs/results/spoken_calls.md) | Yes |
| Did what was asked, caller stops for 600 ms in every sentence | none set | 44 of 48 | [44 of 48, the same callers](docs/results/spoken_calls.md) | |
| Wrong booking, move, cancellation, or callback number | 0 | 4 in 128 calls | [0 in 240 calls](docs/results/spoken_calls.md) | Yes |
| Reply starts, median on a quiet line | 700 ms | 831 ms | [455 to 469 ms](docs/results/spoken_calls.md) | Yes |
| Reply starts, 95th percentile | 1200 ms | 1168 ms quiet, 2180 ms loud | [746 to 868 ms quiet, 1018 ms loud](docs/results/spoken_calls.md) | Yes |
| Emergency in words the rules were not tuned on | all | 8 of 224 | [224 of 224 hear about 911 at once or are asked](docs/results/spoken_calls.md) | Yes |
| Everyday sentence sent to 911 or asked about an emergency | none | 0 of 192 | [0 of 192](docs/results/spoken_calls.md) | Yes |

- **Faster replies** come from asking the recognizer for its last word after 160 ms of quiet. It
  used to hold the word back, so every pause was judged too late. A whole request, a goodbye, or a
  number that is already long enough now also waits less. A half sentence waits as long as before.
- **Callers who pause** get the same results as before, not better ones. A first run of 24 looked
  worse, 20 against 24, so 48 more callers phoned both versions ([both runs](docs/results/spoken_calls.md)).
- **Emergencies:** no word list covers every way to say it. Most of the unseen sentences are caught
  because the agent says what to do in an emergency whenever it cannot place what it heard. The
  price is that many everyday sentences hear that line as well ([counts](docs/results/spoken_calls.md)). In the middle of a
  booking it needs a warning word to notice.
- **Most of what fails is a misheard word**, often in a phone number: one said once survives whole
  56 times in 60 on a quiet line ([single answers](docs/results/spoken_calls.md)). That is why
  every number is read back. Callers who get stuck are offered a callback from a person.
- **The first published count was wrong.** It said 0 wrong bookings. Four callers whose
  "reschedule" was heard as "schedule" had ended up with a second visit, and the evaluation did
  not look for that. Both are fixed.

### Real people and phone lines

Recordings of real people, and a simulated phone line and room. Nobody spoke live, and no real
phone line, physical microphone, or browser was used.

| What was tried | Worked | Wrong writes |
|---|---|---|
| Whole calls, a real person says every digit, yes, and no; the sentences are synthetic | [27 of 32](docs/results/people_and_lines.md) | 0 |
| Whole calls over a simulated phone line | [25 of 32](docs/results/people_and_lines.md) | 0 |
| The same over a bad line | [11 of 16](docs/results/people_and_lines.md) | 0 |
| The same from a laptop across a simulated room | [7 of 16](docs/results/people_and_lines.md) | 0 |
| A real person's ten digits, understood the first time | [58 of 110](docs/results/people_and_lines.md) | not saved without a yes |

- **It is not ready for real patients.** About half of the phone numbers said by real people need a
  second try, and some never come through. Those callers are asked to phone the front desk.
- **The first run found a dangerous mistake.** Two callers out of 24 were promised a callback at
  somebody else's number, because the agent gave up asking. A number nobody confirmed is now
  marked as such, for the caller and for the front desk.
- **More rules will not fix it.** Spellings learned from half of the speakers hardly helped the
  other half: 55 right before, 58 after. The recognizer learned English from audiobooks, and the next
  step is one trained on conversations.

The first version was only measured with stand-in audio
([docs/results/phase10_load.md](docs/results/phase10_load.md)). Those numbers are kept as
history and say nothing about real speech.

## Decisions and what they cost

| Decision | Why | What it costs |
|---|---|---|
| [The table owns the dialogue](docs/adr/ADR-001-fsm-first.md), not a language model | A wrong booking is worse than a stiff sentence | New abilities need new rows, and odd phrasing is asked about again |
| [Judge it by phoning it](docs/adr/ADR-014-judge-by-phoning.md) | The first version passed every scripted test and could not finish one real call | Runs in real time: the numbers above took over an hour |
| [Rules before trained models](docs/adr/ADR-015-rules-before-models.md) | Works from a fresh clone, and each mistake is a line to fix | Tuned to this recognizer and to English |
| [Small models on the CPU](docs/adr/ADR-006-asr-backend.md) | No GPU, no per-minute bill, audio never leaves the machine | More misheard words than a large hosted model, which the parsers have to absorb |
| [One shared token](docs/adr/ADR-016-one-shared-token.md) | Closed by default, nothing to administer | It does not say who is calling |

## What a real clinic would still need

This is a demo with an invented clinic. Before anyone depends on it:

- **Live callers.** People have only been heard in recordings of single words and of other phone
  calls. Accents, a physical microphone, and people who change their mind are untested.
- **A phone line.** The line in the results is simulated. It answers a browser today.
- **A better recognizer**, for the reason above.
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
| `evals/spoken/`, `evals/page/` | The synthetic caller, the recordings, the phone line, the page without a browser |
| `docs/` | [Running it](docs/RUN.md), [settings](docs/CONFIGURATION.md), [decisions](docs/adr), [results](docs/results/README.md) |

Every pull request is linted, type checked in strict mode, tested, phoned eight times, and
started from its own container image.

Piper, the speech library, is GPL-3.0-or-later. Anyone who distributes this system with it has
to follow that license. The caller voice used for testing was trained on LibriTTS-R (CC BY 4.0). The
recordings of real people are Speech Commands v2 (Google, CC BY 4.0), MInDS-14 (PolyAI, CC BY 4.0),
and EdAcc (University of Edinburgh, CC BY-SA 4.0). None of their audio is in this repository.
