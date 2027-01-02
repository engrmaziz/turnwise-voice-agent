# Architecture

Turnwise answers a clinic's phone from a browser page. It runs in one process and
calls no outside service. Rules decide everything that can hurt somebody: what was
asked for, which slot, which day, whether it is an emergency, and what is written to
the calendar. A language model is optional, and may only guess what an unusual
sentence is asking for.

Settings are in [CONFIGURATION.md](CONFIGURATION.md), operation in [RUN.md](RUN.md),
and measured numbers in [results/spoken_calls.md](results/spoken_calls.md).

## One call

```mermaid
flowchart LR
  Mic[Browser microphone] -->|PCM16 over WebSocket| audio_in
  audio_in --> vad
  vad --> asr & endpoint & barge & emotion
  asr -->|partial words| endpoint & barge
  endpoint -->|turn end| asr
  asr -->|final words| nlu
  nlu --> fusion --> dialogue
  dialogue <--> tools[(SQLite calendar, FAQ, handoff)]
  dialogue --> chunker --> tts_norm --> audio_out
  audio_out -->|PCM16, 20 ms frames| Speaker[Browser speaker]
  Speaker -->|play ack| audio_out
  barge -->|new generation| dialogue & chunker & audio_out
```

Each box between microphone and speaker is a stage: one asyncio task with a bounded
inbox (`pipeline/stage.py`). A call has its own twelve stages. The models are shared
pools, because loading one per call would not fit in memory.

| Stage | Does | Model |
|---|---|---|
| `audio_in` | Brings 8, 16, or 48 kHz to 16 kHz once | none |
| `vad` | Marks speech, keeps 500 ms from before it, notices a silent line | Silero VAD, ONNX |
| `asr` | Turns up quiet voices, streams words, pulled toward names and phrases that fit the open question. Listens twice to a phone number | Zipformer, sherpa-onnx; Parakeet CTC, ONNX |
| `endpoint` | Decides the caller has finished | rules; a small classifier is optional |
| `barge` | Decides the caller is interrupting | rules |
| `nlu` | Turns words into a request and typed values | rules; a small student model is optional |
| `emotion`, `fusion` | Notice a frustrated caller and offer a person | rules; the audio model is off |
| `dialogue` | Moves the state machine, calls the calendar | table; Ollama is optional |
| `chunker`, `tts_norm` | Cut a reply into sentences and write numbers as words | rules |
| `audio_out` | Speaks, paced to real time, 300 ms ahead | Piper |

## Interruption

Every event carries `(session_id, turn_id, generation)`. An interruption adds one to
the generation and cancels what is being said. A stage drops any event from an older
generation, so nothing has to be recalled from a queue ([ADR-002](adr/ADR-002-generation-cancellation.md)).
The words that interrupted belong to the new turn, so their audio is carried over to it.

An interruption needs 250 ms of speech and words that are more than "mm-hm".
`okay` counts as an answer when a yes-or-no question is open. The browser cancels
echo, and says in its hello message whether that is really on. When it is not, the
microphone is ignored while the agent speaks, so the agent cannot interrupt itself.

What the caller heard is known from the browser's play acknowledgements. A yes to a
readback that was cut short does not book.

## When a turn ends

Waiting too long feels slow and cutting in feels rude, so the wait depends on the
question (`nlp/complete.py`, `pipeline/stages/endpoint.py`):

| Heard | Wait |
|---|---|
| A complete answer: ten digits, "yes", "I can't breathe" | 200 ms |
| Reads as an answer: "Tuesday at ten", "cancel my appointment" | 500 ms |
| Nothing either way, or a detail may follow: "book an appointment" | 800 ms |
| As many words as a number has digits, one of them misheard | 1000 ms |
| Mid-sentence: "my name is" | 1200 ms |
| Part of a phone number | 2000 ms |

The recognizer works in 320 ms steps and holds back the last word until more sound comes.
After 160 ms of quiet it is asked for everything at once, so the rules above judge the whole
sentence and its text is ready when the turn ends. If the caller goes on, the recognizer
starts over from the first sound of the sentence, because words after an early finish are
misheard more often.

## From sounds to values

The recognizer is small and makes mistakes. The dialogue never stores what it wrote.
`nlp/grounding.py` turns each answer into a typed value or into nothing:

- **Phone:** exactly ten digits. `nlp/phone_number.py` gives each word its possible
  digits with a cost and takes the cheapest reading of the right length, unless two are
  close. A number that fails is taken in parts, and a merged double becomes a
  question: "Was that 6 6 3?"
- **Doctor:** a name on the roster, matched by sound. Two close names become a question.
  `data/doctors.txt` can list what the recognizer writes for a hard name.
- **Day and time:** a date and a clinic time, resolved in the clinic's time zone.
- **Name:** kept as heard, read back, and matched by sound on later calls.

Everything is read back before it is written. A yes covers only the values that were
spoken, and only if the sentence was played to the end.

## The state machine

`dialogue/transitions.toml` holds every transition as state, event, guard, action, and
next state. The first row whose guard passes wins, and an event with no row changes
nothing. `python -m dialogue.diagram` writes the table into
[appendix C](plan/11_appendices.md); a test fails when the two differ.

Actions return a new state. They do not speak, read, or write. The stage in
`pipeline/stages/dialogue.py` does that: it looks up openings, offers the nearest ones
when a time is taken, writes, and records requests for a person.

Three failed tries at one question hand the call to a person. So does a broken
calendar, three turns that could not be heard, or asking for one. A request for a
person is a row in the database, and a webhook post if one is set. The caller hears the
callback number first and can correct it. A number nobody said yes to is kept, but the
note, the webhook, and the agent all say that it is not confirmed.

Emergency words are checked before anything else, in every state, by a list
(`nlp/urgent.py`). The list errs on the safe side: "I had chest pain last year" also gets
the emergency line, and the caller can say it is not an emergency. Talk of suicide gets
the crisis line instead of 911. Two nets sit behind the list. A sentence with a warning
word in it, such as "numb" or "suddenly", and no request gets one question: "Are you having
a medical emergency right now?" A first sentence that cannot be placed at all is answered
with what to do in an emergency, and then the menu.

## The calendar

SQLite in WAL mode, one file. Three rules keep it right (`tools/calendar.py`):

- A slot has a version. A booking names the version it was offered, and fails if
  somebody took the slot in between. The caller is then offered the nearest openings.
- A write has a key made from the call and the request. Trying again after a timeout
  returns the first result instead of booking twice.
- A move takes the new slot and frees the old one in one transaction.

Finding a visit needs the exact phone number and a name that sounds right. When it is
not found the agent does not say which of the two was wrong.

Slots are generated from clinic hours. `TURNWISE_CLINIC_SCHEDULE_SEED=false` turns that
off for a clinic whose slots come from another system.

## Getting in and what is kept

- A call needs a shared token, compared in constant time. The server refuses to start
  on a network address without one.
- Browsers send the page's origin, and other sites are refused unless listed.
- `/metrics` needs its own bearer token when one is set.
- Names and numbers are hashed in logs, with a key only the clinic has. Recognized words
  are never logged. Spans carry ids and timings only.
- Audio is not stored. Visits, people, and callback requests are deleted after 90 days.

The database file is readable only by its owner, but it is not encrypted.

## When something breaks

| What | What happens |
|---|---|
| A speech model is missing | With `TURNWISE_REQUIRE_MODELS=true` the server stops and names it. `/ready` is 503 otherwise |
| Speech detection fails | Loudness is used instead, and tried again later |
| Recognition times out | "Sorry, I didn't catch that", and a person after three in a row |
| Speech synthesis fails twice | A cached apology, then goodbye |
| Calendar slow | "One moment", then one retry with the same key |
| Calendar down | The caller is told, and a person is asked to call back |
| Ollama down or slow | Its guess is skipped. Rules and templates carry on |
| Webhook down | The database row stays, and a counter goes up |
| One stage crashes | The call is hung up with an error code and its line is freed |
| The machine cannot keep up | After about four seconds the call is closed rather than falling behind |

## The wire

`/v1/audio` is a binary WebSocket. The first byte says what follows.

| Byte | From | Body |
|---|---|---|
| `0x01` | client | uint32 length, then JSON hello: `session_id`, `sample_rate_hz`, `frame_samples`, `aec`, `ns`, `token` |
| `0x02` | both | uint32 frame index, then PCM16, 20 ms |
| `0x03` | client | uint32 length, then JSON `{stream, frame_index}`: this frame started playing |
| `0x04` | client | hang up |
| `0x05` | server | uint32 next frame index: the caller interrupted, drop audio that has not played |
| `0x06` | server | uint32 length, then JSON captions and state for the page |

`GET /health` says the process is alive, `GET /ready` that it can take a call,
`GET /metrics` is for Prometheus, and `GET /` is the call page.

## Metrics

`pipeline/metrics.py` defines them with their help text, and the Grafana dashboard in
`infra/grafana` shows the ones an operator acts on. The two to watch:
`turnwise_ttfa_seconds`, from the end of the caller's turn to the first sound the
browser played, and `turnwise_handoff_total`, by reason.
