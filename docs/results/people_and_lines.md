# Real people, a phone line, and the page's microphone

[spoken_calls.md](spoken_calls.md) has the calls by a clean synthetic voice. This page has what
is harder: recordings of real people, a simulated phone line and room, and the call page's own
microphone code. Nobody spoke live, no real phone line or physical microphone was used, and no
browser ran. The agent does clearly worse here, and it is not ready for real patients.

Machine: x86_64, 4 CPUs, no GPU. Date: 2026-12-30.

## Recordings of real people

Speakers are split in two halves by a hash. The parser rules were written from the first half,
and the counts below are from speakers of the second half that no rule was checked on before.

| Said | Speakers | Version before | Now | Taken for something else now |
|---|---|---|---|---|
| "Yes" | 240 | 231 right | 233 right | 0 |
| "No" | 240 | 232 right | 229 right | 0 |
| Area code | 110 | 78 right | 76 right | 1 |
| Ten-digit number, all of it | 110 | 55 right | 58 right | 3 |

"Yes", "no", and the digits come from Google Speech Commands. A phone number is ten clips of one
person joined with short gaps, so it is not continuous speech. Everybody read words off a screen
one at a time, on their own microphone.

**About half of the phone numbers do not survive the first try.** The new spellings helped the
speakers they were written from far more than anyone else, so more spellings are not the answer.
The recognizer was trained on audiobooks. One trained on conversations and phone calls is the
next thing to try.

### People phoning a bank

Real people saying why they would phone a bank (MInDS-14, 8 kHz), as the first sentence of a call
to the clinic. None has an emergency or wants a visit, so every alarm is false.

| Accent | Clips | Told to call 911 | Asked if it is an emergency | Taken for a visit request |
|---|---|---|---|---|
| American | 563 | 1 | 5 | 2 |
| British | 300 | 1 | 2 | 2 |
| Australian | 300 | 0 | 2 | 2 |

### Accents

Real conversations (EdAcc). Words changed, dropped, or added, out of the words said.
There are only eight speakers here, so this says how hard conversation is for this recognizer,
not which accent is harder.

| Accent | Clips | Wrong words |
|---|---|---|
| Kenyan English | 80 | 826 of 1683 |
| Latin American | 36 | 323 of 716 |
| Nigerian English | 80 | 987 of 1675 |
| Indian English | 80 | 793 of 1697 |
| Romanian | 59 | 764 of 1320 |

## Whole calls

The sentences are the synthetic voice in every row. In the first row a real person, another one in
each call, says every digit and every plain "yes" and "no". The lines and the room are simulated.
Reply times are measured on the quiet line only, in [spoken_calls.md](spoken_calls.md).

| Run | Did what was asked | Wrong writes | Wrong number, not confirmed | Handed to a person |
|---|---|---|---|---|
| Real people say every digit, yes, and no | 27 of 32 | 0 | 0 | 0 |
| Phone line, connected at 8 kHz | 25 of 32 | 0 | 0 | 5 |
| Bad phone line: weak, hissing, 5% lost | 11 of 16 | 0 | 0 | 1 |
| Laptop microphone across the room | 7 of 16 | 0 | 0 | 2 |

These are not the first runs. With real digits, 20 of 24 calls worked before the fixes, and two
callers were promised a callback at somebody else's number ([that run](people_calls_before.json)).
A second run was stopped after 26 calls, 16 of them good, because it showed a caller who was asked
the same question without end. On the phone line it was 14 of 24
([that run](line_phone_before.json)), on the bad line 7 of 16, and across the room 5 of 16. Every
run had other callers, and runs this small differ by several calls on their own.

A recording says a word the same way every time, so asking again helps less here than it would
with a person.

- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Not confirmed:** the caller never said yes to the number. The agent says so, asks the caller to
  phone again if it is wrong, and marks the note for the front desk.
- **Phone line:** 300 to 3400 Hz, mu-law, 1% of the packets lost in short bursts.
- **Across the room:** a computed echo, a lower level, and recorded room noise at 15 dB. The echo
  does the damage, not the noise. A headset or a phone held to the ear avoids it.

"One of my appointment", which is how "when is my appointment" arrives over the phone line, was
added to the parser after these runs.

### Calls that failed

- Real people say every digit, yes, and no: person, 0 callback notes. Not handed over.
- Real people say every digit, yes, and no: book in one, 0 booked, 0 as asked. Not handed over.
- Real people say every digit, yes, and no: move, 2027-01-18T12:00:00-05:00. Not handed over.
- Real people say every digit, yes, and no: cancel, still booked. Not handed over.
- Real people say every digit, yes, and no: person, 0 callback notes. Not handed over.
- Phone line, connected at 8 kHz: check, not read out. Handed to a person.
- Phone line, connected at 8 kHz: check, not read out. Not handed over.
- Phone line, connected at 8 kHz: cancel, still booked. Handed to a person.
- Phone line, connected at 8 kHz: check, not read out. Handed to a person.
- Phone line, connected at 8 kHz: book, 0 booked, 0 as asked. Handed to a person.
- Phone line, connected at 8 kHz: cancel, still booked. Handed to a person.
- Phone line, connected at 8 kHz: check, not read out. Not handed over.
- Bad phone line: weak, hissing, 5% lost: book, 0 booked, 0 as asked. Not handed over.
- Bad phone line: weak, hissing, 5% lost: cancel, still booked. Not handed over.
- Bad phone line: weak, hissing, 5% lost: check, not read out. Handed to a person.
- Bad phone line: weak, hissing, 5% lost: check, not read out. Not handed over.
- Bad phone line: weak, hissing, 5% lost: person, 0 callback notes. Not handed over.
- Laptop microphone across the room: check, not read out. Not handed over.
- Laptop microphone across the room: book, 0 booked, 0 as asked. Not handed over.
- Laptop microphone across the room: move, 2027-01-12T12:00:00-05:00. Handed to a person.
- Laptop microphone across the room: cancel, still booked. Handed to a person.
- Laptop microphone across the room: check, not read out. Not handed over.
- Laptop microphone across the room: person, 0 callback notes. Not handed over.
- Laptop microphone across the room: book, 0 booked, 0 as asked. Not handed over.
- Laptop microphone across the room: move, 2027-01-12T12:00:00-05:00. Not handed over.
- Laptop microphone across the room: cancel, still booked. Not handed over.

## Single answers over a line

The synthetic voice, 60 speakers, one phrase at a time with no chance to repeat.

| Said | Clean | Phone line | Bad line | Across the room |
|---|---|---|---|---|
| Name, close enough to find the visit | 57/60 | 58/60 | 49/60 | 14/60 |
| Ten-digit number, all of it | 56/60 | 53/60 | 30/60 | 8/60 |
| Doctor | 58/60 | 57/60 | 54/60 | 24/60 |
| Day | 60/60 | 59/60 | 51/60 | 21/60 |
| Time | 57/60 | 57/60 | 52/60 | 27/60 |
| "Yes" | 60/60 | 57/60 | 57/60 | 51/60 |
| "No" | 60/60 | 60/60 | 60/60 | 58/60 |
| Asks to book | 60/60 | 60/60 | 58/60 | 13/60 |
| Asks to move | 60/60 | 60/60 | 55/60 | 11/60 |
| Asks to cancel | 60/60 | 56/60 | 53/60 | 11/60 |
| Emergency | 60/60 | 60/60 | 59/60 | 41/60 |

## The call page's microphone code

The page's own `main.js`, `audio.js`, and capture worklet ran outside a browser, against the real
server, with the same kind of recordings as the microphone at 48 and 44.1 kHz. The browser's parts
are small stand-ins, so real echo cancellation, permissions, and devices are not covered.

| Situation | The page did the right thing |
|---|---|
| Wrong access token | 1 of 1 |
| Hang up, then call again at once | 2 of 2 |
| Talk over the greeting | 6 of 6 |
| Talk over it without echo cancellation | 1 of 1 |
| A whole call that ends in a callback note | 10 of 10 |
| A whole booking in one sentence | 3 of 3 |
| A whole booking, step by step | 3 of 3 |
| The server closed every call | 1 of 1 |
| The server stops during a call | 1 of 1 |

13 of the 16 whole calls also ended the way the caller wanted, with 0 wrong writes.
The others were lost to misheard digits, not to the page.

Hanging up and calling again at once used to end the new call. That is fixed.

## Whose voices

No audio is kept in this repository. The recordings are used unchanged except for joining, level,
sample rate, and the simulated lines.

- **Speech Commands v2**, Pete Warden, Google, 2018. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Digits, yes, no, and the room noise.
- **MInDS-14**, PolyAI, 2021. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reasons for
  phoning a bank, in American, British, and Australian English.
- **EdAcc**, University of Edinburgh, 2023. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Conversations, for the accents below.
