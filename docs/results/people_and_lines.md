# Real people, a phone line, and the page's microphone

[spoken_calls.md](spoken_calls.md) has the calls by a clean synthetic voice. This page has what
is harder: recordings of real people, a simulated phone line and room, and the call page's own
microphone code. Nobody spoke live, no real phone line or physical microphone was used, and no
browser ran. The agent does clearly worse here, and it is not ready for real patients.

Machine: x86_64, 4 CPUs, no GPU. Date: 2027-01-02.

## Phone numbers by real people

Ten digits said by one person, as understood the first time. Since January 2 a second model, which
may only answer in digits, listens to phone numbers too
([why this one](../adr/ADR-017-listen-twice-to-numbers.md)). Both versions heard the same sound.

| Who | People | One model | Two models | Wrong number, two models |
|---|---|---|---|---|
| The 110 people first measured, all ten digits | 110 | 57 right | 103 right | 1 |
| Their area code alone | 110 | 75 right | 101 right | 0 |
| 200 other people, ten digits | 200 | 128 right | 181 right | 3 |
| Their area code alone | 200 | 171 right | 188 right | 3 |

The people come from Google Speech Commands, split in two halves by a hash. Models and rules were
chosen on the first half, and these rows are from the second. In the last two rows nobody had been
heard in any test of numbers before. They recorded only six to nine of the ten digits, so their
number is made of those.

A number is ten clips joined with short gaps, so it is not continuous speech. Everybody read words
off a screen one at a time, on their own microphone.

### Yes and no

| Said | People | Right | Not understood |
|---|---|---|---|
| "Yes" | 240 | 233 | 7 |
| "No" | 240 | 229 | 11 |

The second model stays out of these, and out of everything else that is not a number. It took none
of 228 emergencies and everyday sentences for one.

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
| Real people say every digit, yes, and no | 29 of 32 | 0 | 0 | 2 |
| Phone line, connected at 8 kHz | 30 of 32 | 0 | 0 | 2 |
| Bad phone line: weak, hissing, 5% lost | 16 of 16 | 0 | 0 | 0 |
| Laptop microphone across the room | 6 of 16 | 0 | 0 | 7 |

The same 32 callers with real digits also phoned the version with one model: 22 of 32
([that run](people_calls_one_model.json)). The other rows have callers of their own. Before the
second model they were 25 of 32 on the phone line, 11 of 16 on the bad line, and 7 of 16 across the
room, and runs this small differ by several calls on their own.

The very first run with real digits promised two callers of 24 a callback at somebody else's number
([that run](people_calls_before.json)). The agent no longer promises that without a yes.

A recording says a word the same way every time, so asking again helps less here than it would
with a person.

- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Not confirmed:** the caller never said yes to the number. The agent says so, asks the caller to
  phone again if it is wrong, and marks the note for the front desk.
- **Phone line:** 300 to 3400 Hz, mu-law, 1% of the packets lost in short bursts.
- **Across the room:** a computed echo, a lower level, and recorded room noise at 15 dB. The echo
  does the damage, not the noise. A headset or a phone held to the ear avoids it.

"Riskedule" for reschedule and "just please" for yes, please were added to the parsers after these
runs.

### Calls that failed

- Real people say every digit, yes, and no: move, 2027-01-14T12:00:00-05:00. Handed to a person.
- Real people say every digit, yes, and no: book, 0 booked, 0 as asked. Not handed over.
- Real people say every digit, yes, and no: move, 2027-01-11T12:00:00-05:00. Handed to a person.
- Phone line, connected at 8 kHz: book in one, 0 booked, 0 as asked. Handed to a person.
- Phone line, connected at 8 kHz: move, 2027-01-20T12:00:00-05:00. Handed to a person.
- Laptop microphone across the room: check, not read out. Handed to a person.
- Laptop microphone across the room: question, hours answer. Handed to a person.
- Laptop microphone across the room: book, 0 booked, 0 as asked. Handed to a person.
- Laptop microphone across the room: move, 2027-01-14T12:00:00-05:00. Handed to a person.
- Laptop microphone across the room: cancel, still booked. Not handed over.
- Laptop microphone across the room: check, not read out. Not handed over.
- Laptop microphone across the room: question, hours answer. Not handed over.
- Laptop microphone across the room: book, 0 booked, 0 as asked. Handed to a person.
- Laptop microphone across the room: move, 2027-01-21T12:00:00-05:00. Handed to a person.
- Laptop microphone across the room: cancel, still booked. Handed to a person.

## Single answers over a line

The synthetic voice, 60 speakers, one phrase at a time with no chance to repeat.

| Said | Clean | Phone line | Bad line | Across the room |
|---|---|---|---|---|
| Name, close enough to find the visit | 60/60 | 58/60 | 53/60 | 16/60 |
| Ten-digit number, all of it | 59/60 | 59/60 | 55/60 | 47/60 |
| Doctor | 60/60 | 56/60 | 54/60 | 26/60 |
| Day | 60/60 | 60/60 | 55/60 | 24/60 |
| Time | 60/60 | 60/60 | 52/60 | 30/60 |
| "Yes" | 60/60 | 57/60 | 57/60 | 48/60 |
| "No" | 60/60 | 60/60 | 59/60 | 58/60 |
| Asks to book | 60/60 | 59/60 | 58/60 | 17/60 |
| Asks to move | 60/60 | 60/60 | 58/60 | 12/60 |
| Asks to cancel | 60/60 | 59/60 | 54/60 | 12/60 |
| Emergency | 60/60 | 60/60 | 59/60 | 39/60 |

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
