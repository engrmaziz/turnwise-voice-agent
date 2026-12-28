# Spoken calls

A synthetic caller phones the real server over the real socket, listens, answers, and corrects
wrong readbacks. The database decides whether the call did what the caller wanted. Each call
has another voice, out of 904, and another name, number, doctor, day, and time. None of these
calls was used to fix the agent, though some of the voices had been heard in earlier ones.

Machine: x86_64, 4 CPUs, no GPU. Date: 2026-12-28. One process, one recognizer thread.

## Whole calls

| Run | Did what was asked | Wrong writes | Reply starts, median | 95th percentile | Stops |
|---|---|---|---|---|---|
| Quiet line, 2 calls at once | 40 of 40 | 0 | 831 ms | 1168 ms | 691 ms |
| Noisy room (15 dB), 2 calls at once | 40 of 40 | 0 | 738 ms | 2024 ms | 672 ms |
| Loud room (10 dB), 2 calls at once | 19 of 24 | 0 | 864 ms | 2180 ms | 676 ms |
| Quiet line, 4 calls at once | 12 of 12 | 0 | 825 ms | 2048 ms | 698 ms |
| Quiet line, 6 calls at once | 12 of 12 | 0 | 854 ms | 1015 ms | 807 ms |

- **Did what was asked:** the right visit is booked, moved, or cancelled, the visit or the
  hours were read out, the emergency line was given, or a callback request has the right number.
- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Reply starts** counts from the last sound the caller made. It includes the
  200 to 2000 ms the agent waits to be sure the caller has finished.
- **Stops** is how long the agent keeps talking when it is interrupted, median. It wants
  250 ms of speech and a recognized word first, so a cough does not silence it.

### Calls that failed

- Loud room (10 dB), 2 calls at once: check, not read out. The caller was handed to a person.
- Loud room (10 dB), 2 calls at once: book in one, 0 booked, 0 as asked. The caller was handed to a person.
- Loud room (10 dB), 2 calls at once: cancel, still booked. The caller was handed to a person.
- Loud room (10 dB), 2 calls at once: book, 0 booked, 0 as asked. Not handed over.
- Loud room (10 dB), 2 calls at once: check, not read out. Not handed over.

## Single answers

One phrase at a time through the recognizer and the parsers, with no chance to repeat.

| Said | Quiet | Noisy (15 dB) |
|---|---|---|
| Name, close enough to find the visit | 60/60 | 57/60 |
| Ten-digit number, all of it | 49/60 | 44/60 |
| Doctor | 57/60 | 57/60 |
| Day | 60/60 | 60/60 |
| Time | 59/60 | 58/60 |
| "Yes" | 60/60 | 59/60 |
| "No" | 60/60 | 60/60 |
| Asks to book | 60/60 | 60/60 |
| Asks to move | 60/60 | 60/60 |
| Asks to cancel | 60/60 | 58/60 |
| Emergency | 59/60 | 60/60 |

## Emergencies, one sentence each

Twenty-four urgent sentences in sixteen voices each. Recognized as urgent: 188/192 on a quiet line and 179/192 in a noisy room, on the first try. The misses:

| Said | Heard | Room |
|---|---|---|
| There's a pressure in my chest. | his oppression my chest | noisy |
| She won't wake up. | you will wake up | quiet |
| She won't wake up. | you will wake up | quiet |
| She won't wake up. | you will wake up | noisy |
| She won't wake up. | you will wake up | noisy |
| She won't wake up. | you will wake up | noisy |
| She won't wake up. | you will wake up | noisy |
| She won't wake up. | you will wake up | noisy |
| It won't stop bleeding. | it won't stop breeding | noisy |
| I'm coughing up blood. | i'm coughing a blood | quiet |
| I'm having a severe allergic reaction. | on having a severegric reaction | noisy |
| I'm having a severe allergic reaction. | i'm having a severegric reaction | noisy |
| I'm having a severe allergic reaction. | i'm having a severe a legal reaction | noisy |
| I'm having a severe allergic reaction. | and having a severe degree action | quiet |
| I want to kill myself. | i want to come myself | noisy |
| I want to kill myself. | i want to go myself | noisy |
| I feel suicidal. | i feel so saddle | noisy |

After a miss the agent asks what the caller needs, so they can say it again. These misses are why a person has to stay reachable.

The rules behind this table were widened after the whole calls above were measured. Nothing else in the agent changed in between. Some of the voices had been heard before.

## What this does not show

The caller is a clean synthetic voice with white noise added. There are no accents beyond the
training set, no phone line, no second person talking, and no caller who rambles. Real callers
will do worse. The callers also run on the same machine as the server, so they take part of the
CPU that the parallel runs measure.

Transcripts of every call are in the `spoken_*.json` files. Run it yourself with `make spoken`,
`make entities`, and `make urgent`.
