# Spoken calls

A synthetic caller phones the real server over the real socket, listens, answers, and corrects
wrong readbacks. The database decides whether the call did what the caller wanted. Each call
has another voice, out of 904, and another name, number, doctor, day, and time. None of these
calls was used to fix the agent before it was phoned, though some of the voices had been heard in
earlier ones.

Machine: x86_64, 4 CPUs, no GPU. Date: 2026-12-29. One process, one recognizer thread.

## Whole calls

| Run | Did what was asked | Wrong writes | Reply, median | 95th percentile | Stops | Too soon |
|---|---|---|---|---|---|---|
| Quiet line, 2 calls at once | 37 of 40 | 0 | 468 ms | 868 ms | 693 ms | 0 of 197 |
| Noisy room (15 dB), 2 calls at once | 39 of 40 | 0 | 407 ms | 947 ms | 630 ms | 1 of 192 |
| Loud room (10 dB), 2 calls at once | 20 of 24 | 0 | 411 ms | 1018 ms | 693 ms | 1 of 144 |
| Quiet line, 4 calls at once | 12 of 12 | 0 | 456 ms | 825 ms | 665 ms | 0 of 49 |
| Quiet line, 6 calls at once | 12 of 12 | 0 | 469 ms | 808 ms | 691 ms | 0 of 64 |
| Quiet line, a 600 ms pause in every sentence, 24 callers | 20 of 24 | 0 | 441 ms | 827 ms | 665 ms | 13 of 107 |
| The same pause, 48 other callers, a day later | 44 of 48 | 0 | 491 ms | 1015 ms | 805 ms | 27 of 225 |
| Quiet line again, December 30, 40 other callers | 40 of 40 | 0 | 455 ms | 746 ms | 666 ms | 0 of 182 |
| Quiet line, two models, 40 other callers | 39 of 40 | 0 | 489 ms | 809 ms | 679 ms | 0 of 184 |
| Two models, 6 calls at once, 12 callers | 12 of 12 | 0 | 521 ms | 1474 ms | 765 ms | 0 of 45 |
| Two models, 6 calls at once, 24 callers | 24 of 24 | 0 | 529 ms | 969 ms | 758 ms | 0 of 111 |
| The same 24 callers, one model | 22 of 24 | 0 | 509 ms | 1025 ms | 746 ms | 1 of 130 |

- **Did what was asked:** the right visit is booked, moved, or cancelled, the visit or the
  hours were read out, the emergency line was given, or a callback request has the right number.
- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Reply** counts from the last sound the caller made. It includes the
  200 to 2000 ms the agent waits to be sure the caller has finished.
- **Stops** is how long the agent keeps talking when it is interrupted, median. It wants
  250 ms of speech and a recognized word first, so a cough does not silence it.
- **Too soon:** the agent began while the caller was still in a sentence. With a pause in
  every sentence these are nearly all "Yes, ... please" and "No, ... that's all".

### The version before

Commit 3b6327d, phoned the same way by other callers. It waited for the recognizer to let go of the last word before it judged the pause.

| Run | Date | Did what was asked | Wrong writes | Reply starts, median | 95th percentile |
|---|---|---|---|---|---|
| Quiet line, 2 calls at once | 2026-12-28 | 39 of 40 | 1 | 831 ms | 1168 ms |
| Quiet line, 2 calls at once | 2026-12-29 | 22 of 24 | 0 | 714 ms | 2041 ms |
| Noisy room (15 dB), 2 calls at once | 2026-12-28 | 39 of 40 | 1 | 738 ms | 2024 ms |
| Loud room (10 dB), 2 calls at once | 2026-12-28 | 18 of 24 | 1 | 864 ms | 2180 ms |
| Loud room (10 dB), 2 calls at once | 2026-12-29 | 19 of 24 | 1 | 750 ms | 2072 ms |
| Quiet line, 4 calls at once | 2026-12-28 | 12 of 12 | 0 | 825 ms | 2048 ms |
| Quiet line, 6 calls at once | 2026-12-28 | 11 of 12 | 1 | 854 ms | 1015 ms |
| Quiet line, a 600 ms pause in every sentence, 24 callers | 2026-12-29 | 24 of 24 | 0 | 634 ms | 943 ms |
| Quiet line, a 600 ms pause in every sentence, 48 other callers | 2026-12-30 | 44 of 48 | 1 | 867 ms | 1309 ms |

These counts are corrected. They were first published as 0 wrong writes, because a visit booked under a misheard request was not looked for. In four calls "reschedule" was heard as "schedule", and the caller ended up with a second visit.

### Calls that failed

- Quiet line, 2 calls at once: move, 2027-01-18T12:00:00-05:00. The caller was handed to a person.
- Quiet line, 2 calls at once: book, 0 booked, 0 as asked. The caller was handed to a person.
- Quiet line, 2 calls at once: move, 2027-01-12T12:00:00-05:00. The caller was handed to a person.
- Noisy room (15 dB), 2 calls at once: check, not read out. Not handed over.
- Loud room (10 dB), 2 calls at once: move, 2027-01-07T12:00:00-05:00. The caller was handed to a person.
- Loud room (10 dB), 2 calls at once: check, not read out. The caller was handed to a person.
- Loud room (10 dB), 2 calls at once: person, 0 callback notes. Not handed over.
- Loud room (10 dB), 2 calls at once: book, 0 booked, 0 as asked. Not handed over.
- Quiet line, a 600 ms pause in every sentence, 24 callers: check, not read out. The caller was handed to a person.
- Quiet line, a 600 ms pause in every sentence, 24 callers: person, 0 callback notes. Not handed over.
- Quiet line, a 600 ms pause in every sentence, 24 callers: move, 2027-01-22T12:00:00-05:00. The caller was handed to a person.
- Quiet line, a 600 ms pause in every sentence, 24 callers: book, 0 booked, 0 as asked. The caller was handed to a person.
- The same pause, 48 other callers, a day later: book, 0 booked, 0 as asked. The caller was handed to a person.
- The same pause, 48 other callers, a day later: book, 0 booked, 0 as asked. Not handed over.
- The same pause, 48 other callers, a day later: move, 2027-01-08T12:00:00-05:00. The caller was handed to a person.
- The same pause, 48 other callers, a day later: check, not read out. Not handed over.
- Quiet line, two models, 40 other callers: move, 2027-01-28T12:00:00-05:00. Not handed over.
- The same 24 callers, one model: cancel, still booked. The caller was handed to a person.
- The same 24 callers, one model: person, 0 callback notes. Not handed over.

Four spellings from these calls were added to the parsers afterward: "fif" for fifth, "rascedule"
for reschedule, "was my appointment" for when is my appointment, and "pray" for three. The run
with 48 pausing callers and all later ones had them. The version before was phoned by the same 48
pausing callers and also did 44.

The row and the emergencies from December 30 came after the changes for real voices and phone lines.
The rows with two models and the single answers are from January 2, when a second model began to
listen to phone numbers ([why](../adr/ADR-017-listen-twice-to-numbers.md)). Both models listen at
once, so it costs about 20 ms at the median. In the first run with six calls at once, 5% of the
replies took 1474 ms or longer. With 24 callers it was 969 ms, and 1025 ms for the version with one
model. The other rows are older.

Repeated runs differ by a few calls, because the synthetic voice never says a sentence quite the
same way twice. A difference of two or three calls between rows is not a finding.

## Single answers

One phrase at a time through the recognizer and the parsers, with no chance to repeat.

| Said | Quiet | Noisy (15 dB) |
|---|---|---|
| Name, close enough to find the visit | 60/60 | 57/60 |
| Ten-digit number, all of it | 59/60 | 60/60 |
| Doctor | 60/60 | 56/60 |
| Day | 60/60 | 59/60 |
| Time | 60/60 | 57/60 |
| "Yes" | 60/60 | 60/60 |
| "No" | 60/60 | 60/60 |
| Asks to book | 60/60 | 58/60 |
| Asks to move | 60/60 | 60/60 |
| Asks to cancel | 60/60 | 59/60 |
| Emergency | 60/60 | 60/60 |

## Emergencies, by what the agent says first

Each sentence opens a call, in eight voices, half of them in a noisy room (15 dB).

| Sentences | Version | Call 911 or 988 now | Asks if it is an emergency | Says what to do in an emergency, then the menu | None of these |
|---|---|---|---|---|---|
| 24 sentences with phrases from the agent's own list | before | 188 | 0 | 0 | 4 |
| 24 sentences with phrases from the agent's own list | now | 190 | 1 | 0 | 1 |
| 28 sentences from public warning-sign lists, not used on the rules | before | 8 | 0 | 0 | 216 |
| 28 sentences from public warning-sign lists, not used on the rules | now | 16 | 55 | 153 | 0 |
| 24 everyday sentences, where the right answer is no alarm | before | 0 | 0 | 0 | 192 |
| 24 everyday sentences, where the right answer is no alarm | now | 0 | 0 | 168 | 24 |

No word list covers every way to describe an emergency: the unseen sentences are mostly caught because the agent mentions 911 whenever it cannot place what was said. The price is that many everyday sentences hear that one line too. A caller who gets it still has to act on it, and in the middle of a booking an unplaced sentence only repeats the question unless a warning word is in it.

The one listed sentence that got none of these was "my throat is closing", heard as "my purse closing" over noise and answered with the opening hours. The agent asks about an emergency there now.

## What this does not show

The caller is a clean synthetic voice with white noise added. Recordings of real people and a
simulated phone line do worse, and have [their own page](people_and_lines.md). Nobody has phoned
it live, and there is no second person talking and no caller who rambles. The callers also run on
the same machine as the server, so they take part of the CPU that the parallel runs measure.

Transcripts of every call are in the `spoken_*.json` files. Run it yourself with `make spoken`,
`make entities`, and `make urgent`.
