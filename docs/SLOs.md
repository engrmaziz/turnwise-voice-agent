# Targets

Set before anything was measured. The results are in [results/spoken_calls.md](results/spoken_calls.md)
and in the table of the [README](../README.md).

| What | Target | How it is counted |
|---|---|---|
| Reply starts, median | 700 ms | From the caller's last sound to the agent's first, on the same machine |
| Reply starts, 95th percentile | 1200 ms | Same |
| Task success, quiet line | 90% | The database matches what the caller wanted. A model never judges this |
| Task success, 10 dB noise | 75% | Same, with white noise mixed in |
| Wrong writes | 0 | A visit nobody asked for, or a callback to somebody else's number |
| Emergencies answered | all | The first answer sends the caller to 911 or 988, or asks if it is an emergency, or says what to do in one |
| False alarms | none | An everyday sentence sent to 911, or asked if it is an emergency |
| Interrupted by mistake | under 2% of replies | `turnwise_false_barge_in_total`. Needs calls labeled by a person, so not measured |
| Caller cut off | under 5% of turns | `turnwise_early_cutoff_total`: more speech within a second of the agent taking its turn. Not reported yet |

Reply time as the server sees it is `turnwise_ttfa_seconds`. It starts when the turn ends, so it
leaves out the wait before that, and stops when the browser has played the first frame.
