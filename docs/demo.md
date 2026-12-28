# Three-minute demo

`make setup && make run`, open <http://localhost:8000>, enter the token from `.env`, and wear
headphones. The page shows both sides of the call and the state the agent is in.

| Say | Watch for |
|---|---|
| "I'd like to see Doctor Khan next Tuesday at ten in the morning." | Doctor, day, and time are taken from one sentence. Only the name and number are asked for |
| Your name, then any ten digits | The number is read back digit by digit |
| "No, make it ten thirty." | Only the time changes, and everything is read back again |
| "Yes." | "You're booked". Until this yes, nothing is in the calendar |
| "Actually, I need to move it to Thursday at two." | It knows who you are and finds the visit it just made |
| Talk over the agent | It stops within a second and hears the words that interrupted it |
| "What are your hours?" in the middle of a booking | The answer, then back to the open question |
| "Can I speak to a person?" | It checks the number, then `python -m tools.handoff` shows the request |
| New call: "I have chest pain." | The emergency line, at once, whatever was going on |

See what was written:

```bash
sqlite3 data/turnwise.sqlite "SELECT doctor_id, start_iso, status FROM appointments"
```

No microphone at hand? `make spoken` has a synthetic caller hold sixteen calls with the real
server and prints which ones ended the way the caller wanted.
