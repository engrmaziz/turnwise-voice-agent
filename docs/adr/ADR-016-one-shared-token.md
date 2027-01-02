# ADR-016: One shared token, and closed by default

- Status: Accepted
- Date: 2026-12-28

## Context

Anyone who could reach the port could open calls, use up every line, and read metrics.
Any web page could open the socket from a visitor's browser, because browsers do not stop
that. Accounts would need a store, a sign-in, and password resets for a demo that has none.

## Decision

A call carries a shared token in its first message, not in the address, where it would end
up in logs. The server refuses to start on a network address without a token. Browser
origins other than its own must be listed. Metrics have a separate bearer token, so a
monitoring system never holds the one that opens calls.

## Consequences

- The token does not say who is calling. Callers are identified by name and phone number,
  as a receptionist would, and that is enough for a demo and not for medical records.
- Changing the token cuts everyone off until they have the new one.
- A public deployment needs rate limits per address, which belong in the proxy.
