"""Pass a callback request to the front desk: a row always, a webhook if one is set.

``python -m tools.handoff`` prints the open requests.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from server.config import Settings
from tools.calendar import list_handoffs


class HandoffError(Exception):
    """The webhook did not accept the request. The row in the database remains."""


def post_handoff(url: str, body: dict[str, str | bool], *, timeout_s: float) -> None:
    """POST one JSON object, for a pager, a chat channel, or a ticket queue."""
    if not url.startswith(("https://", "http://")):
        raise HandoffError("handoff_webhook_url must be http or https")
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            if response.status >= 300:
                raise HandoffError(f"webhook answered {response.status}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HandoffError(type(exc).__name__) from exc


def main() -> int:
    settings = Settings()
    rows = [
        row for row in list_handoffs(Path(settings.calendar_db_path)) if row["status"] == "open"
    ]
    for row in rows:
        flag = "URGENT " if row["urgent"] == "1" else ""
        name = row["patient_name"] or "name not given"
        phone = row["phone"] or "no number"
        print(f"{row['created_iso']}  {flag}{name}, {phone}: {row['request']} ({row['reason']})")
    print(f"{len(rows)} open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
