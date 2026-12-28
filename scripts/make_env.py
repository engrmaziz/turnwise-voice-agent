"""Write a .env with fresh secrets. Refuses to touch one that exists."""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

_SECRETS = ("TURNWISE_ACCESS_TOKEN", "TURNWISE_METRICS_TOKEN", "TURNWISE_PII_HASH_KEY")


def render(template: str) -> str:
    """Fill every empty secret line in the example with a random value."""
    lines = []
    for line in template.splitlines():
        name, _, value = line.partition("=")
        if name in _SECRETS and not value.strip():
            line = f"{name}={secrets.token_urlsafe(24)}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_env(example: Path, target: Path) -> bool:
    """False when ``target`` is already there. Only its owner can read the new file."""
    try:
        handle = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.write(render(example.read_text(encoding="utf-8")))
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, default=Path(".env.example"))
    parser.add_argument("--out", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)
    if write_env(args.example, args.out):
        print(f"wrote {args.out}. The call page asks for its TURNWISE_ACCESS_TOKEN.")
    else:
        print(f"{args.out} exists and was left alone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
