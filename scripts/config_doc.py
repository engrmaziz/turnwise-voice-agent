"""Write docs/CONFIGURATION.md from the Settings class, comments included.

``python -m scripts.config_doc`` rewrites it, and a test keeps the two equal.
"""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path("server/config.py")
TARGET = Path("docs/CONFIGURATION.md")

_INTRO = """# Configuration

Every setting is an environment variable, or a line in `.env`. Values are checked at
startup, and a bad one stops the server with a message that names it.

Generated from `server/config.py` by `python -m scripts.config_doc`.

| Variable | Default | Meaning |
|---|---|---|
"""


def fields(source: str) -> list[tuple[str, str, str]]:
    """Name, default as written, and the comment lines directly above it."""
    lines = source.splitlines()
    settings = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "Settings"
    )
    rows: list[tuple[str, str, str]] = []
    for node in settings.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        default = "" if node.value is None else _shown(ast.literal_eval(node.value))
        notes: list[str] = []
        at = node.lineno - 2
        while at >= 0 and lines[at].strip().startswith("#"):
            notes.insert(0, lines[at].strip().lstrip("# "))
            at -= 1
        rows.append((node.target.id, default, " ".join(notes)))
    return rows


def _shown(value: object) -> str:
    if value is None or value == "":
        return "empty"
    text = str(value).lower() if isinstance(value, bool) else str(value)
    if len(text) > 60 and "," in text:
        text = f"{text[:40]}… ({text.count(',') + 1} phrases)"
    return f"`{text}`"


def render(source: str) -> str:
    rows = [
        f"| `TURNWISE_{name.upper()}` | {default} | {note} |"
        for name, default, note in fields(source)
    ]
    return _INTRO + "\n".join(rows) + "\n"


def main() -> int:
    TARGET.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
