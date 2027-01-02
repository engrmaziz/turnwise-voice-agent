"""Render the FSM as Markdown. ``transitions.toml`` is the source of truth.

``python -m dialogue.diagram`` rewrites appendix C, and a test keeps them equal.
"""

from __future__ import annotations

import re
from pathlib import Path

from dialogue.table import Table, load_table

APPENDIX = Path("docs/plan/11_appendices.md")
_SECTION = re.compile(r"(## C\. FSM transition table\n\n).*?(?=\n## D\.)", re.DOTALL)


def render_mermaid(table: Table | None = None) -> str:
    """One edge per pair of states. Rows for every state are one shared node."""
    loaded = table if table is not None else load_table()
    edges: dict[tuple[str, str], None] = {}
    shared: dict[tuple[str, str], None] = {}
    for row in loaded.rows:
        if row.shared:
            if row.next_state != row.state:
                shared[("ANY_STATE", row.next_state)] = None
        else:
            edges[(row.state, row.next_state)] = None
    lines = ["stateDiagram-v2", "  [*] --> GREET"]
    lines += [f"  {src} --> {dst}" for src, dst in [*edges, *shared]]
    return "\n".join(lines) + "\n"


def render_rows(table: Table | None = None) -> str:
    """Every row in the order it is tried."""
    loaded = table if table is not None else load_table()
    lines = ["| State | Event | Guard | Action | Next |", "|---|---|---|---|---|"]
    for row in loaded.source:
        state = f"`{row.state}`"
        if row.except_states:
            state += " except " + ", ".join(f"`{name}`" for name in row.except_states)
        target = "same" if row.next_state == "*" else f"`{row.next_state}`"
        lines.append(f"| {state} | `{row.event}` | `{row.guard}` | `{row.action}` | {target} |")
    return "\n".join(lines) + "\n"


def render_appendix(table: Table | None = None) -> str:
    return (
        "Generated from `dialogue/transitions.toml` by `python -m dialogue.diagram`. "
        "For one state and event, the first row whose guard passes wins. "
        "An event with no row changes nothing.\n\n"
        f"{render_rows(table)}\n"
        "`ANY_STATE` below stands for the `*` rows.\n\n"
        f"```mermaid\n{render_mermaid(table)}```\n"
    )


def update_appendix(text: str) -> str:
    return _SECTION.sub(lambda match: match.group(1) + render_appendix(), text, count=1)


def main() -> int:
    APPENDIX.write_text(update_appendix(APPENDIX.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
