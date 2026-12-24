"""Folders scanned before, most recent first, with when each was last scanned
and applied. Plain lists and dicts, kept in the config file."""

from __future__ import annotations

from datetime import date

MAX_ENTRIES = 30


def record(entries: list, folder: str, action: str, today: str = "") -> list:
    """A new list with folder moved to the front and its date for action
    ("scanned" or "applied") set."""
    old = next((e for e in entries if e.get("path") == folder), {})
    entry = {**old, "path": folder, action: today or date.today().isoformat()}
    return [entry, *(e for e in entries if e.get("path") != folder)][:MAX_ENTRIES]


def remove(entries: list, folder: str) -> list:
    return [e for e in entries if e.get("path") != folder]


def describe(entry: dict) -> str:
    parts = [f"{a} {entry[a]}" for a in ("scanned", "applied") if entry.get(a)]
    return ", ".join(parts)
