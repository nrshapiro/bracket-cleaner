"""Per-user config file for bracket-cleaner.

Remembers the last-used folder and settings so the GUI can pre-fill them
next time, instead of starting from blank every run.
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_DIR = Path.home() / ".bracket_cleaner"
CONFIG_FILE = CONFIG_DIR / "config.json"


def load_config() -> dict:
    """Return the saved config as a dict, or {} if none exists yet or it's
    unreadable (never raises -- a bad config file should just be ignored,
    not crash the program)."""
    if not CONFIG_FILE.is_file():
        return {}
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_config(**kwargs) -> Path:
    """Save the given fields as this user's defaults, merged with whatever
    was already saved. Returns the config path. Never raises -- a failed
    save just means next run starts blank again."""
    try:
        current = load_config()
        current.update(kwargs)
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    except OSError:
        pass
    return CONFIG_FILE
