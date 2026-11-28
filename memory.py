"""Video 5, packaged as a module: keep recent turns, optionally save them to memory.json."""
import json
from pathlib import Path

from config import MAX_TURNS, MEMORY_PATH


def trim_history(messages, max_turns=MAX_TURNS):
    """Keep only the last `max_turns` turns (2 messages per turn)."""
    trimmed = messages[-max_turns * 2 :]
    # Never start in the middle of a turn.
    while trimmed and trimmed[0]["role"] != "user":
        trimmed = trimmed[1:]
    return trimmed


def load_memory(path=MEMORY_PATH):
    file = Path(path)
    if not file.exists():
        return []
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    # The file could be edited by hand, so keep only well-formed messages.
    return [
        m for m in data
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]


def save_memory(messages, path=MEMORY_PATH):
    Path(path).write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
