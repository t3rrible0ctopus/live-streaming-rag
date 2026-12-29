from __future__ import annotations

import json


def parse_json_object(raw: str) -> dict | None:
    """Pull the first JSON object out of a model reply, or None if there isn't one.

    Models often wrap JSON in ```json fences or add a sentence around it, so we
    take everything from the first '{' to the last '}' instead of trusting the
    reply to be pure JSON.
    """
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
