from __future__ import annotations

import re

from slrag.llm import LLMClient

REWRITE_SYSTEM = (
    "You rewrite the final message of a spoken conversation into one standalone "
    "query for a document search engine.\n"
    "Rules:\n"
    "- Use the earlier messages only to fill in what the final message leaves out, "
    "such as what 'it', 'that' or 'which one' refer to, or the topic being discussed.\n"
    "- Keep the user's own words and any names, numbers or terms. Do not answer the "
    "question. Do not add facts or assumptions.\n"
    "- If the final message already makes sense on its own, return it unchanged.\n"
    "- Reply with the query only: one line, no quotes, no explanation."
)

_LABEL = re.compile(r"^(rewritten query|standalone query|query)\s*:\s*", re.IGNORECASE)


def build_user_prompt(history: list[str], question: str) -> str:
    if history:
        earlier = "\n".join(f"{i}. {q}" for i, q in enumerate(history, start=1))
    else:
        earlier = "(none)"
    return f"Earlier messages:\n{earlier}\n\nFinal message: {question}"


def clean_query(raw: str, fallback: str) -> str:
    """Models sometimes add quotes, a label, or extra lines. Keep just the query."""
    for line in raw.strip().splitlines():
        line = line.strip()
        if line:
            line = _LABEL.sub("", line).strip().strip("\"'`").strip()
            return line or fallback
    return fallback  # empty reply: fall back to what the user actually said


def rewrite_query(history: list[str], question: str, llm: LLMClient) -> str:
    raw = llm.complete(REWRITE_SYSTEM, build_user_prompt(history, question))
    return clean_query(raw, fallback=question)