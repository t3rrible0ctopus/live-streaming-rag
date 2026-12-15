from __future__ import annotations

from slrag.llm import LLMClient

GATE_SYSTEM = (
    "Decide whether the user's latest utterance needs document retrieval. "
    'Reply with JSON only: {"needs_retrieval": true|false}.'
)


def needs_retrieval(utterance: str, llm: LLMClient) -> bool:
    """TODO: call llm.complete(GATE_SYSTEM, utterance) and parse the JSON."""
    raise NotImplementedError
