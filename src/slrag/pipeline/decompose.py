from __future__ import annotations

from slrag.llm import LLMClient
from slrag.pipeline.session import SessionMemory

DECOMPOSE_SYSTEM = (
    "Break the user's request into the distinct, self-contained search queries "
    "it implies, using the conversation so far to resolve references. "
    'Reply with JSON only: {"queries": ["..."]}.'
)


def decompose(utterance: str, memory: SessionMemory, llm: LLMClient) -> list[str]:
    """TODO: structured-output call returning 1..N sub-queries."""
    raise NotImplementedError
