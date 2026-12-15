from __future__ import annotations

from slrag.schemas import Passage


def rerank(query: str, passages: list[Passage], top_n: int) -> list[Passage]:
    """TODO: cross-encoder or LLM reranker. Add only after the baseline works."""
    raise NotImplementedError
