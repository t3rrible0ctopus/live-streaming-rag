"""Baseline: retrieve on the latest user turn only, then answer.

Every later feature (gate, decomposition, fusion, refinement) is measured
against this.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from slrag.llm import LLMClient
from slrag.pipeline.answer import stream_answer
from slrag.retrieval.base import Retriever
from slrag.schemas import Passage


@dataclass
class BaselineResult:
    answer: str
    retrieved_ids: list[str]
    ttft_s: float | None


def run_baseline(
    question: str,
    retriever: Retriever,
    passages_by_id: dict[str, Passage],
    llm: LLMClient,
    k: int = 5,
) -> BaselineResult:
    start = time.perf_counter()
    hits = retriever.search(question, k)
    ids = [h.passage_id for h in hits]
    passages = [passages_by_id[i] for i in ids if i in passages_by_id]

    ttft: float | None = None
    chunks: list[str] = []
    for token in stream_answer(question, passages, llm):
        if ttft is None:
            ttft = time.perf_counter() - start
        chunks.append(token)
    return BaselineResult("".join(chunks), ids, ttft)
