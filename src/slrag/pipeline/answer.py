from __future__ import annotations

from typing import Iterator

from slrag.llm import LLMClient
from slrag.schemas import Passage

ANSWER_SYSTEM = (
    "Answer using ONLY the provided passages. Cite passage ids. "
    "If the passages do not contain the answer, say so."
)


def build_prompt(question: str, passages: list[Passage]) -> str:
    context = "\n\n".join(f"[{p.id}] {p.text}" for p in passages)
    return f"Passages:\n{context}\n\nQuestion: {question}"


def stream_answer(
    question: str, passages: list[Passage], llm: LLMClient
) -> Iterator[str]:
    yield from llm.stream(ANSWER_SYSTEM, build_prompt(question, passages))
