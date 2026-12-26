"""Second-stage ranking with a cross-encoder.

The first stage (dense search) is fast because it compares precomputed
vectors, but it never looks at the query and a passage TOGETHER. A
cross-encoder does: it reads "query + passage" as one input and outputs a
relevance score. That is much more accurate and much slower, so we only use
it on the short list the first stage found, to put the best ones on top.
"""
from __future__ import annotations

import time
from typing import Callable, Protocol

from slrag.retrieval.base import Retriever
from slrag.schemas import Hit, Passage


class PairScorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text for this query (higher = more relevant)."""
        ...


class CrossEncoderScorer:
    """A local cross-encoder model, run through the sentence-transformers library."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        # Imported here so everything else works without the heavy library installed.
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._batch_size = batch_size
        self._model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = self._model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class RerankingRetriever:
    """Fetch candidates from a first-stage retriever, then reorder them."""

    def __init__(
        self,
        first_stage: Retriever,
        passages_by_id: dict[str, Passage],
        scorer: PairScorer,
        candidates: int = 20,
        progress: Callable[[str], None] = print,
        progress_every: int = 25,
    ) -> None:
        self._first_stage = first_stage
        self._passages = passages_by_id
        self._scorer = scorer
        self._candidates = candidates
        self._progress = progress
        self._progress_every = progress_every
        self._searches = 0
        self._started = time.perf_counter()

    def search(self, query: str, k: int) -> list[Hit]:
        hits = self._first_stage.search(query, max(self._candidates, k))
        if not hits:
            return []
        texts = [f"{self._passages[h.passage_id].title} {self._passages[h.passage_id].text}".strip()
                 for h in hits]
        scores = self._scorer.score(query, texts)
        # Best score first; ties keep the first stage's order, so results are repeatable.
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
        self._searches += 1
        if self._searches % self._progress_every == 0:
            self._progress(f"reranked {self._searches} queries "
                           f"({time.perf_counter() - self._started:.0f}s)")
        return [Hit(hits[i].passage_id, scores[i]) for i in order[:k]]