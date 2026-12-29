"""Search with several queries and merge the results.

Same idea as the hybrid retriever, but the lists being fused come from
different QUERIES (the sub-queries of one utterance) instead of different
retrievers. A passage that several sub-queries rank well is probably central.
"""
from __future__ import annotations

from slrag.retrieval.base import Retriever
from slrag.retrieval.fusion import reciprocal_rank_fusion
from slrag.schemas import Hit


class MultiQueryRetriever:
    def __init__(self, retriever: Retriever, rrf_k: int = 60, depth: int = 20) -> None:
        self._retriever = retriever
        self._rrf_k = rrf_k
        self._depth = depth  # candidates taken per sub-query

    def search_many(self, queries: list[str], k: int) -> list[Hit]:
        # Repeated or blank queries would just count the same evidence twice.
        queries = list(dict.fromkeys(q for q in queries if q.strip()))
        depth = max(self._depth, k)
        rankings = [[h.passage_id for h in self._retriever.search(q, depth)] for q in queries]
        fused = reciprocal_rank_fusion(rankings, k=self._rrf_k)
        return [Hit(passage_id, score) for passage_id, score in fused[:k]]

    def search(self, query: str, k: int) -> list[Hit]:
        return self.search_many([query], k)
