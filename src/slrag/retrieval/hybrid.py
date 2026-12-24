from __future__ import annotations

from typing import Sequence

from slrag.retrieval.base import Retriever
from slrag.retrieval.fusion import reciprocal_rank_fusion
from slrag.schemas import Hit


class HybridRetriever:
    def __init__(
        self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 50
    ) -> None:
        self._retrievers = list(retrievers)
        self._rrf_k = rrf_k
        self._depth = depth  # how many candidates each retriever contributes

    def search(self, query: str, k: int) -> list[Hit]:
        # Every retriever must offer at least k candidates, or the fused list
        # could come up short.
        depth = max(self._depth, k)
        rankings = [
            [hit.passage_id for hit in retriever.search(query, depth)]
            for retriever in self._retrievers
        ]
        fused = reciprocal_rank_fusion(rankings, k=self._rrf_k)
        return [Hit(passage_id, score) for passage_id, score in fused[:k]]