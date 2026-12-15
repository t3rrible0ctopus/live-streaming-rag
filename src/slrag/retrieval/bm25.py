from __future__ import annotations

from slrag.schemas import Hit


class BM25Retriever:
    """TODO: lexical retriever for hybrid search (e.g. rank_bm25)."""

    def search(self, query: str, k: int) -> list[Hit]:
        raise NotImplementedError
