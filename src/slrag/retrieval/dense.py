from __future__ import annotations

from slrag.schemas import Hit


class DenseRetriever:
    """TODO: wrap the vector store you choose (Qdrant, pgvector, ...)."""

    def search(self, query: str, k: int) -> list[Hit]:
        raise NotImplementedError
