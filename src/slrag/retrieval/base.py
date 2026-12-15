from __future__ import annotations

from typing import Protocol

from slrag.schemas import Hit


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...
