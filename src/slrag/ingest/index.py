"""Build the dense (and optionally BM25) index from passages.

TODO: pick an embedding model and a vector store, then implement build_index.
"""
from __future__ import annotations

from typing import Iterable

from slrag.schemas import Passage


def build_index(passages: Iterable[Passage]) -> None:
    raise NotImplementedError
