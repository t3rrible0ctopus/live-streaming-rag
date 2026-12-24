from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from slrag.schemas import Hit, Passage

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, then keep runs of letters/digits: "Market-Cap's NAV" -> market, cap, s, nav.

    No stopword list on purpose: BM25's IDF already makes words like "the"
    nearly worthless, and fewer hand-made rules means fewer surprises.
    """
    return _WORD.findall(text.lower())


class BM25Retriever:
    def __init__(self, passages: list[Passage]) -> None:
        self._ids = [p.id for p in passages]
        tokenized = [tokenize(f"{p.title} {p.text}") for p in passages]
        self._bm25 = BM25Okapi(tokenized)  # computes IDF and lengths once, up front

    def search(self, query: str, k: int) -> list[Hit]:
        tokens = tokenize(query)
        if not tokens:
            return []  # nothing to match; don't return arbitrary passages
        scores = self._bm25.get_scores(tokens)  # one score per passage in the corpus
        # Sort best-first. Negating the scores and using a stable sort means ties
        # keep corpus order, so results are the same on every run.
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self._ids[i], float(scores[i])) for i in top]