from slrag.retrieval.bm25 import BM25Retriever, tokenize
from slrag.schemas import Passage

PASSAGES = [
    Passage("a", "stock market capitalization explained"),
    Passage("b", "net asset value of a mutual fund (NAV)"),
    Passage("c", "how to bake sourdough bread"),
]


def test_tokenize_lowercases_and_splits():
    assert tokenize("Market-Cap's NAV, 2024!") == ["market", "cap", "s", "nav", "2024"]


def test_relevant_passage_ranks_first():
    hits = BM25Retriever(PASSAGES).search("what is NAV for a fund", 3)
    assert hits[0].passage_id == "b"


def test_k_limits_results_and_scores_descend():
    hits = BM25Retriever(PASSAGES).search("market value", 2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_query_with_no_words_returns_nothing():
    assert BM25Retriever(PASSAGES).search("?!", 3) == []


def test_results_are_deterministic():
    r = BM25Retriever(PASSAGES)
    assert r.search("zzz unmatched", 3) == r.search("zzz unmatched", 3)