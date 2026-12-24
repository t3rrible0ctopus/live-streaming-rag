from slrag.retrieval.hybrid import HybridRetriever
from slrag.schemas import Hit


class FakeRetriever:
    def __init__(self, ranking):
        self.ranking = ranking
        self.asked_k = []

    def search(self, query, k):
        self.asked_k.append(k)
        return [Hit(pid, 1.0) for pid in self.ranking][:k]


def test_passage_ranked_well_by_both_beats_each_ones_private_favourite():
    keyword = FakeRetriever(["kw_only", "shared", "x1"])
    dense = FakeRetriever(["dense_only", "shared", "x2"])
    hits = HybridRetriever([keyword, dense]).search("q", 3)
    assert hits[0].passage_id == "shared"


def test_returns_at_most_k_with_descending_scores():
    hybrid = HybridRetriever([FakeRetriever(list("abcdef")), FakeRetriever(list("fedcba"))])
    hits = hybrid.search("q", 4)
    assert len(hits) == 4
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_each_retriever_is_asked_for_at_least_k_candidates():
    a, b = FakeRetriever(["a"]), FakeRetriever(["b"])
    HybridRetriever([a, b], depth=10).search("q", 25)
    assert a.asked_k == [25] and b.asked_k == [25]
    HybridRetriever([a, b], depth=10).search("q", 5)
    assert a.asked_k[-1] == 10