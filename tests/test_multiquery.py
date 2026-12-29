from slrag.retrieval.multiquery import MultiQueryRetriever
from slrag.schemas import Hit


class FakeRetriever:
    def __init__(self, table):
        self.table = table
        self.queries = []

    def search(self, query, k):
        self.queries.append((query, k))
        return [Hit(p, 1.0) for p in self.table.get(query, [])][:k]


def test_passage_found_by_several_subqueries_wins():
    base = FakeRetriever({"q1": ["only1", "shared"], "q2": ["only2", "shared"]})
    hits = MultiQueryRetriever(base).search_many(["q1", "q2"], 3)
    assert hits[0].passage_id == "shared"


def test_repeated_and_blank_queries_are_searched_once():
    base = FakeRetriever({"q": ["a"]})
    MultiQueryRetriever(base).search_many(["q", "q", "  "], 3)
    assert [q for q, _ in base.queries] == ["q"]


def test_depth_is_at_least_k():
    base = FakeRetriever({"q": ["a"]})
    MultiQueryRetriever(base, depth=5).search_many(["q"], 12)
    assert base.queries[0][1] == 12


def test_single_query_search_matches_the_retriever_interface():
    base = FakeRetriever({"q": ["a", "b"]})
    assert [h.passage_id for h in MultiQueryRetriever(base).search("q", 2)] == ["a", "b"]
