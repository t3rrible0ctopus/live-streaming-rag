from slrag.retrieval.rerank import RerankingRetriever
from slrag.schemas import Hit, Passage

PASSAGES = {pid: Passage(pid, f"text of {pid}") for pid in "abcdef"}


class FakeFirstStage:
    def __init__(self, ranking):
        self.ranking = ranking
        self.asked_k = []

    def search(self, query, k):
        self.asked_k.append(k)
        return [Hit(pid, 1.0 / (i + 1)) for i, pid in enumerate(self.ranking)][:k]


class FakeScorer:
    """Scores from a table, and remembers exactly what it was shown."""

    def __init__(self, table):
        self.table = table
        self.seen = []

    def score(self, query, texts):
        self.seen.append((query, list(texts)))
        return [self.table[t.removeprefix("text of ")] for t in texts]


def make(ranking, table, **kwargs):
    kwargs.setdefault("progress", lambda m: None)
    return RerankingRetriever(FakeFirstStage(ranking), PASSAGES, FakeScorer(table), **kwargs)


def test_candidates_are_reordered_by_the_scorer():
    r = make(list("abc"), {"a": 0.1, "b": 0.9, "c": 0.5})
    assert [h.passage_id for h in r.search("q", 3)] == ["b", "c", "a"]


def test_ties_keep_the_first_stage_order():
    r = make(list("abc"), {"a": 0.5, "b": 0.5, "c": 0.5})
    assert [h.passage_id for h in r.search("q", 3)] == ["a", "b", "c"]


def test_returns_at_most_k_with_scorer_scores():
    r = make(list("abcd"), {"a": 1, "b": 4, "c": 3, "d": 2})
    hits = r.search("q", 2)
    assert [(h.passage_id, h.score) for h in hits] == [("b", 4.0), ("c", 3.0)]


def test_first_stage_is_asked_for_at_least_the_candidate_count():
    r = make(list("abcdef"), {c: 0.0 for c in "abcdef"}, candidates=6)
    r.search("q", 2)
    r.search("q", 9)
    assert r._first_stage.asked_k == [6, 9]


def test_scorer_sees_the_query_and_the_passage_texts_in_first_stage_order():
    r = make(list("abc"), {"a": 0, "b": 0, "c": 0})
    r.search("my query", 3)
    query, texts = r._scorer.seen[0]
    assert query == "my query"
    assert texts == ["text of a", "text of b", "text of c"]


def test_no_candidates_means_no_results_and_no_scoring():
    r = make([], {})
    assert r.search("q", 5) == []
    assert r._scorer.seen == []


def test_progress_is_reported_every_n_queries():
    messages = []
    r = make(list("ab"), {"a": 0, "b": 1}, progress=messages.append, progress_every=2)
    for _ in range(4):
        r.search("q", 2)
    assert len(messages) == 2