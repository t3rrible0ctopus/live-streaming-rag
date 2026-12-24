from slrag.eval.run_eval import VARIANTS, evaluate_retrieval, summarize
from slrag.schemas import Conversation, Hit, Turn


class FakeRetriever:
    """Returns a canned ranking for each query, so the expected recall is known by hand."""

    def __init__(self, table):
        self.table = table
        self.asked_k = []

    def search(self, query, k):
        self.asked_k.append(k)
        return [Hit(pid, 1.0) for pid in self.table.get(query, [])][:k]


def make_conversation():
    return Conversation("c", [
        Turn("c", 1, "which is better?", rewrite="which is better, stocks or bonds?",
             gold_passage_ids=["x", "y"]),
        Turn("c", 2, "thanks", rewrite=None, gold_passage_ids=[]),  # no labels
    ])


def test_recall_differs_between_variants():
    retriever = FakeRetriever({
        "which is better?": ["x", "n1", "n2", "n3", "n4"],               # finds 1 of 2 gold
        "which is better, stocks or bonds?": ["x", "y", "n1"],            # finds both
    })
    conv = make_conversation()

    spoken = evaluate_retrieval([conv], retriever, VARIANTS["last_turn"])
    rewritten = evaluate_retrieval([conv], retriever, VARIANTS["rewrite"])

    assert spoken[0]["recall@5"] == 0.5
    assert rewritten[0]["recall@5"] == 1.0


def test_turns_without_labels_are_skipped_in_the_average():
    retriever = FakeRetriever({"which is better?": ["x", "y"]})
    rows = evaluate_retrieval([make_conversation()], retriever, VARIANTS["last_turn"])
    assert rows[1]["recall@5"] is None
    assert summarize(rows)["recall@5"] == 1.0   # only the labelled turn counts


def test_retriever_is_asked_once_for_the_largest_k():
    retriever = FakeRetriever({})
    evaluate_retrieval([make_conversation()], retriever, VARIANTS["last_turn"], ks=(5, 10, 20))
    assert set(retriever.asked_k) == {20}


def test_rewrite_variant_falls_back_to_spoken_question():
    turn = Turn("c", 2, "thanks", rewrite=None)
    assert VARIANTS["rewrite"](turn) == "thanks"