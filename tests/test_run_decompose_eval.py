from slrag.eval.run_decompose_eval import (
    compute_decompositions,
    evaluate_multiquery,
    summarize_subset,
)
from slrag.eval.run_rewrite_eval import plan_turns
from slrag.llm import LLMConnectionFailed
from slrag.retrieval.multiquery import MultiQueryRetriever
from slrag.schemas import Conversation, Hit, Turn


class FakeBase:
    def __init__(self, table):
        self.table = table

    def search(self, query, k):
        return [Hit(p, 1.0) for p in self.table.get(query, [])][:k]


def conversations():
    return [Conversation("c", [
        Turn("c", 1, "what is nav", gold_passage_ids=["g1"]),
        Turn("c", 2, "and cap, which is better", gold_passage_ids=["g2", "g3"]),
    ])]


def test_multiquery_evaluation_finds_passages_from_every_subquery():
    base = FakeBase({"nav": ["g1"], "cap": ["g2"], "better": ["g3"]})
    queries = {"c<::>1": ["nav"], "c<::>2": ["cap", "better"]}
    rows = evaluate_multiquery(conversations(), MultiQueryRetriever(base),
                               lambda t: queries[t.query_id])
    assert rows[0]["recall@5"] == 1.0
    assert rows[1]["recall@5"] == 1.0          # both gold passages, one per sub-query
    assert rows[1]["queries"] == ["cap", "better"]


def test_summarize_subset_only_counts_the_chosen_turns():
    rows = [{"query_id": "a", "recall@5": 1.0, "recall@10": 1.0, "recall@20": 1.0},
            {"query_id": "b", "recall@5": 0.0, "recall@10": 0.0, "recall@20": 0.0}]
    assert summarize_subset(rows, {"a"})["recall@5"] == 1.0


class ScriptedLLM:
    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def complete(self, system, user):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise LLMConnectionFailed("offline")
        return '{"queries": ["q%d"]}' % self.calls


def test_decompositions_are_collected_per_turn():
    subset, histories = plan_turns(conversations(), None)
    queries, finished = compute_decompositions(subset, histories, ScriptedLLM(), progress=lambda m: None)
    assert finished and queries == {"c<::>1": ["q1"], "c<::>2": ["q2"]}


def test_outage_stops_cleanly_and_keeps_finished_turns():
    subset, histories = plan_turns(conversations(), None)
    messages = []
    queries, finished = compute_decompositions(subset, histories, ScriptedLLM(fail_on_call=2),
                                               progress=messages.append)
    assert not finished and list(queries) == ["c<::>1"]
    assert any("connection" in m for m in messages)


def test_chosen_prompt_reaches_the_model():
    from slrag.pipeline.decompose import DECOMPOSE_SYSTEM_V2

    seen = []

    class Recording:
        def complete(self, system, user):
            seen.append(system)
            return '{"queries": ["q"]}'

    subset, histories = plan_turns(conversations(), None)
    compute_decompositions(subset, histories, Recording(), progress=lambda m: None, system=DECOMPOSE_SYSTEM_V2)
    assert set(seen) == {DECOMPOSE_SYSTEM_V2}