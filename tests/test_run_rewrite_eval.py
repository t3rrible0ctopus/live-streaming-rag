from slrag.eval.run_rewrite_eval import compute_rewrites, plan_turns
from slrag.llm import LLMRateLimited
from slrag.schemas import Conversation, Turn


def make_conversations():
    return [
        Conversation("a", [Turn("a", i, f"a{i}") for i in range(1, 5)]),
        Conversation("b", [Turn("b", i, f"b{i}") for i in range(1, 5)]),
    ]


def test_without_a_limit_every_turn_is_selected_with_its_history():
    subset, histories = plan_turns(make_conversations(), None)
    assert sum(len(c.turns) for c in subset) == 8
    assert histories["a<::>1"] == []
    assert histories["a<::>3"] == ["a1", "a2"]
    assert histories["b<::>2"] == ["b1"]


def test_limit_picks_evenly_spaced_turns_across_conversations():
    subset, _ = plan_turns(make_conversations(), 4)
    picked = [t.query_id for c in subset for t in c.turns]
    assert len(picked) == 4
    assert {q.split("<::>")[0] for q in picked} == {"a", "b"}  # not just the first conversation


def test_sampled_turns_keep_their_full_history():
    subset, histories = plan_turns(make_conversations(), 2)
    for conversation in subset:
        for turn in conversation.turns:
            assert histories[turn.query_id] == [f"{turn.conversation_id}{i}" for i in range(1, turn.index)]


class ScriptedLLM:
    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def complete(self, system, user):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise LLMRateLimited("daily limit")
        return f"rewrite {self.calls}"


def test_all_turns_are_rewritten_when_nothing_goes_wrong():
    subset, histories = plan_turns(make_conversations(), None)
    rewrites, finished = compute_rewrites(subset, histories, ScriptedLLM(), progress=lambda m: None)
    assert finished and len(rewrites) == 8


def test_quota_exhaustion_stops_cleanly_and_keeps_finished_work():
    subset, histories = plan_turns(make_conversations(), None)
    messages = []
    rewrites, finished = compute_rewrites(subset, histories, ScriptedLLM(fail_on_call=4), progress=messages.append)
    assert not finished
    assert len(rewrites) == 3
    assert any("daily limit" in m for m in messages)


def test_lost_connection_also_stops_cleanly_with_a_helpful_message():
    from slrag.llm import LLMConnectionFailed

    class DroppingLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            if self.calls == 3:
                raise LLMConnectionFailed("getaddrinfo failed")
            return "rewrite"

    subset, histories = plan_turns(make_conversations(), None)
    messages = []
    rewrites, finished = compute_rewrites(subset, histories, DroppingLLM(), progress=messages.append)
    assert not finished and len(rewrites) == 2
    assert any("connection" in m for m in messages)
