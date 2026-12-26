from slrag.pipeline.rewrite import (
    REWRITE_SYSTEM,
    build_user_prompt,
    clean_query,
    rewrite_query,
)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def test_prompt_lists_earlier_messages_in_order_then_the_final_one():
    prompt = build_user_prompt(["What is NAV?", "And market cap?"], "Which is better?")
    assert prompt.index("1. What is NAV?") < prompt.index("2. And market cap?")
    assert prompt.endswith("Final message: Which is better?")


def test_prompt_says_none_when_there_is_no_history():
    assert "(none)" in build_user_prompt([], "What is NAV?")


def test_clean_query_strips_quotes_labels_and_extra_lines():
    assert clean_query('"Which is better, NAV or market cap?"', "x") == "Which is better, NAV or market cap?"
    assert clean_query("Query: Which is better?", "x") == "Which is better?"
    assert clean_query("\n\nWhich is better?\nBecause it clarifies the topic.", "x") == "Which is better?"


def test_clean_query_falls_back_on_empty_reply():
    assert clean_query("   \n  ", "what the user said") == "what the user said"
    assert clean_query('""', "what the user said") == "what the user said"


def test_rewrite_query_sends_the_rules_and_the_context():
    llm = FakeLLM("Which is more important, market cap or NAV?")
    result = rewrite_query(["Difference between market cap and NAV?"], "Which is more important?", llm)
    assert result == "Which is more important, market cap or NAV?"
    system, user = llm.calls[0]
    assert system == REWRITE_SYSTEM
    assert "market cap and NAV" in user and "Which is more important?" in user