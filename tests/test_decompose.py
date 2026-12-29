from slrag.pipeline.decompose import DECOMPOSE_SYSTEM, decompose, parse_queries


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def test_parse_multiple_queries():
    raw = '{"queries": ["what is a FICO score", "FICO vs Credit Karma score"]}'
    assert parse_queries(raw, "x") == ["what is a FICO score", "FICO vs Credit Karma score"]


def test_duplicates_blanks_and_extras_are_removed_and_count_is_capped():
    raw = '{"queries": ["a", "a", "  ", "b", "c", "d", "e", 5]}'
    assert parse_queries(raw, "x") == ["a", "b", "c", "d"]


def test_unreadable_or_empty_replies_fall_back_to_the_spoken_question():
    assert parse_queries("not json", "spoken") == ["spoken"]
    assert parse_queries('{"queries": []}', "spoken") == ["spoken"]
    assert parse_queries('{"queries": "a string"}', "spoken") == ["spoken"]


def test_decompose_sends_rules_and_context():
    llm = FakeLLM('{"queries": ["Which is more important, market cap or NAV?"]}')
    result = decompose(["Market cap vs NAV?"], "Which is more important?", llm)
    assert result == ["Which is more important, market cap or NAV?"]
    system, user = llm.calls[0]
    assert system == DECOMPOSE_SYSTEM and "Market cap vs NAV?" in user


def test_v2_prompt_is_selectable_and_actually_different():
    from slrag.pipeline.decompose import DECOMPOSE_SYSTEM, DECOMPOSE_SYSTEM_V2, PROMPTS

    assert PROMPTS == {"v1": DECOMPOSE_SYSTEM, "v2": DECOMPOSE_SYSTEM_V2}
    assert "FINAL message" in DECOMPOSE_SYSTEM_V2 and "FINAL message" not in DECOMPOSE_SYSTEM


def test_decompose_uses_the_prompt_it_is_given():
    from slrag.pipeline.decompose import DECOMPOSE_SYSTEM_V2

    llm = FakeLLM('{"queries": ["x"]}')
    decompose([], "q", llm, system=DECOMPOSE_SYSTEM_V2)
    assert llm.calls[0][0] == DECOMPOSE_SYSTEM_V2