from slrag.pipeline.gate import llm_gate, parse_gate_reply, rule_gate


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def test_small_talk_skips_search():
    for text in ["Thanks!", "thank you so much", "ok got it", "Hello there", "Great, bye"]:
        assert rule_gate(text) is False, text


def test_questions_and_fragments_search():
    for text in ["Which is more important?", "enterprise value", "Thanks, but what is NAV?",
                 "great depression causes", "why sell"]:
        assert rule_gate(text) is True, text


def test_long_messages_always_search_even_if_polite():
    assert rule_gate("thanks so much that really helps a lot thank you") is True


def test_nothing_to_search_for():
    assert rule_gate("?!") is False


def test_parse_gate_reply_handles_fences_and_junk():
    assert parse_gate_reply('```json\n{"needs_retrieval": false}\n```') is False
    assert parse_gate_reply('Sure. {"needs_retrieval": true}') is True
    assert parse_gate_reply("no idea") is None
    assert parse_gate_reply('{"needs_retrieval": "yes"}') is None


def test_llm_gate_defaults_to_searching_when_reply_is_unreadable():
    assert llm_gate([], "hmm", FakeLLM("¯\\_(ツ)_/¯")) is True
    assert llm_gate([], "thanks", FakeLLM('{"needs_retrieval": false}')) is False
