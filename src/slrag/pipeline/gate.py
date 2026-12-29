"""Intent gate: does this utterance need a document search at all?

"thanks!" doesn't. "which is better?" does. Skipping retrieval for chit-chat
saves latency and cost, but wrongly skipping a real question is far worse than
searching needlessly, so both gates lean towards searching when unsure.
"""
from __future__ import annotations

import re

from slrag.llm import LLMClient
from slrag.pipeline.parsing import parse_json_object
from slrag.pipeline.rewrite import build_user_prompt

# Words that appear in greetings, thanks, acknowledgements and goodbyes.
_SMALL_TALK = {
    "hi", "hello", "hey", "good", "morning", "afternoon", "evening", "night",
    "thanks", "thank", "thx", "ty", "you", "so", "much", "a", "lot", "very", "really",
    "ok", "okay", "great", "cool", "nice", "sure", "alright", "awesome", "perfect",
    "got", "it", "understood", "i", "see", "that", "helps", "helpful", "appreciate",
    "bye", "goodbye", "later", "cheers", "no", "problem", "welcome", "sorry", "all",
    "right", "makes", "sense", "will", "do", "there",
}
_MAX_SMALL_TALK_WORDS = 6


def rule_gate(utterance: str) -> bool:
    """True = search. False only for short messages made entirely of small-talk words."""
    words = re.findall(r"[a-z']+", utterance.lower().replace("’", "'"))
    if not words:
        return False  # nothing to search for
    if "?" in utterance or len(words) > _MAX_SMALL_TALK_WORDS:
        return True
    return not all(word in _SMALL_TALK for word in words)


GATE_SYSTEM = (
    "You decide whether the final message of a spoken conversation needs a search of a "
    "document collection.\n"
    "- Answer false ONLY for greetings, thanks, acknowledgements, goodbyes and other "
    "messages that ask for no information.\n"
    "- Anything that asks for or points at information needs a search (true), even if it "
    "is very short, a fragment, or unclear.\n"
    'Reply with JSON only: {"needs_retrieval": true} or {"needs_retrieval": false}.'
)


def parse_gate_reply(raw: str) -> bool | None:
    data = parse_json_object(raw)
    if data is None:
        return None
    value = data.get("needs_retrieval")
    return value if isinstance(value, bool) else None


def llm_gate(history: list[str], utterance: str, llm: LLMClient) -> bool:
    """Ask the model. If its reply can't be understood, search anyway (the safe default)."""
    reply = llm.complete(GATE_SYSTEM, build_user_prompt(history, utterance))
    decision = parse_gate_reply(reply)
    return True if decision is None else decision
