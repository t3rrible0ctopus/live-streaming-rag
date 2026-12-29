"""Split one spoken utterance into the standalone queries it implies.

"What's a FICO score and is it the same as my Credit Karma score?" is two
searches. Each sub-query must make sense on its own, so earlier turns are used
to resolve words like "it" and "that".
"""
from __future__ import annotations

from slrag.llm import LLMClient
from slrag.pipeline.parsing import parse_json_object
from slrag.pipeline.rewrite import build_user_prompt

MAX_QUERIES = 4

DECOMPOSE_SYSTEM = (
    "You turn the final message of a spoken conversation into search queries for a "
    "document search engine.\n"
    "Rules:\n"
    "- If the message asks one thing, return exactly one query. If it asks several "
    "distinct things, return one query per thing (at most 4).\n"
    "- Every query must make sense on its own. Use the earlier messages only to fill in "
    "what 'it', 'that' or 'which one' refer to, or the topic.\n"
    "- Keep the user's own words and any names, numbers or terms. Drop filler such as "
    "'what do you mean by' or 'I just checked'. Do not answer. Do not add facts.\n"
    'Reply with JSON only: {"queries": ["...", "..."]}.'
)


# v2 adds one idea: every query must come from the FINAL message. In v1 the model
# sometimes re-asked topics that only appeared in earlier turns.
DECOMPOSE_SYSTEM_V2 = (
    "You turn the final message of a spoken conversation into search queries for a "
    "document search engine.\n"
    "Rules:\n"
    "- Base every query on the FINAL message. Use the earlier messages only to fill in "
    "what 'it', 'that' or 'which one' refer to, or the topic being discussed. Never add a "
    "query about a topic that appears only in the earlier messages.\n"
    "- If the final message asks one thing, or is a short fragment, a comment, or a request "
    "to explain or simplify the previous answer, return exactly one query about the topic "
    "being discussed.\n"
    "- If it asks several distinct things, return one query per thing (at most 4).\n"
    "- Every query must make sense on its own. Keep the user's own words and any names, "
    "numbers or terms. Drop filler such as 'what do you mean by' or 'I just checked'. Do "
    "not answer. Do not add facts.\n"
    'Reply with JSON only: {"queries": ["...", "..."]}.'
)

PROMPTS = {"v1": DECOMPOSE_SYSTEM, "v2": DECOMPOSE_SYSTEM_V2}


def parse_queries(raw: str, fallback: str, max_queries: int = MAX_QUERIES) -> list[str]:
    data = parse_json_object(raw)
    items = data.get("queries") if data else None
    if not isinstance(items, list):
        return [fallback]
    cleaned = [" ".join(q.split()) for q in items if isinstance(q, str) and q.strip()]
    unique = list(dict.fromkeys(cleaned))  # drop exact repeats, keep order
    return unique[:max_queries] or [fallback]


def decompose(
    history: list[str], question: str, llm: LLMClient, system: str = DECOMPOSE_SYSTEM
) -> list[str]:
    raw = llm.complete(system, build_user_prompt(history, question))
    return parse_queries(raw, fallback=question)