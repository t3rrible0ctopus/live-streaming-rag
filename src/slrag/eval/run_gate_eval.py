"""How good are the intent gates at spotting turns that need no search?

Ground truth: a turn labelled CONVERSATIONAL in the dataset needs no search.
Run (project root, venv active):
    python -m slrag.eval.run_gate_eval --method rules
    python -m slrag.eval.run_gate_eval --method llm --limit 40   # stratified sample
"""
from __future__ import annotations

import argparse
from collections import Counter
from typing import Callable, Sequence

from slrag.config import settings
from slrag.ingest.join_conversations import join_conversations, load_raw_fiqa_conversations
from slrag.ingest.load_mtrag import load_conversations
from slrag.llm import LLMUnavailable, make_llm_from_env
from slrag.pipeline.gate import llm_gate, rule_gate
from slrag.schemas import Conversation, Turn

CONVERSATIONAL = "CONVERSATIONAL"


def needs_search_truth(turn: Turn) -> bool | None:
    """True/False from the dataset label, or None when the turn has no label."""
    if turn.answerability is None:
        return None
    return turn.answerability.upper() != CONVERSATIONAL


def score_gate(decisions: Sequence[tuple[bool, bool]]) -> dict[str, int]:
    """decisions = (gate said search?, truth says search?). Skipping is the 'positive'."""
    counts = {"turns": len(decisions), "correct_skips": 0, "false_skips": 0, "missed_skips": 0, "correct_searches": 0}
    for gate_search, truth_search in decisions:
        if not gate_search and not truth_search:
            counts["correct_skips"] += 1
        elif not gate_search and truth_search:
            counts["false_skips"] += 1       # the harmful error: a real question went unanswered
        elif gate_search and not truth_search:
            counts["missed_skips"] += 1      # harmless: we searched when we didn't need to
        else:
            counts["correct_searches"] += 1
    return counts


def labelled_turns_with_history(conversations: Sequence[Conversation]) -> list[tuple[Turn, list[str]]]:
    items = []
    for conversation in conversations:
        earlier: list[str] = []
        for turn in conversation.turns:
            if needs_search_truth(turn) is not None:
                items.append((turn, list(earlier)))
            earlier.append(turn.question)
    return items


def run_gate(items: Sequence[tuple[Turn, list[str]]], gate: Callable[[list[str], str], bool]) -> list[bool]:
    """One decision per item (True = search). With an LLM gate this is where API calls happen."""
    return [gate(history, turn.question) for turn, history in items]


def evaluate_gate(
    items: Sequence[tuple[Turn, list[str]]], gate: Callable[[list[str], str], bool]
) -> dict[str, int]:
    decisions = run_gate(items, gate)
    return score_gate([(d, needs_search_truth(t)) for d, (t, _) in zip(decisions, items)])


def list_errors(
    items: Sequence[tuple[Turn, list[str]]], decisions: Sequence[bool]
) -> tuple[list[Turn], list[Turn]]:
    """(false skips, missed skips): the turns behind the two kinds of mistake."""
    false_skips, missed_skips = [], []
    for decision, (turn, _) in zip(decisions, items):
        truth = needs_search_truth(turn)
        if not decision and truth:
            false_skips.append(turn)
        elif decision and not truth:
            missed_skips.append(turn)
    return false_skips, missed_skips


HARD_NEGATIVE_TYPES = {"Non-Question", "Keyword"}  # real requests that don't look like questions


def stratified_sample(items: Sequence[tuple[Turn, list[str]]], limit: int) -> list[tuple[Turn, list[str]]]:
    """A small sample that still tests what matters.

    An evenly spaced sample of 40 turns would hold about one chit-chat turn. So
    take every skip-worthy turn first, then the fragments most likely to be
    wrongly skipped, then fill up with evenly spaced ordinary turns.
    """
    must = [i for i, (t, _) in enumerate(items) if needs_search_truth(t) is False]
    hard = [i for i, (t, _) in enumerate(items)
            if needs_search_truth(t) and t.question_type in HARD_NEGATIVE_TYPES]
    chosen = list(must)
    room = max(limit - len(chosen), 0)
    if len(hard) > room:  # too many fragments for the budget: spread them out
        hard = [hard[int(i * len(hard) / room)] for i in range(room)] if room else []
    chosen += hard
    others = [i for i in range(len(items)) if i not in set(chosen)]
    room = max(limit - len(chosen), 0)
    if room and others:
        step = len(others) / min(room, len(others))
        chosen += [others[int(i * step)] for i in range(min(room, len(others)))]
    return [items[i] for i in sorted(set(chosen))]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the intent gate.")
    parser.add_argument("--method", choices=["rules", "llm"], default="rules")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    raw = settings.data_dir / "raw" / "fiqa"
    conversations, report = join_conversations(
        load_conversations(raw / "fiqa"), load_raw_fiqa_conversations(raw / "conversations.json")
    )
    items = labelled_turns_with_history(conversations)
    print("answerability labels:", dict(Counter(t.answerability for t, _ in items)))
    if args.limit and args.limit < len(items):
        items = stratified_sample(items, args.limit)
    print(f"evaluating {len(items)} labelled turns with the {args.method} gate")

    if args.method == "rules":
        gate = lambda history, utterance: rule_gate(utterance)  # noqa: E731
    else:
        llm = make_llm_from_env()
        gate = lambda history, utterance: llm_gate(history, utterance, llm)  # noqa: E731

    try:
        decisions = run_gate(items, gate)
    except LLMUnavailable as error:
        print(f"stopped early: {str(error)[:200]}\nRe-run later; finished calls are cached.")
        return
    counts = score_gate([(d, needs_search_truth(t)) for d, (t, _) in zip(decisions, items)])
    for name, value in counts.items():
        print(f"  {name:<18}{value}")
    print("false_skips are the costly mistakes: real questions the gate would have ignored.")

    false_skips, missed_skips = list_errors(items, decisions)
    for title, turns in (("false skips", false_skips), ("missed skips (chit-chat that was searched)", missed_skips)):
        print(f"\n{title}:")
        for turn in turns:
            print(f"  [{turn.answerability}/{turn.question_type}] {turn.question[:90]!r}")


if __name__ == "__main__":
    main()