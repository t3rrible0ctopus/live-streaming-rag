"""Does an LLM query rewriter close the gap between the spoken question and
the human-written rewrite?

Run (project root, venv active):
    python -m slrag.eval.run_rewrite_eval --limit 20    # small trial first
    python -m slrag.eval.run_rewrite_eval               # all turns
    python -m slrag.eval.run_rewrite_eval --retriever rerank   # same, through the reranker

The free tier allows ~100 requests/day, so a full run can take two days.
Finished rewrites are cached on disk, so re-running just continues.
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Sequence

from slrag.config import settings
from slrag.eval.run_eval import KS, VARIANTS, build_retriever, evaluate_retrieval, summarize
from slrag.ingest.load_mtrag import load_conversations, load_passages
from slrag.llm import LLMClient, LLMRateLimited, LLMUnavailable, make_llm_from_env
from slrag.pipeline.rewrite import rewrite_query
from slrag.schemas import Conversation


def plan_turns(
    conversations: Sequence[Conversation], limit: int | None
) -> tuple[list[Conversation], dict[str, list[str]]]:
    """Choose which turns to run, and record the earlier questions for each.

    Histories come from the FULL conversations, so a turn keeps its real
    context even when only a sample of turns is selected. A limit picks turns
    evenly spaced through the data, not just the first conversations.
    """
    all_turns = []
    histories: dict[str, list[str]] = {}
    for conversation in conversations:
        earlier: list[str] = []
        for turn in conversation.turns:
            histories[turn.query_id] = list(earlier)
            all_turns.append(turn)
            earlier.append(turn.question)

    chosen = None
    if limit and limit < len(all_turns):
        stride = len(all_turns) / limit
        chosen = {all_turns[int(i * stride)].query_id for i in range(limit)}

    subset = []
    for conversation in conversations:
        turns = [t for t in conversation.turns if chosen is None or t.query_id in chosen]
        if turns:
            subset.append(Conversation(conversation.id, turns))
    return subset, histories


def compute_rewrites(
    conversations: Sequence[Conversation],
    histories: dict[str, list[str]],
    llm: LLMClient,
    progress: Callable[[str], None] = print,
) -> tuple[dict[str, str], bool]:
    """Rewrite every selected turn. Returns (rewrites so far, finished?).

    If the provider becomes unusable (quota used up, or the connection drops)
    we stop cleanly and keep what we have. Finished calls are cached on disk.
    """
    turns = [t for c in conversations for t in c.turns]
    rewrites: dict[str, str] = {}
    try:
        for done, turn in enumerate(turns, start=1):
            rewrites[turn.query_id] = rewrite_query(histories[turn.query_id], turn.question, llm)
            if done % 10 == 0 or done == len(turns):
                progress(f"rewrote {done}/{len(turns)} turns")
    except LLMUnavailable as error:
        if isinstance(error, LLMRateLimited):
            reason = "the provider is refusing requests (probably the daily limit)"
        else:
            reason = "lost the connection to the provider (check your internet or VPN)"
        progress(f"\nstopped at {len(rewrites)}/{len(turns)}: {reason}.\n{str(error)[:300]}")
        return rewrites, False
    return rewrites, True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate an LLM query rewriter.")
    parser.add_argument("--limit", type=int, default=None, help="only run this many turns")
    parser.add_argument("--retriever", choices=["dense", "rerank"], default="dense",
                        help="how to search with each query variant")
    args = parser.parse_args(argv)

    raw = settings.data_dir / "raw" / "fiqa"
    passages = list(load_passages(raw / "fiqa.jsonl"))
    conversations, histories = plan_turns(load_conversations(raw / "fiqa"), args.limit)
    n_turns = sum(len(c.turns) for c in conversations)
    print(f"{n_turns} turns selected")

    llm = make_llm_from_env()
    rewrites, finished = compute_rewrites(conversations, histories, llm)
    print(f"new API calls this run: {llm.usage.calls} "
          f"(tokens: {llm.usage.prompt_tokens} in, {llm.usage.completion_tokens} out)")

    results_dir = settings.data_dir.parent / "results"
    results_dir.mkdir(exist_ok=True)
    turns = {t.query_id: t for c in conversations for t in c.turns}
    with open(results_dir / "llm_rewrites.jsonl", "w", encoding="utf-8") as out:
        for query_id, rewrite in rewrites.items():
            turn = turns[query_id]
            out.write(json.dumps({"query_id": query_id, "spoken": turn.question,
                                  "llm_rewrite": rewrite, "human_rewrite": turn.rewrite}) + "\n")

    if not finished:
        print("\nRe-run the same command when ready; finished rewrites are cached and won't be re-requested.")
        return

    retriever = build_retriever(args.retriever, passages)
    variants: dict[str, Callable] = {
        "spoken": VARIANTS["last_turn"],
        "llm_rewrite": lambda t: rewrites[t.query_id],
        "human_rewrite": VARIANTS["rewrite"],
    }
    print(f"\n{'variant':<15}" + "".join(f"{'recall@' + str(k):>12}" for k in KS))
    for name, query_for_turn in variants.items():
        scores = summarize(evaluate_retrieval(conversations, retriever, query_for_turn))
        print(f"{name:<15}" + "".join(f"{scores[f'recall@{k}']:>12.3f}" for k in KS))

    unchanged = sum(1 for qid, r in rewrites.items() if r == turns[qid].question)
    print(f"\nrewrites identical to the spoken question: {unchanged}/{len(rewrites)}")
    print("\nexamples (spoken -> LLM rewrite | human rewrite):")
    shown = 0
    for query_id, rewrite in rewrites.items():
        turn = turns[query_id]
        if rewrite != turn.question and shown < 5:
            print(f"  {turn.question!r}\n    -> {rewrite!r}\n    | {turn.rewrite!r}")
            shown += 1


if __name__ == "__main__":
    main()