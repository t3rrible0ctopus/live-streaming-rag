"""Does splitting an utterance into several queries beat one rewritten query?

Run (project root, venv active; uses ~1 API call per turn, rewrites are cached):
    python -m slrag.eval.run_decompose_eval --limit 40
    python -m slrag.eval.run_decompose_eval --limit 40 --retriever rerank
    python -m slrag.eval.run_decompose_eval --limit 40 --prompt v2   # stricter prompt, new API calls

Compares, on the same turns: spoken, LLM rewrite (one query), decomposed
(several queries fused with RRF), and the human rewrite.
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Sequence

from slrag.config import settings
from slrag.eval.metrics import recall_at_k
from slrag.eval.run_eval import KS, VARIANTS, build_retriever, evaluate_retrieval, summarize
from slrag.eval.run_rewrite_eval import compute_rewrites, plan_turns
from slrag.ingest.load_mtrag import load_conversations, load_passages
from slrag.llm import LLMClient, LLMRateLimited, LLMUnavailable, make_llm_from_env
from slrag.pipeline.decompose import DECOMPOSE_SYSTEM, PROMPTS, decompose
from slrag.retrieval.multiquery import MultiQueryRetriever
from slrag.schemas import Conversation, Turn


def compute_decompositions(
    conversations: Sequence[Conversation],
    histories: dict[str, list[str]],
    llm: LLMClient,
    progress: Callable[[str], None] = print,
    system: str = DECOMPOSE_SYSTEM,
) -> tuple[dict[str, list[str]], bool]:
    """Decompose every selected turn. Returns (queries so far, finished?)."""
    turns = [t for c in conversations for t in c.turns]
    queries: dict[str, list[str]] = {}
    try:
        for done, turn in enumerate(turns, start=1):
            queries[turn.query_id] = decompose(histories[turn.query_id], turn.question, llm, system)
            if done % 10 == 0 or done == len(turns):
                progress(f"decomposed {done}/{len(turns)} turns")
    except LLMUnavailable as error:
        reason = ("the provider is refusing requests (probably the daily limit)"
                  if isinstance(error, LLMRateLimited) else "lost the connection to the provider")
        progress(f"\nstopped at {len(queries)}/{len(turns)}: {reason}.\n{str(error)[:300]}")
        return queries, False
    return queries, True


def evaluate_multiquery(
    conversations: Sequence[Conversation],
    retriever: MultiQueryRetriever,
    queries_for_turn: Callable[[Turn], list[str]],
    ks: Sequence[int] = KS,
) -> list[dict]:
    """Like evaluate_retrieval, but each turn is searched with a LIST of queries."""
    rows = []
    for conversation in conversations:
        for turn in conversation.turns:
            queries = queries_for_turn(turn)
            hits = retriever.search_many(queries, max(ks))
            retrieved = [h.passage_id for h in hits]
            row = {"query_id": turn.query_id, "queries": queries, "retrieved": retrieved}
            for k in ks:
                row[f"recall@{k}"] = recall_at_k(retrieved, turn.gold_passage_ids, k)
            rows.append(row)
    return rows


def summarize_subset(rows: list[dict], query_ids: set[str]) -> dict[str, float | None]:
    return summarize([r for r in rows if r["query_id"] in query_ids])


def print_table(title: str, scores_by_name: dict[str, dict[str, float | None]]) -> None:
    print(f"\n{title}")
    print(f"{'variant':<15}" + "".join(f"{'recall@' + str(k):>12}" for k in KS))
    for name, scores in scores_by_name.items():
        cells = "".join(f"{scores[f'recall@{k}']:>12.3f}" if scores[f"recall@{k}"] is not None else f"{'-':>12}" for k in KS)
        print(f"{name:<15}{cells}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate query decomposition.")
    parser.add_argument("--limit", type=int, default=40, help="turns to run (0 = all)")
    parser.add_argument("--retriever", choices=["dense", "rerank"], default="dense")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="v1",
                        help="decomposition prompt version (a new version costs new API calls)")
    args = parser.parse_args(argv)

    raw = settings.data_dir / "raw" / "fiqa"
    passages = list(load_passages(raw / "fiqa.jsonl"))
    conversations, histories = plan_turns(load_conversations(raw / "fiqa"), args.limit or None)
    n_turns = sum(len(c.turns) for c in conversations)
    print(f"{n_turns} turns selected")

    llm = make_llm_from_env()
    rewrites, ok = compute_rewrites(conversations, histories, llm)  # normally all cached
    if not ok:
        return
    queries, ok = compute_decompositions(conversations, histories, llm, system=PROMPTS[args.prompt])
    print(f"new API calls this run: {llm.usage.calls} "
          f"(tokens: {llm.usage.prompt_tokens} in, {llm.usage.completion_tokens} out)")

    results_dir = settings.data_dir.parent / "results"
    results_dir.mkdir(exist_ok=True)
    turns = {t.query_id: t for c in conversations for t in c.turns}
    with open(results_dir / f"decompositions_{args.prompt}.jsonl", "w", encoding="utf-8") as out:
        for query_id, qs in queries.items():
            out.write(json.dumps({"query_id": query_id, "spoken": turns[query_id].question,
                                  "queries": qs}) + "\n")
    if not ok:
        print("\nRe-run the same command when ready; finished calls are cached.")
        return

    base = build_retriever(args.retriever, passages)
    multi = MultiQueryRetriever(base, rrf_k=settings.rrf_k)
    rows = {
        "spoken": evaluate_retrieval(conversations, base, VARIANTS["last_turn"]),
        "llm_rewrite": evaluate_retrieval(conversations, base, lambda t: rewrites[t.query_id]),
        "decomposed": evaluate_multiquery(conversations, multi, lambda t: queries[t.query_id]),
        "human_rewrite": evaluate_retrieval(conversations, base, VARIANTS["rewrite"]),
    }
    print_table(f"all {n_turns} turns ({args.retriever}, prompt {args.prompt})", {n: summarize(r) for n, r in rows.items()})

    split_ids = {qid for qid, qs in queries.items() if len(qs) > 1}
    print(f"\nturns split into several queries: {len(split_ids)}/{n_turns}   "
          f"(average queries per turn: {sum(len(q) for q in queries.values()) / len(queries):.2f})")
    if split_ids:
        print_table(f"only the {len(split_ids)} split turns",
                    {n: summarize_subset(rows[n], split_ids) for n in ("llm_rewrite", "decomposed", "human_rewrite")})
    print("\nexamples of split turns:")
    for query_id in list(split_ids)[:5]:
        print(f"  {turns[query_id].question!r}")
        for q in queries[query_id]:
            print(f"    -> {q!r}")


if __name__ == "__main__":
    main()