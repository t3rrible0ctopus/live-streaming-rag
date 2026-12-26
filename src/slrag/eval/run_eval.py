"""Measure retrieval quality on the FiQA turns.

Run (from the project root, venv active):
    python -m slrag.eval.run_eval --retriever bm25
    python -m slrag.eval.run_eval --retriever dense
    python -m slrag.eval.run_eval --retriever hybrid
    python -m slrag.eval.run_eval --retriever rerank --candidates 20

For each query variant it asks the retriever for the top results, compares
them with the labelled correct passages, and reports average recall@k.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Callable, Sequence

from slrag.config import settings
from slrag.eval.metrics import mean_ignore_none, recall_at_k
from slrag.ingest.load_mtrag import load_conversations, load_passages
from slrag.retrieval.base import Retriever
from slrag.retrieval.bm25 import BM25Retriever
from slrag.schemas import Conversation, Turn

KS = (5, 10, 20)

# Which text do we send to the retriever for a turn?
VARIANTS: dict[str, Callable[[Turn], str]] = {
    "last_turn": lambda t: t.question,                # exactly what the user said
    "rewrite": lambda t: t.rewrite or t.question,     # human-written standalone version
}


def evaluate_retrieval(
    conversations: Sequence[Conversation],
    retriever: Retriever,
    query_for_turn: Callable[[Turn], str],
    ks: Sequence[int] = KS,
) -> list[dict]:
    """One result row per turn: the query, what came back, and recall at each k."""
    rows = []
    for conversation in conversations:
        for turn in conversation.turns:
            query = query_for_turn(turn)
            # Ask once for the largest k; smaller k's are just prefixes of that list.
            hits = retriever.search(query, max(ks))
            retrieved = [h.passage_id for h in hits]
            row = {"query_id": turn.query_id, "query": query, "retrieved": retrieved}
            for k in ks:
                row[f"recall@{k}"] = recall_at_k(retrieved, turn.gold_passage_ids, k)
            rows.append(row)
    return rows


def summarize(rows: list[dict], ks: Sequence[int] = KS) -> dict[str, float | None]:
    """Average each recall@k over all turns (turns without gold labels are skipped)."""
    return {f"recall@{k}": mean_ignore_none([r[f"recall@{k}"] for r in rows]) for k in ks}


def _dense_retriever(passages: list) -> Retriever:
    # Imported here: dense needs the optional sentence-transformers install.
    from slrag.retrieval.dense import DenseRetriever, SentenceTransformerEncoder

    encoder = SentenceTransformerEncoder()
    cache_dir = settings.data_dir / "processed" / f"emb_{encoder.slug}"
    return DenseRetriever.build(passages, encoder, cache_dir)


def build_retriever(name: str, passages: list, candidates: int = 20) -> Retriever:
    if name == "bm25":
        return BM25Retriever(passages)
    if name == "dense":
        return _dense_retriever(passages)
    if name == "hybrid":
        from slrag.retrieval.hybrid import HybridRetriever

        return HybridRetriever(
            [BM25Retriever(passages), _dense_retriever(passages)], rrf_k=settings.rrf_k
        )
    if name == "rerank":
        # Dense search finds `candidates` passages; a cross-encoder reorders them.
        from slrag.retrieval.rerank import CrossEncoderScorer, RerankingRetriever

        return RerankingRetriever(
            _dense_retriever(passages),
            {p.id: p for p in passages},
            CrossEncoderScorer(),
            candidates=candidates,
        )
    raise ValueError(f"unknown retriever: {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval quality on the FiQA turns.")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid", "rerank"], default="bm25")
    parser.add_argument("--candidates", type=int, default=20,
                        help="for rerank: how many first-stage results to reorder")
    args = parser.parse_args(argv)

    raw = settings.data_dir / "raw" / "fiqa"

    start = time.perf_counter()
    passages = list(load_passages(raw / "fiqa.jsonl"))
    conversations = load_conversations(raw / "fiqa")
    print(f"loaded {len(passages)} passages, {len(conversations)} conversations "
          f"in {time.perf_counter() - start:.1f}s")

    start = time.perf_counter()
    retriever = build_retriever(args.retriever, passages, args.candidates)
    print(f"built {args.retriever} retriever in {time.perf_counter() - start:.1f}s")

    results_dir = settings.data_dir.parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"{args.retriever}_baseline.jsonl"

    print(f"\n{'variant':<12}" + "".join(f"{'recall@' + str(k):>12}" for k in KS))
    with open(out_path, "w", encoding="utf-8") as out:
        for name, query_for_turn in VARIANTS.items():
            rows = evaluate_retrieval(conversations, retriever, query_for_turn)
            scores = summarize(rows)
            print(f"{name:<12}" + "".join(f"{scores[f'recall@{k}']:>12.3f}" for k in KS))
            for row in rows:  # keep every turn's result so we can study the failures later
                out.write(json.dumps({"variant": name, **row}) + "\n")
    print(f"\nper-turn results saved to {out_path}")


if __name__ == "__main__":
    main()