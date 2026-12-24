"""Re-fuse the SAVED BM25 and dense rankings with different weights, offline.

Needs results/bm25_baseline.jsonl and results/dense_baseline.jsonl (made by
run_eval). Nothing is re-embedded or re-searched, so it finishes in seconds.
Run from the project root:  python scripts/fusion_sweep.py [--rrf-k 60]

Caveat: the saved lists hold each retriever's top 20, while the live hybrid
retriever fuses top 50, so the equal-weight row is close to, not identical
with, the hybrid result you got from run_eval.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")  # so 'slrag' imports without installing the package

from slrag.eval.metrics import mean_ignore_none, recall_at_k
from slrag.ingest.load_mtrag import load_conversations
from slrag.retrieval.fusion import reciprocal_rank_fusion

KS = (5, 10, 20)
# (bm25 weight, dense weight). The first two rows reproduce the single
# retrievers, which makes them a built-in correctness check.
WEIGHTS = [(1, 0), (0, 1), (1, 1), (1, 2), (1, 3), (1, 5)]


def load_rankings(path: Path) -> dict[tuple[str, str], list[str]]:
    rankings = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rankings[(row["variant"], row["query_id"])] = row["retrieved"]
    return rankings


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline weighted-RRF sweep.")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    conversations = load_conversations(Path("data/raw/fiqa/fiqa"))
    gold = {t.query_id: t.gold_passage_ids for c in conversations for t in c.turns}
    bm25 = load_rankings(Path("results/bm25_baseline.jsonl"))
    dense = load_rankings(Path("results/dense_baseline.jsonl"))

    for variant in ("last_turn", "rewrite"):
        print(f"\n{variant}   (rrf k={args.rrf_k})")
        print(f"{'bm25:dense':<12}" + "".join(f"{'recall@' + str(k):>12}" for k in KS))
        for w_bm25, w_dense in WEIGHTS:
            per_k = {k: [] for k in KS}
            for (v, query_id), bm25_ids in bm25.items():
                if v != variant:
                    continue
                fused = reciprocal_rank_fusion(
                    [bm25_ids, dense[(v, query_id)]],
                    k=args.rrf_k,
                    weights=[w_bm25, w_dense],
                )
                fused_ids = [pid for pid, _ in fused]
                for k in KS:
                    per_k[k].append(recall_at_k(fused_ids, gold[query_id], k))
            label = f"{w_bm25}:{w_dense}"
            print(f"{label:<12}" + "".join(f"{mean_ignore_none(per_k[k]):>12.3f}" for k in KS))


if __name__ == "__main__":
    main()