from __future__ import annotations

from statistics import mean


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float | None:
    """Fraction of gold passages found in the top-k. None if there are no gold labels."""
    if not gold_ids:
        return None
    top = set(retrieved_ids[:k])
    return len(top & set(gold_ids)) / len(set(gold_ids))


def mean_ignore_none(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return mean(kept) if kept else None
