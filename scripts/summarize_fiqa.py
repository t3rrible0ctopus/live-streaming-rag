"""Run the real loaders on the real FiQA files and print what came out.

Run from the project root:  python scripts/summarize_fiqa.py
"""
import sys
from pathlib import Path

sys.path.insert(0, "src")  # so 'slrag' imports without installing the package

from slrag.ingest.load_mtrag import load_conversations, load_passages_by_id

RAW = Path("data/raw/fiqa")
TASKS = RAW / "fiqa"

passages = load_passages_by_id(RAW / "fiqa.jsonl")
convs = load_conversations(TASKS)
turns = [t for c in convs for t in c.turns]

print("passages:", len(passages))
print("conversations:", len(convs))
print("turns:", len(turns), f"(avg {len(turns) / len(convs):.1f} per conversation)")

with_gold = [t for t in turns if t.gold_passage_ids]
print("turns with gold passages:", len(with_gold))
print("avg gold passages per such turn:",
      round(sum(len(t.gold_passage_ids) for t in with_gold) / max(len(with_gold), 1), 2))

# Does every gold id exist in the corpus? (should be all of them)
missing = [g for t in turns for g in t.gold_passage_ids if g not in passages]
print("gold ids missing from corpus:", len(missing))

# Are turn numbers contiguous (1,2,3...) within each conversation?
gaps = [c.id for c in convs if [t.index for t in c.turns] != list(range(1, len(c.turns) + 1))]
print("conversations with gaps in turn numbers:", len(gaps))

# How many turns would actually be changed by a human rewrite?
changed = [t for t in turns if t.rewrite and t.rewrite != t.question]
print("turns where the rewrite differs from the spoken question:", len(changed))

print("\nexample turn that needs rewriting:")
if changed:
    t = changed[0]
    print("  said:    ", t.question)
    print("  rewrite: ", t.rewrite)
    print("  gold:    ", t.gold_passage_ids[:3])