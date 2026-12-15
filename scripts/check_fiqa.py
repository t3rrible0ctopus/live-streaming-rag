"""Sanity-check the FiQA files BEFORE writing the real loader.

Run from the project root:  python check_fiqa.py
Read-only: it prints facts about the data and changes nothing.
"""
import json
from collections import Counter
from pathlib import Path

RAW = Path("data/raw/fiqa")   # fiqa.jsonl and conversations.json live here
TASKS = RAW / "fiqa"          # the inner folder: query files + qrels/


def show_first_lines(path, n=2, width=300):
    """Print the first n lines of a text file, cut to `width` characters."""
    with open(path, encoding="utf-8") as f:
        for _, line in zip(range(n), f):
            print("   ", line.strip()[:width])


# 1) Corpus: how many passages, and what do their records look like?
print("== corpus ==")
corpus_ids = set()
first = None
with open(RAW / "fiqa.jsonl", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        first = first or rec
        corpus_ids.add(rec["_id"])
print("passages:", len(corpus_ids))
print("fields:", list(first.keys()))
print("sample _id:", first["_id"])

# 2) Qrels: which passages are marked correct for which query?
print("\n== qrels ==")
qrels_ids, query_ids = [], set()
with open(TASKS / "qrels" / "dev.tsv", encoding="utf-8") as f:
    next(f)  # skip the header row
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        query_ids.add(parts[0])
        qrels_ids.append(parts[1])
print("rows:", len(qrels_ids), "| distinct queries:", len(query_ids))

# 3) The ID question: do qrels passage IDs match corpus IDs as-is,
#    or only after dropping the last two '-' parts?
exact = sum(c in corpus_ids for c in qrels_ids)
stripped = sum(c.rsplit("-", 2)[0] in corpus_ids for c in qrels_ids)
print(f"exact match in corpus:          {exact}/{len(qrels_ids)}")
print(f"match after stripping 2 parts:  {stripped}/{len(qrels_ids)}")

# 4) Conversations: which domains are in the file, and how is a record keyed?
print("\n== conversations ==")
with open(RAW / "conversations.json", encoding="utf-8") as f:
    convs = json.load(f)
print("total conversations:", len(convs))
print("top-level keys:", list(convs[0].keys()))
names = Counter(
    c.get("retriever", {}).get("collection", {}).get("name", "?") for c in convs
)
print("collections:", dict(names))

fiqa = [
    c for c in convs
    if "fiqa" in c.get("retriever", {}).get("collection", {}).get("name", "").lower()
]
print("FiQA conversations:", len(fiqa))
if fiqa:
    c = fiqa[0]
    extra = {k: str(v)[:60] for k, v in c.items()
             if k not in ("messages", "retriever", "generator")}
    print("non-message fields of first FiQA conv:", extra)
    users = [m for m in c["messages"] if m["speaker"] == "user"][:3]
    for m in users:
        print("  user:", m["text"][:120], "|", m.get("enrichments"))

# 5) The three query files: what do their records look like?
for name in ("fiqa_lastturn.jsonl", "fiqa_rewrite.jsonl", "fiqa_questions.jsonl"):
    print(f"\n== {name} ==")
    show_first_lines(TASKS / name)