"""Check the conversations.json join on the real data.

Run from the project root:  python scripts/summarize_join.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")

from slrag.ingest.join_conversations import join_conversations, load_raw_fiqa_conversations
from slrag.ingest.load_mtrag import load_conversations

RAW = Path("data/raw/fiqa")
task = load_conversations(RAW / "fiqa")
raw = load_raw_fiqa_conversations(RAW / "conversations.json")
joined, report = join_conversations(task, raw)

turns = [t for c in joined for t in c.turns]
print(f"task conversations: {len(task)}   raw FiQA conversations: {len(raw)}")
print(f"matched: {report.matched}   unmatched: {len(report.unmatched_ids)}")
print(f"turn-number mismatches (task N != position): {report.index_mismatches}")
print(f"turns after join: {len(turns)}   (task files had {sum(len(c.turns) for c in task)})")
print(f"recovered turns the retrieval files skip: {sum(not t.in_retrieval_task for t in turns)}")
print("answerability:", dict(Counter(t.answerability for t in turns)))
print("question type:", dict(Counter(t.question_type for t in turns)))
print("multi-turn:   ", dict(Counter(t.multi_turn for t in turns)))
skipped = [t for t in turns if not t.in_retrieval_task]
print("\nexamples of recovered turns:")
for t in skipped[:6]:
    print(f"  [{t.answerability}] {t.question[:90]!r}")
