from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from slrag.schemas import Conversation, Passage, Turn

QUERY_SEP = "<::>"
_SPEAKER_PREFIX = re.compile(r"^\|user\|:\s*")


def split_query_id(query_id: str) -> tuple[str, int]:
    """'abc<::>2' -> ('abc', 2). rsplit from the right so only the last separator counts."""
    conversation_id, turn = query_id.rsplit(QUERY_SEP, 1)
    return conversation_id, int(turn)


def _clean_query(text: str) -> str:
    """Drop the '|user|:' speaker tag the files put in front of every question."""
    return _SPEAKER_PREFIX.sub("", text).strip()


def _read_jsonl(path: Path) -> Iterator[dict]:
    # utf-8 explicitly: Windows would otherwise guess a legacy encoding and garble text.
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_passages(corpus_path: Path) -> Iterator[Passage]:
    for rec in _read_jsonl(corpus_path):
        yield Passage(id=rec["_id"], text=rec["text"], title=rec.get("title", ""))


def load_passages_by_id(corpus_path: Path) -> dict[str, Passage]:
    return {p.id: p for p in load_passages(corpus_path)}


def load_qrels(qrels_path: Path) -> dict[str, list[str]]:
    """query id -> list of correct passage ids (rows with score > 0)."""
    gold: dict[str, list[str]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        next(f)  # header row: query-id  corpus-id  score
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            query_id, passage_id, score = parts[0], parts[1], parts[2]
            if float(score) > 0:
                gold.setdefault(query_id, []).append(passage_id)
    return gold


def load_query_texts(path: Path) -> dict[str, str]:
    """query id -> cleaned question text."""
    return {rec["_id"]: _clean_query(rec["text"]) for rec in _read_jsonl(path)}


def load_conversations(tasks_dir: Path) -> list[Conversation]:
    """Rebuild conversations from the FiQA retrieval-task files in tasks_dir."""
    last = load_query_texts(tasks_dir / "fiqa_lastturn.jsonl")
    rewrite = load_query_texts(tasks_dir / "fiqa_rewrite.jsonl")
    gold = load_qrels(tasks_dir / "qrels" / "dev.tsv")

    by_conversation: dict[str, list[Turn]] = {}
    for query_id, question in last.items():
        conversation_id, turn_number = split_query_id(query_id)
        by_conversation.setdefault(conversation_id, []).append(
            Turn(
                conversation_id=conversation_id,
                index=turn_number,
                question=question,
                rewrite=rewrite.get(query_id),
                gold_passage_ids=gold.get(query_id, []),
            )
        )
    return [
        Conversation(id=cid, turns=sorted(turns, key=lambda t: t.index))
        for cid, turns in by_conversation.items()
    ]