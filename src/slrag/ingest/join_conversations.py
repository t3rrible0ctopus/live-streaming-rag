"""Add the information that only conversations.json has.

The retrieval-task files list just the turns that have correct passages. The
full conversations also contain the other turns (unanswerable questions,
chit-chat) plus labels for every turn: answerability, question type and
follow-up type. conversations.json has no conversation id, so we match each
task conversation to its raw conversation by comparing question TEXT.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from slrag.schemas import Conversation, Turn


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def load_raw_fiqa_conversations(path: Path) -> list[dict]:
    """conversations.json holds all four domains; keep the FiQA ones."""
    with open(path, encoding="utf-8") as f:
        everything = json.load(f)

    def domain_of(conv: dict) -> str:
        return (conv.get("domain") or conv.get("retriever", {}).get("collection", {}).get("name", "")).lower()

    return [c for c in everything if "fiqa" in domain_of(c)]


def _user_messages(raw: dict) -> list[dict]:
    return [m for m in raw.get("messages", []) if m.get("speaker") == "user"]


def _tag(enrichments: dict | None, key: str) -> str | None:
    values = (enrichments or {}).get(key) or []
    return values[0] if values else None


def _match_positions(turns: list[Turn], messages: list[dict]) -> list[int] | None:
    """Where each task turn sits among the user messages (text match, in order)."""
    positions, cursor = [], 0
    for turn in turns:
        target = _norm(turn.question)
        found = next(
            (k for k in range(cursor, len(messages)) if _norm(messages[k].get("text", "")) == target),
            None,
        )
        if found is None:
            return None
        positions.append(found)
        cursor = found + 1
    return positions


@dataclass
class JoinReport:
    matched: int = 0
    unmatched_ids: list[str] = field(default_factory=list)
    index_mismatches: int = 0  # task turn number != position among user messages


def join_conversations(
    task_conversations: list[Conversation], raw_conversations: list[dict]
) -> tuple[list[Conversation], JoinReport]:
    """Return full conversations (every user turn, with labels) plus a match report."""
    user_lists = [_user_messages(raw) for raw in raw_conversations]
    claimed: set[int] = set()
    report = JoinReport()
    joined: list[Conversation] = []

    for conv in task_conversations:
        match = None
        for i, messages in enumerate(user_lists):
            if i in claimed:
                continue
            positions = _match_positions(conv.turns, messages)
            if positions is not None:
                match = (i, positions)
                break
        if match is None:
            report.unmatched_ids.append(conv.id)
            joined.append(conv)  # keep the task-only version rather than lose it
            continue

        i, positions = match
        claimed.add(i)
        report.matched += 1
        task_turn_at = dict(zip(positions, conv.turns))
        turns = []
        for position, message in enumerate(user_lists[i]):
            enrichments = message.get("enrichments")
            base = task_turn_at.get(position)
            if base is not None and base.index != position + 1:
                report.index_mismatches += 1
            turns.append(
                Turn(
                    conversation_id=conv.id,
                    index=base.index if base else position + 1,
                    question=base.question if base else message.get("text", "").strip(),
                    rewrite=base.rewrite if base else None,
                    gold_passage_ids=list(base.gold_passage_ids) if base else [],
                    answerability=_tag(enrichments, "Answerability"),
                    question_type=_tag(enrichments, "Question Type"),
                    multi_turn=_tag(enrichments, "Multi-Turn"),
                    in_retrieval_task=base is not None,
                )
            )
        joined.append(Conversation(conv.id, turns))
    return joined, report
