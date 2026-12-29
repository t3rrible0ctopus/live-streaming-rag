from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    title: str = ""


@dataclass
class Turn:
    conversation_id: str
    index: int  # 1-based; this is the N in the "<conversation_id><::>N" query ids
    question: str  # the user's last utterance, exactly as spoken (may lean on earlier turns)
    rewrite: str | None = None  # human-written standalone version of the question
    gold_passage_ids: list[str] = field(default_factory=list)
    # Not in the task files; filled in later by joining conversations.json
    answerability: str | None = None
    reference_answer: str | None = None
    question_type: str | None = None
    multi_turn: str | None = None  # e.g. "Follow-up", "Clarification", "N/A"
    in_retrieval_task: bool = True  # False for turns the retrieval files skip

    @property
    def query_id(self) -> str:
        return f"{self.conversation_id}<::>{self.index}"


@dataclass
class Conversation:
    id: str
    turns: list[Turn]


@dataclass(frozen=True)
class Hit:
    passage_id: str
    score: float


@dataclass
class TurnMetrics:
    conversation_id: str
    turn_index: int
    recall_at_k: float | None = None
    groundedness: float | None = None
    ttft_s: float | None = None
    cost_usd: float | None = None
