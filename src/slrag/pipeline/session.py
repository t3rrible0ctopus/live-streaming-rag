from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SessionMemory:
    """Session-scoped only: lives in memory, never persisted across sessions."""

    questions: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
