from __future__ import annotations

from typing import Iterator, Protocol


class LLMClient(Protocol):
    """Provider-agnostic interface. Implement once you pick a provider."""

    def complete(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]: ...
