from __future__ import annotations

import time
from typing import Iterator


def simulate_stream(
    text: str, words_per_second: float = 3.0, sleep: bool = False
) -> Iterator[str]:
    """Yield the growing partial transcript one word at a time.

    Stands in for streaming ASR. Set sleep=True to emulate real-time pacing.
    """
    words = text.split()
    delay = 1.0 / words_per_second if words_per_second > 0 else 0.0
    for i in range(1, len(words) + 1):
        if sleep:
            time.sleep(delay)
        yield " ".join(words[:i])
