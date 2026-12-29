"""Client for any provider that implements the OpenAI chat-completions API."""
from __future__ import annotations

import time
from typing import Callable, Iterator

from slrag.llm import LLMConnectionFailed, LLMRateLimited, Usage


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,  # 0 = as repeatable as the provider allows
        max_retries: int = 3,
        timeout: float = 60.0,
        requests_per_minute: float | None = None,  # stay under a provider's per-minute cap
        extra_body: dict | None = None,  # provider-specific fields, e.g. {"reasoning_effort": "low"}
        clock: Callable[[], float] = time.monotonic,  # injectable so tests need no real waiting
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # Imported here so the rest of the project works without the SDK installed.
        from openai import APIConnectionError, OpenAI, RateLimitError

        self._rate_limit_error = RateLimitError
        self._connection_error = APIConnectionError
        self.model = model
        self.temperature = temperature
        self.usage = Usage()
        self.extra_body = extra_body
        self.requests_per_minute = requests_per_minute
        self._min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._clock = clock
        self._sleep = sleep
        self._last_request: float | None = None
        # The SDK retries rate-limit (429) and server errors itself, with
        # growing waits, and obeys the provider's retry-after hint.
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries, timeout=timeout
        )

    def _messages(self, system: str, user: str) -> list[dict]:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _pace(self) -> None:
        """Sleep just long enough to keep under the requests-per-minute cap.

        Cheaper than bouncing off 429 errors: a rejected request can still
        count against your quota, and each retry wastes time.
        """
        now = self._clock()
        if self._last_request is not None and self._min_interval:
            wait = self._min_interval - (now - self._last_request)
            if wait > 0:
                self._sleep(wait)
                now = self._clock()
        self._last_request = now

    def _request_kwargs(self, system: str, user: str) -> dict:
        kwargs = {
            "model": self.model,
            "messages": self._messages(system, user),
            "temperature": self.temperature,
        }
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body  # the SDK merges these into the JSON body
        return kwargs

    def complete(self, system: str, user: str) -> str:
        self._pace()
        try:
            response = self._client.chat.completions.create(**self._request_kwargs(system, user))
        except self._rate_limit_error as error:
            raise LLMRateLimited(str(error)) from error
        except self._connection_error as error:
            raise LLMConnectionFailed(str(error)) from error
        self._record(response.usage)
        return response.choices[0].message.content or ""

    def stream(self, system: str, user: str) -> Iterator[str]:
        self._pace()
        try:
            stream = self._client.chat.completions.create(
                **self._request_kwargs(system, user), stream=True
            )
        except self._rate_limit_error as error:
            raise LLMRateLimited(str(error)) from error
        except self._connection_error as error:
            raise LLMConnectionFailed(str(error)) from error
        reported = None
        try:
            for chunk in stream:
                if getattr(chunk, "usage", None):  # some providers send totals in the last chunk
                    reported = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            self._record(reported)

    def _record(self, usage) -> None:
        if usage is None:
            self.usage.record_unknown()
        else:
            self.usage.record(usage.prompt_tokens, usage.completion_tokens)
