"""The LLM interface the pipeline codes against, plus small helpers around it.

Pipeline code only ever sees `LLMClient`. Which provider sits behind it
(Groq, Gemini, OpenRouter, ...) is a configuration choice, not a code change.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Protocol

from slrag.config import settings

# Providers that speak the "OpenAI chat completions" protocol, so one client
# class can talk to all of them. Only the web address differs.
PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}


class LLMUnavailable(RuntimeError):
    """The provider can't be used right now. Long jobs catch this, save what
    they have, and stop cleanly instead of crashing; cached work is kept."""


class LLMRateLimited(LLMUnavailable):
    """The provider kept refusing with 'too many requests' even after retries.
    On a free tier this usually means the daily quota is used up."""


class LLMConnectionFailed(LLMUnavailable):
    """We could not reach the provider at all (no internet, DNS failure, VPN, timeout)."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]: ...


@dataclass
class Usage:
    """Running totals, used later for the 'cost per turn' metric."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls_without_usage: int = 0  # calls where the provider sent no token counts

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    def record_unknown(self) -> None:
        self.calls += 1
        self.calls_without_usage += 1


class CachedLLM:
    """Remembers `complete()` answers on disk, keyed by model + prompt.

    On a free tier every call is precious. With this wrapper, re-running an
    experiment (or resuming one that hit a rate limit halfway) only spends
    calls on prompts it has never seen. `stream()` is deliberately NOT cached:
    it is what we time, and a cached answer would make latency look instant.
    """

    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self._inner = inner
        self._dir = cache_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name: str):  # expose .model, .usage, ... of the wrapped client
        return getattr(self._inner, name)

    def _path(self, system: str, user: str) -> Path:
        key = json.dumps(
            [
                getattr(self._inner, "model", ""),
                getattr(self._inner, "temperature", None),
                getattr(self._inner, "extra_body", None),
                system,
                user,
            ]
        )
        return self._dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")

    def complete(self, system: str, user: str) -> str:
        path = self._path(system, user)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        text = self._inner.complete(system, user)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"text": text}), encoding="utf-8")
        tmp.replace(path)  # rename last, so a crash never leaves a half-written entry
        return text

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from self._inner.stream(system, user)


def make_llm_from_env(env: Mapping[str, str] | None = None, cache: bool = True) -> LLMClient:
    """Build the LLM client from settings in the environment or a .env file.

    LLM_PROVIDER  groq | gemini | openrouter   (or set LLM_BASE_URL yourself)
    LLM_API_KEY   your key
    LLM_MODEL     a model id from your provider's current model list
    LLM_REASONING_EFFORT  optional: low | medium | high (for reasoning models)
    LLM_RPM       optional: max requests per minute to send (stay under your cap)
    """
    if env is None:
        from dotenv import load_dotenv

        load_dotenv()  # reads .env from the working directory, if there is one
        env = os.environ

    provider = env.get("LLM_PROVIDER", "").lower()
    base_url = env.get("LLM_BASE_URL") or PROVIDER_URLS.get(provider)
    api_key = env.get("LLM_API_KEY")
    model = env.get("LLM_MODEL")

    missing = [
        name
        for name, value in (
            ("LLM_PROVIDER (groq/gemini/openrouter) or LLM_BASE_URL", base_url),
            ("LLM_API_KEY", api_key),
            ("LLM_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise RuntimeError("Missing LLM settings: " + "; ".join(missing))

    from slrag.llm_openai import OpenAICompatibleClient

    effort = env.get("LLM_REASONING_EFFORT")
    rpm = env.get("LLM_RPM")
    client = OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        requests_per_minute=float(rpm) if rpm else None,
        extra_body={"reasoning_effort": effort} if effort else None,
    )
    if not cache:
        return client
    return CachedLLM(client, settings.data_dir / "processed" / "llm_cache")
