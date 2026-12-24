import sys
import time

sys.path.insert(0, "src")  # so 'slrag' imports without installing the package

from slrag.llm import make_llm_from_env

HINTS = {
    "AuthenticationError": "The API key was rejected. Re-copy it into .env (no quotes or spaces).",
    "NotFoundError": "The model id wasn't found. Copy an exact id from your provider's model list.",
    "PermissionDeniedError": "The key can't use this model or region. Try another model.",
    "RateLimitError": "You've hit a free-tier limit. Wait a bit, or check your provider's limits page.",
    "APIConnectionError": "Couldn't reach the provider. Check your internet connection and base URL.",
}

try:
    llm = make_llm_from_env(cache=False)  # no cache: we want real timings here
    print("model:", llm.model)

    start = time.perf_counter()
    first = None
    pieces = []
    for piece in llm.stream("You are concise.", "Say hello in five words."):
        if first is None:
            first = time.perf_counter() - start
        pieces.append(piece)
    total = time.perf_counter() - start
    print("streamed reply:", "".join(pieces).strip())
    print(f"time to first token: {first:.2f}s   total: {total:.2f}s")

    print("complete() reply:", llm.complete("You are concise.", "Name one stock-market index.").strip())
    print("usage so far:", llm.usage)
except Exception as error:
    name = type(error).__name__
    print(f"{name}: {error}")
    if name in HINTS:
        print("hint:", HINTS[name])
    elif isinstance(error, RuntimeError):
        print("hint: fill in the missing values in your .env file (see .env.example).")
    sys.exit(1)