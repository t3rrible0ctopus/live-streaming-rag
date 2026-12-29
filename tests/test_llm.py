import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from slrag.llm import CachedLLM, make_llm_from_env
from slrag.llm_openai import OpenAICompatibleClient


class MockState:
    def __init__(self):
        self.requests = []
        self.fail_next = 0       # answer this many requests with 429 first
        self.send_usage = True   # include token counts in the streamed reply
        self.url = ""


@pytest.fixture
def server():
    """A tiny local stand-in for an OpenAI-compatible provider."""
    state = MockState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code, payload, headers=None):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(body)
            if state.fail_next > 0:
                state.fail_next -= 1
                self._send_json(429, {"error": {"message": "rate limited"}}, {"retry-after": "0"})
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("Hel", "lo ", "there"):
                    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                             "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                if state.send_usage:
                    last = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                            "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}
                    self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self._send_json(200, {
                    "id": "c", "object": "chat.completion", "created": 0, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "hello"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                })

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    yield state
    httpd.shutdown()


def client(server, **kwargs):
    return OpenAICompatibleClient(base_url=server.url, api_key="test", model="m", **kwargs)


def test_complete_returns_text_and_counts_tokens(server):
    llm = client(server)
    assert llm.complete("sys", "hi") == "hello"
    assert (llm.usage.calls, llm.usage.prompt_tokens, llm.usage.completion_tokens) == (1, 10, 2)
    sent = server.requests[0]
    assert sent["model"] == "m" and sent["temperature"] == 0.0
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_stream_yields_pieces_in_order_and_counts_tokens(server):
    llm = client(server)
    assert list(llm.stream("sys", "hi")) == ["Hel", "lo ", "there"]
    assert (llm.usage.prompt_tokens, llm.usage.completion_tokens) == (12, 3)


def test_stream_without_token_counts_is_recorded_as_unknown(server):
    server.send_usage = False
    llm = client(server)
    assert "".join(llm.stream("sys", "hi")) == "Hello there"
    assert llm.usage.calls == 1 and llm.usage.calls_without_usage == 1


def test_rate_limited_request_is_retried(server):
    server.fail_next = 1
    llm = client(server, max_retries=3)
    assert llm.complete("sys", "hi") == "hello"
    assert len(server.requests) == 2  # one 429, then success


def test_cache_avoids_repeat_calls_but_not_new_prompts(server, tmp_path):
    llm = CachedLLM(client(server), tmp_path)
    assert llm.complete("sys", "same") == "hello"
    assert llm.complete("sys", "same") == "hello"
    assert len(server.requests) == 1
    llm.complete("sys", "different")
    assert len(server.requests) == 2


def test_stream_is_never_served_from_cache(server, tmp_path):
    llm = CachedLLM(client(server), tmp_path)
    list(llm.stream("sys", "q"))
    list(llm.stream("sys", "q"))
    assert len(server.requests) == 2


def test_factory_builds_client_from_settings(tmp_path):
    env = {"LLM_PROVIDER": "groq", "LLM_API_KEY": "k", "LLM_MODEL": "some-model"}
    llm = make_llm_from_env(env, cache=False)
    assert llm.model == "some-model"


def test_factory_names_every_missing_setting():
    with pytest.raises(RuntimeError) as error:
        make_llm_from_env({}, cache=False)
    message = str(error.value)
    assert "LLM_PROVIDER" in message and "LLM_API_KEY" in message and "LLM_MODEL" in message


def test_unknown_provider_needs_an_explicit_base_url():
    env = {"LLM_PROVIDER": "mystery", "LLM_API_KEY": "k", "LLM_MODEL": "m"}
    with pytest.raises(RuntimeError):
        make_llm_from_env(env, cache=False)
    env["LLM_BASE_URL"] = "http://localhost:1234/v1"
    assert make_llm_from_env(env, cache=False).model == "m"


class FakeTime:
    """A clock where sleeping just moves the time forward, so tests never actually wait."""

    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += seconds


def test_requests_are_paced_to_the_per_minute_cap(server):
    t = FakeTime()
    llm = client(server, requests_per_minute=10, clock=t.clock, sleep=t.sleep)
    llm.complete("sys", "a")      # first call: nothing to wait for
    llm.complete("sys", "b")      # second call: must wait the full 6 seconds
    t.now += 10                   # plenty of time passes on its own...
    llm.complete("sys", "c")      # ...so no extra waiting is needed
    assert t.sleeps == [6.0]


def test_no_pacing_when_no_cap_is_set(server):
    t = FakeTime()
    llm = client(server, clock=t.clock, sleep=t.sleep)
    llm.complete("sys", "a")
    llm.complete("sys", "b")
    assert t.sleeps == []


def test_extra_body_fields_reach_the_provider(server):
    llm = client(server, extra_body={"reasoning_effort": "low"})
    llm.complete("sys", "hi")
    list(llm.stream("sys", "hi"))
    assert all(r["reasoning_effort"] == "low" for r in server.requests)


def test_cache_separates_different_extra_body_settings(server, tmp_path):
    low = CachedLLM(client(server, extra_body={"reasoning_effort": "low"}), tmp_path)
    high = CachedLLM(client(server, extra_body={"reasoning_effort": "high"}), tmp_path)
    low.complete("sys", "q")
    high.complete("sys", "q")
    assert len(server.requests) == 2


def test_factory_reads_effort_and_rate_cap():
    env = {"LLM_PROVIDER": "groq", "LLM_API_KEY": "k", "LLM_MODEL": "m",
           "LLM_REASONING_EFFORT": "low", "LLM_RPM": "9"}
    llm = make_llm_from_env(env, cache=False)
    assert llm.extra_body == {"reasoning_effort": "low"}
    assert llm.requests_per_minute == 9.0


def test_exhausted_retries_raise_a_clear_rate_limit_error(server):
    from slrag.llm import LLMRateLimited

    server.fail_next = 10
    with pytest.raises(LLMRateLimited):
        client(server, max_retries=1).complete("sys", "hi")


def test_rate_limit_is_also_reported_when_streaming(server):
    from slrag.llm import LLMRateLimited

    server.fail_next = 10
    with pytest.raises(LLMRateLimited):
        list(client(server, max_retries=1).stream("sys", "hi"))


def test_unreachable_provider_raises_a_clear_connection_error():
    from slrag.llm import LLMConnectionFailed, LLMUnavailable

    dead = OpenAICompatibleClient(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", max_retries=0)
    with pytest.raises(LLMConnectionFailed) as error:
        dead.complete("sys", "hi")
    assert isinstance(error.value, LLMUnavailable)
    with pytest.raises(LLMConnectionFailed):
        list(dead.stream("sys", "hi"))
