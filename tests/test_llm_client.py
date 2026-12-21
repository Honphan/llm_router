"""Tests for llm/client.py with a mocked transport (no network)."""

from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from llmrouter.llm.client import ChatClient, ModelCallError  # noqa: E402


def _client(handler, **kwargs) -> tuple[ChatClient, list[float]]:  # type: ignore[no-untyped-def]
    sleeps: list[float] = []
    client = ChatClient(transport=httpx.MockTransport(handler), sleep=sleeps.append, **kwargs)
    return client, sleeps


def _answer(text: str = "hello", usage: dict | None = None) -> httpx.Response:
    body: dict = {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def test_request_shape_and_usage() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return _answer("hi", {"prompt_tokens": 12, "completion_tokens": 3})

    client, _ = _client(handler, max_tokens=64)
    result = client.chat("http://h/v1/", "m", [{"role": "user", "content": "q"}], api_key="sk-1")
    assert seen["url"] == "http://h/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-1"
    assert seen["body"]["model"] == "m" and seen["body"]["max_tokens"] == 64
    assert (result.text, result.tokens_in, result.tokens_out) == ("hi", 12, 3)
    assert not result.usage_estimated and result.latency_ms >= 0


def test_no_key_no_header_and_estimated_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return _answer("x" * 40)

    client, _ = _client(handler)
    result = client.chat("http://h/v1", "m", [{"role": "user", "content": "y" * 80}])
    assert result.usage_estimated and (result.tokens_in, result.tokens_out) == (20, 10)


def test_retries_429_with_exponential_backoff() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429) if len(calls) < 3 else _answer()

    client, sleeps = _client(handler, max_retries=2, backoff_s=0.5)
    assert client.chat("http://h/v1", "m", []).text == "hello"
    assert sleeps == [0.5, 1.0]


def test_errors_become_model_call_error_without_key() -> None:
    client, sleeps = _client(lambda request: httpx.Response(503, text="busy"), max_retries=1)
    with pytest.raises(ModelCallError, match="HTTP 503") as info:
        client.chat("http://h/v1", "m", [], api_key="sk-secret")
    assert "sk-secret" not in str(info.value) and sleeps == [1.0]

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client, _ = _client(refuse)
    with pytest.raises(ModelCallError, match="ConnectError"):
        client.chat("http://h/v1", "m", [])

    client, _ = _client(lambda request: httpx.Response(200, json={"oops": 1}))
    with pytest.raises(ModelCallError, match="malformed"):
        client.chat("http://h/v1", "m", [])


def test_ping_uses_small_max_tokens() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["max_tokens"] == 8
        return _answer("OK")

    client, _ = _client(handler)
    assert client.ping("http://h/v1", "m").text == "OK"


def test_key_echoed_by_upstream_is_scrubbed() -> None:
    key = "sk-SECRET1234567890"
    body = {"error": {"message": f"Incorrect API key provided: {key}. Or ...7890"}}
    client, _ = _client(lambda request: httpx.Response(401, json=body))
    with pytest.raises(ModelCallError, match="HTTP 401") as info:
        client.chat("http://h/v1", "m", [], api_key=key)
    assert key not in str(info.value) and "7890" not in str(info.value)
    assert info.value.__cause__ is None  # nothing chained that could quote the header


@pytest.mark.parametrize(
    ("base_url", "api_key"),
    [("http:///v1", None), ("http://h/v1", "kéy-with-accent")],
)
def test_bad_url_or_key_becomes_model_call_error(base_url: str, api_key: str | None) -> None:
    client, _ = _client(lambda request: _answer())
    with pytest.raises(ModelCallError) as info:
        client.chat(base_url, "m", [], api_key=api_key)
    assert "kéy" not in str(info.value)
