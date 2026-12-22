"""Tests for ui/client.py: HTTP calls to the Router API and error mapping (mocked transport)."""

from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from llmrouter.ui.client import ApiClient, ApiError  # noqa: E402


def _client(handler) -> ApiClient:  # type: ignore[no-untyped-def]
    return ApiClient("http://api/", transport=httpx.MockTransport(handler))


def test_paths_and_bodies() -> None:
    seen: list[tuple[str, str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path == "/api/tiers/names":
            return httpx.Response(200, json={"names": [{"name": "x", "tier": 1}]})
        return httpx.Response(200, json={"ok": True})

    client = _client(handler)
    client.chat([{"role": "user", "content": "q"}])
    client.put_config({"small": 1, "strong": 2, "target_strong_pct": 30})
    client.feedback(7, -1)
    assert client.delete_model(3) is None
    assert client.tier_names("x") == [{"name": "x", "tier": 1}]
    assert seen[0] == (
        "POST",
        "/v1/chat/completions",
        {"model": "router", "messages": [{"role": "user", "content": "q"}]},
    )
    assert seen[1][:2] == ("PUT", "/api/config")
    assert seen[2][2] == {"request_id": 7, "thumbs": -1}
    assert seen[3][:2] == ("DELETE", "/api/models/3")


def test_error_details() -> None:
    client = _client(
        lambda request: httpx.Response(
            422, json={"detail": {"errors": ["Small tier must be lower"], "warnings": []}}
        )
    )
    with pytest.raises(ApiError) as info:
        client.put_config({})
    assert info.value.status == 422 and info.value.messages() == ["Small tier must be lower"]

    client = _client(lambda request: httpx.Response(409, json={"detail": "chưa cấu hình"}))
    with pytest.raises(ApiError) as info:
        client.chat([])
    assert info.value.messages() == ["chưa cấu hình"]

    client = _client(
        lambda request: httpx.Response(422, json={"detail": [{"msg": "too big", "loc": ["x"]}]})
    )
    with pytest.raises(ApiError) as info:
        client.check_config({})
    assert info.value.messages() == ["too big"]


def test_connection_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError, match="không kết nối được") as info:
        _client(refuse).status()
    assert info.value.status == 0
