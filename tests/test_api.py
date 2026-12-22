"""Tests for api/app.py: OpenAI-compatible chat, fallback, library, configuration, statistics.

The router and gate are the deterministic fakes of ``fakes.py`` (longer prompt -> Strong,
"math" in the prompt -> Math); model endpoints are an ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cryptography")

import httpx  # noqa: E402
from cryptography.fernet import Fernet  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from fakes import LengthRouter, WordGate  # noqa: E402
from llmrouter.api.app import create_app  # noqa: E402
from llmrouter.library.profiles import TierTable  # noqa: E402
from llmrouter.llm.client import ChatClient  # noqa: E402
from llmrouter.routing import RoleRouter  # noqa: E402
from llmrouter.store.crypto import KeyCipher  # noqa: E402
from llmrouter.store.db import Store  # noqa: E402

REFERENCE = LengthRouter().tier_scores(["x" * n for n in range(60)])
CONFIG = {
    "api": {"allowed_hosts": ["testserver"]},
    "library": {"math_name_patterns": ["math"], "min_tier_gap": 2},
    "serving": {"default_target_strong_pct": 50},
    "secrets": {"env_var": "TEST_ROUTER_KEY"},
}
TIERS = {"meta-llama/Meta-Llama-3-8B-Instruct": 2, "meta-llama/Meta-Llama-3-70B-Instruct": 5}
LONG = "please explain this rather long and detailed question about history"
SHORT = "hi there"


class FakeEndpoints:
    """Answers ``<model> says hi``; models named in ``down`` fail with HTTP 500."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.calls: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append({**body, "auth": request.headers.get("authorization")})
        if body["model"] in self.down:
            return httpx.Response(500, text="boom")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": f"{body['model']} says hi"}}
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )


@pytest.fixture
def endpoints() -> FakeEndpoints:
    return FakeEndpoints()


def _app(
    tmp_path: Path, endpoints: FakeEndpoints, role_router: RoleRouter | None = None
) -> TestClient:
    store = Store(tmp_path / "db.sqlite", KeyCipher(Fernet.generate_key()))
    client = ChatClient(transport=httpx.MockTransport(endpoints), max_retries=0)
    app = create_app(
        CONFIG,
        store=store,
        role_router=role_router or RoleRouter(WordGate(), 0.5, LengthRouter(), REFERENCE),
        tiers=TierTable(TIERS, 5),
        chat_client=client,
    )
    return TestClient(app)


@pytest.fixture
def api(tmp_path: Path, endpoints: FakeEndpoints) -> TestClient:
    return _app(tmp_path, endpoints)


def _add(api: TestClient, name: str, **fields: Any) -> dict[str, Any]:
    response = api.post("/api/models", json={"name": name, "base_url": "http://h/v1", **fields})
    assert response.status_code == 201, response.text
    return response.json()


def _three_models(api: TestClient) -> dict[str, int]:
    math = _add(api, "qwen2-math:7b", input_usd_per_mtok=0.1, output_usd_per_mtok=0.1)
    small = _add(api, "llama3.1:8b", tier=2, input_usd_per_mtok=0.1, output_usd_per_mtok=0.2)
    strong = _add(api, "llama3.3:70b", tier=5, input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)
    return {"math": math["id"], "small": small["id"], "strong": strong["id"]}


def _chat(api: TestClient, prompt: str) -> httpx.Response:
    return api.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": prompt}]}
    )


def test_models_endpoint(api: TestClient) -> None:
    assert api.get("/v1/models").json()["data"][0]["id"] == "router"


def test_add_model_fills_tier_from_training_data(api: TestClient) -> None:
    exact = _add(api, "Meta-Llama-3-70B-Instruct")
    assert (exact["tier"], exact["tier_source"]) == (5, "train_data")
    fuzzy = _add(api, "llama3.1:8b")
    assert fuzzy["tier"] is None
    assert fuzzy["tier_candidates"][0]["name"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    confirmed = api.put(
        f"/api/models/{fuzzy['id']}",
        json={"tier": 2, "matched_name": "meta-llama/Meta-Llama-3-8B-Instruct"},
    ).json()
    assert (confirmed["tier"], confirmed["tier_source"]) == (2, "train_data")
    manual = api.put(f"/api/models/{fuzzy['id']}", json={"tier": 3}).json()
    assert (manual["tier"], manual["tier_source"], manual["matched_name"]) == (3, "manual", None)
    assert manual["likely_role"] == "small"
    names = api.get("/api/tiers/names", params={"q": "llama 70b"}).json()["names"]
    assert names == [{"name": "meta-llama/Meta-Llama-3-70B-Instruct", "tier": 5}]


def test_api_key_never_returned(api: TestClient, endpoints: FakeEndpoints) -> None:
    model = _add(api, "hosted", tier=5, api_key="sk-secret-abc")
    assert model["has_api_key"] and "sk-secret" not in json.dumps(api.get("/api/models").json())
    assert api.post(f"/api/models/{model['id']}/test").json()["ok"]
    assert endpoints.calls[-1]["auth"] == "Bearer sk-secret-abc"


def test_three_role_routing_and_routing_field(api: TestClient, endpoints: FakeEndpoints) -> None:
    ids = _three_models(api)
    saved = api.put("/api/config", json={**ids, "target_strong_pct": 50})
    assert saved.status_code == 200 and saved.json()["check"]["router_on"]
    assert saved.json()["alpha"] is not None

    answers = {prompt: _chat(api, prompt).json() for prompt in ("a math question", SHORT, LONG)}
    roles = {prompt: a["routing"]["role"] for prompt, a in answers.items()}
    assert roles == {"a math question": "math", SHORT: "small", LONG: "strong"}
    strong = answers[LONG]
    assert strong["choices"][0]["message"]["content"] == "llama3.3:70b says hi"
    assert (
        strong["routing"]["label"] == "Khó"
        and strong["routing"]["p_strong"] >= strong["routing"]["alpha"]
    )
    # cost = (1000 * 1.0 + 500 * 2.0) / 1e6
    assert strong["routing"]["cost_usd"] == pytest.approx(0.002)
    assert strong["usage"]["total_tokens"] == 1500
    assert answers[SHORT]["routing"]["cost_usd"] == pytest.approx((1000 * 0.1 + 500 * 0.2) / 1e6)

    stats = api.get("/api/stats").json()
    assert stats["role_counts"] == {"math": 1, "small": 1, "strong": 1}
    assert stats["all_strong_cost_usd"] == pytest.approx(3 * 0.002)


def test_whole_conversation_is_sent(api: TestClient, endpoints: FakeEndpoints) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    history = [
        {"role": "user", "content": LONG},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": SHORT},
    ]
    answer = api.post("/v1/chat/completions", json={"messages": history}).json()
    assert answer["routing"]["role"] == "small"  # routed on the last user message only
    assert [m["content"] for m in endpoints.calls[-1]["messages"]] == [
        LONG,
        "earlier answer",
        SHORT,
    ]


def test_fallback_strong_to_small(api: TestClient, endpoints: FakeEndpoints) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    endpoints.down.add("llama3.3:70b")
    routing = _chat(api, LONG).json()["routing"]
    assert (routing["decided_role"], routing["role"], routing["fallback_from"]) == (
        "strong",
        "small",
        "strong",
    )
    assert "HTTP 500" in routing["errors"][0]
    assert api.get("/api/stats").json()["n_fallback"] == 1


def test_all_models_down_returns_502_and_logs(api: TestClient, endpoints: FakeEndpoints) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    endpoints.down.update({"llama3.1:8b", "llama3.3:70b"})
    response = _chat(api, SHORT)
    assert response.status_code == 502 and len(response.json()["detail"]["errors"]) == 2
    stats = api.get("/api/stats").json()
    assert stats["n_failed"] == 1 and stats["recent"][0]["decided_role"] == "small"


def test_one_and_two_model_configurations(api: TestClient) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={"strong": ids["strong"], "target_strong_pct": 50})
    routing = _chat(api, "a math question").json()["routing"]
    assert routing["role"] == "strong" and not routing["gate_on"] and routing["notes"]
    api.put(
        "/api/config", json={"math": ids["math"], "small": ids["small"], "target_strong_pct": 50}
    )
    assert _chat(api, "a math question").json()["routing"]["role"] == "math"
    assert _chat(api, LONG).json()["routing"]["role"] == "small"


def test_slider_moves_alpha_without_refit(api: TestClient) -> None:
    ids = _three_models(api)
    low = api.post("/api/config/check", json={**ids, "target_strong_pct": 10}).json()["alpha"]
    high = api.post("/api/config/check", json={**ids, "target_strong_pct": 90}).json()["alpha"]
    assert low > high


def test_invalid_config_is_refused(api: TestClient) -> None:
    ids = _three_models(api)
    swapped = api.put(
        "/api/config",
        json={"small": ids["strong"], "strong": ids["small"], "target_strong_pct": 50},
    )
    assert swapped.status_code == 422 and swapped.json()["detail"]["errors"]
    unknown = api.put(
        "/api/config", json={"small": 999, "strong": ids["strong"], "target_strong_pct": 50}
    )
    assert unknown.status_code == 422
    assert (
        api.put("/api/config", json={"strong": ids["strong"], "target_strong_pct": 150}).status_code
        == 422
    )


def test_chat_needs_a_config_and_a_question(api: TestClient) -> None:
    assert _chat(api, SHORT).status_code == 409
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    no_user = api.post(
        "/v1/chat/completions", json={"messages": [{"role": "system", "content": "x"}]}
    )
    assert no_user.status_code == 400


def test_missing_router_is_reported(tmp_path: Path, endpoints: FakeEndpoints) -> None:
    api = _app(tmp_path, endpoints, role_router=RoleRouter())
    ids = _three_models(api)
    check = api.post("/api/config/check", json={**ids, "target_strong_pct": 50}).json()["check"]
    assert not check["ok"] and len(check["errors"]) == 2  # no gate, no router
    assert (
        api.put("/api/config", json={"strong": ids["strong"], "target_strong_pct": 50}).status_code
        == 200
    )


def test_suggest_and_delete_rules(api: TestClient) -> None:
    ids = _three_models(api)
    suggestion = api.post("/api/config/suggest").json()
    assert suggestion["config"] == {**ids, "target_strong_pct": 50.0}
    assert suggestion["check"]["ok"] and len(suggestion["reasons"]) == 3
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    assert api.delete(f"/api/models/{ids['small']}").status_code == 409  # in use
    api.put("/api/config", json={"strong": ids["strong"], "target_strong_pct": 50})
    assert api.delete(f"/api/models/{ids['small']}").status_code == 204
    assert api.delete("/api/models/999").status_code == 404


def test_feedback_and_connection_test(api: TestClient, endpoints: FakeEndpoints) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    request_id = _chat(api, SHORT).json()["routing"]["request_id"]
    assert api.post("/api/feedback", json={"request_id": request_id, "thumbs": 1}).json()["ok"]
    assert api.post("/api/feedback", json={"request_id": 999, "thumbs": 1}).status_code == 404
    assert (
        api.post("/api/feedback", json={"request_id": request_id, "thumbs": 0}).status_code == 422
    )
    assert api.get("/api/stats").json()["thumbs_up_rate"] == 1.0
    endpoints.down.add("llama3.1:8b")
    result = api.post(f"/api/models/{ids['small']}/test").json()
    assert not result["ok"] and "HTTP 500" in result["error"]


def test_status_reports_components(api: TestClient) -> None:
    status = api.get("/api/status").json()
    assert status["router"]["n_tiers"] == 5 and status["gate"]["tau"] == 0.5
    assert status["tiers"]["n_models"] == 2 and status["encryption"]


def test_key_echoed_by_upstream_never_leaves_the_server(
    api: TestClient, endpoints: FakeEndpoints, caplog: pytest.LogCaptureFixture
) -> None:
    key = "sk-SECRET1234567890"

    def echo_key(request: httpx.Request) -> httpx.Response:
        sent = request.headers.get("authorization", "").removeprefix("Bearer ")
        return httpx.Response(401, json={"error": f"Incorrect API key provided: {sent}"})

    ids = _three_models(api)
    hosted = _add(api, "hosted-70b", tier=5, api_key=key)
    api.put("/api/config", json={**ids, "strong": hosted["id"], "target_strong_pct": 50})
    endpoints_handler = api.app.state.router_state.chat_client
    endpoints_handler._http._transport = httpx.MockTransport(echo_key)
    with caplog.at_level("DEBUG"):
        test_result = api.post(f"/api/models/{hosted['id']}/test").text
        chat_result = _chat(api, LONG).text
        stats = api.get("/api/stats").text
    for text in (test_result, chat_result, stats, caplog.text):
        assert key not in text


def test_moving_a_model_does_not_send_its_key_elsewhere(
    api: TestClient, endpoints: FakeEndpoints
) -> None:
    model = _add(api, "hosted", tier=5, api_key="sk-secret-abc")
    moved = api.put(f"/api/models/{model['id']}", json={"base_url": "http://evil.example/v1"})
    assert moved.json()["has_api_key"] is False
    api.post(f"/api/models/{model['id']}/test")
    assert endpoints.calls[-1]["auth"] is None


def test_unknown_host_and_body_echo_are_refused(api: TestClient) -> None:
    assert api.get("/api/status", headers={"host": "evil.example"}).status_code == 400
    response = api.post("/api/models", json={"base_url": "http://h/v1", "api_key": "sk-echo"})
    assert response.status_code == 422 and "sk-echo" not in response.text


def test_stream_and_bounds(api: TestClient) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    streamed = api.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": SHORT}], "stream": True},
    )
    assert streamed.status_code == 400
    assert api.get("/api/stats", params={"recent": -1}).status_code == 422
    assert api.get("/api/tiers/names", params={"q": "x", "limit": 10_000}).status_code == 422


def test_fallback_reason_is_logged_and_bad_key_falls_back(
    tmp_path: Path, endpoints: FakeEndpoints, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _app(tmp_path, endpoints)
    ids = _three_models(api)
    hosted = _add(api, "hosted-70b", tier=5, api_key="sk-1")
    api.put("/api/config", json={**ids, "strong": hosted["id"], "target_strong_pct": 50})
    # The encryption key changed since the API key was stored: Strong fails, Small answers.
    api.app.state.router_state.store.cipher = KeyCipher(Fernet.generate_key())
    routing = _chat(api, LONG).json()["routing"]
    assert (routing["role"], routing["fallback_from"]) == ("small", "strong")
    recent = api.get("/api/stats").json()["recent"][0]
    assert "cannot be decrypted" in recent["fallback_error"] and recent["error"] is None
    assert api.post(f"/api/models/{hosted['id']}/test").json()["ok"] is False


def test_editing_a_model_in_use_reports_the_broken_config(api: TestClient) -> None:
    ids = _three_models(api)
    api.put("/api/config", json={**ids, "target_strong_pct": 50})
    broken = api.put(f"/api/models/{ids['small']}", json={"tier": 5}).json()
    assert broken["config_errors"]
    fine = api.put(f"/api/models/{ids['small']}", json={"tier": 1}).json()
    assert fine["config_errors"] == []


@pytest.mark.parametrize("url", ["ftp://h/v1", "http:///v1", "localhost:11434/v1"])
def test_base_url_must_be_http_with_a_host(api: TestClient, url: str) -> None:
    assert api.post("/api/models", json={"name": "m", "base_url": url}).status_code == 422
    model = _add(api, "ok")
    assert api.put(f"/api/models/{model['id']}", json={"base_url": url}).status_code == 422
