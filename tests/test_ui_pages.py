"""Tests for ui/pages.py: each screen renders and acts through a fake API client (AppTest)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from llmrouter.ui.client import ApiError  # noqa: E402

MODELS = [
    {
        "id": 1, "name": "qwen2-math:7b", "base_url": "http://h/v1", "quantization": "",
        "has_api_key": False, "input_usd_per_mtok": None, "output_usd_per_mtok": None,
        "tier": None, "tier_source": None, "matched_name": None, "likely_role": "math",
    },
    {
        "id": 2, "name": "llama3.1:8b", "base_url": "http://h/v1", "quantization": "Q4_K_M",
        "has_api_key": False, "input_usd_per_mtok": 0.1, "output_usd_per_mtok": 0.2,
        "tier": 2, "tier_source": "manual", "matched_name": None, "likely_role": "small",
    },
    {
        "id": 3, "name": "llama3.3:70b", "base_url": "https://api.example.com/v1",
        "quantization": "", "has_api_key": True, "input_usd_per_mtok": 1.0,
        "output_usd_per_mtok": 2.0, "tier": 5, "tier_source": "train_data",
        "matched_name": "meta-llama/Meta-Llama-3-70B-Instruct", "likely_role": "strong",
    },
]  # fmt: skip
CONFIG = {"math": 1, "small": 2, "strong": 3, "target_strong_pct": 25.0}
CHECK = {"errors": [], "warnings": ["Strong chỉ cao hơn Small 1 tier"], "notes": [],
         "gate_on": True, "router_on": True, "ok": True}  # fmt: skip
ROUTING = {
    "request_id": 11, "role": "strong", "label": "Khó", "decided_role": "strong",
    "model": "llama3.3:70b", "p_math": 0.1, "p_strong": 0.71, "alpha": 0.6, "tau": 0.72,
    "tokens_in": 30, "tokens_out": 40, "usage_estimated": False, "cost_usd": 0.0001,
    "latency_ms": 820.0, "fallback_from": None, "errors": [], "gate_on": True,
    "router_on": True, "notes": [],
}  # fmt: skip


class FakeClient:
    """Records calls; answers like the real API."""

    def __init__(self, fail_chat: bool = False, fail_feedback: bool = False) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.fail_chat = fail_chat
        self.fail_feedback = fail_feedback

    def status(self) -> dict[str, Any]:
        return {
            "tiers": {"source": "experiments/x/tiers.json", "n_models": 102, "n_tiers": 5},
            "encryption": False, "secret_env_var": "LLMROUTER_SECRET_KEY",
            "default_base_url": "http://localhost:11434/v1", "load_errors": [],
        }  # fmt: skip

    def tier_lookup(self, name: str) -> dict[str, Any]:
        self.calls.append(("tier_lookup", name))
        match = {
            "name": "meta-llama/Meta-Llama-3-8B-Instruct",
            "tier": 4,
            "exact": False,
            "score": 0.76,
        }
        return {"matches": [match], "n_tiers": 5}

    def tier_names(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        return []

    def list_models(self) -> list[dict[str, Any]]:
        return MODELS

    def add_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("add_model", payload))
        return {**MODELS[1], **payload, "id": 9}

    def test_model(self, model_id: int) -> dict[str, Any]:
        self.calls.append(("test_model", model_id))
        return {"ok": True, "latency_ms": 42.0, "reply": "OK"}

    def get_config(self) -> dict[str, Any]:
        return {"config": CONFIG, "check": CHECK, "alpha": 0.6, "roles": {}}

    def check_config(self, config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("check_config", config))
        return {"config": config, "check": CHECK, "alpha": 0.6, "roles": {}}

    def put_config(self, config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("put_config", config))
        return self.check_config(config)

    def suggest_config(self) -> dict[str, Any]:
        return {**self.get_config(), "reasons": ["Strong = 'llama3.3:70b': tier cao nhất (5)"]}

    def chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.calls.append(("chat", messages))
        if self.fail_chat:
            raise ApiError(409, "chưa cấu hình vai trò")
        return {"choices": [{"message": {"content": "Câu trả lời"}}], "routing": ROUTING}

    def feedback(self, request_id: int, thumbs: int) -> dict[str, Any]:
        self.calls.append(("feedback", (request_id, thumbs)))
        if self.fail_feedback:
            raise ApiError(0, "không kết nối được Router API (ConnectError)")
        return {"ok": True}

    def stats(self, recent: int = 20) -> dict[str, Any]:
        return {
            "n_requests": 3, "n_ok": 3, "n_failed": 0, "n_fallback": 1, "mean_latency_ms": 500.0,
            "cost_usd": 0.001, "all_strong_cost_usd": 0.003, "saving_usd": 0.002,
            "tokens_in": 90, "tokens_out": 120, "role_counts": {"math": 1, "small": 1, "strong": 1},
            "role_shares": {}, "n_feedback": 1, "thumbs_up_rate": 1.0,
            "recent": [{"created_at": "2026-12-13T10:00:00+00:00", "prompt": "q", "role": "strong",
                        "model": "m", "p_strong": 0.7, "alpha": 0.6, "p_math": 0.1,
                        "cost_usd": 0.001, "latency_ms": 500.0, "fallback_from": None,
                        "thumbs": 1, "error": None}],
        }  # fmt: skip


def _page(name: str) -> None:
    from llmrouter.ui import pages

    getattr(pages, name)()


def _run(name: str, client: FakeClient) -> AppTest:
    app = AppTest.from_function(_page, args=(name,), default_timeout=20)
    app.session_state["api_client"] = client
    return app.run()


def test_library_page_cards_and_connection_test() -> None:
    client = FakeClient()
    app = _run("library_page", client)
    assert not app.exception
    captions = " ".join(c.value for c in app.caption)
    assert "API key ••••" in captions and "Thường hợp vai **Strong**" in captions
    assert any("LLMROUTER_SECRET_KEY" in info.value for info in app.info)
    next(b for b in app.button if b.key == "test_2").click().run()
    assert ("test_model", 2) in client.calls
    assert any("Kết nối được" in s.value for s in app.success)


def test_library_page_adds_model_with_confirmed_match() -> None:
    client = FakeClient()
    app = _run("library_page", client)
    app.text_input(key="lib_name").input("llama3.1:8b").run()
    match = app.selectbox(key="lib_match")
    assert "gần đúng 0.76" in match.options[1]
    match.select(match.options[1]).run()
    app.button(key="lib_save").click().run()
    added = next(payload for call, payload in client.calls if call == "add_model")
    assert added["tier"] == 4 and added["matched_name"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert added["base_url"] == "http://localhost:11434/v1" and added["api_key"] is None


def test_config_page_check_and_save() -> None:
    client = FakeClient()
    app = _run("config_page", client)
    assert not app.exception
    assert any("Strong chỉ cao hơn" in w.value for w in app.warning)
    assert any("Router dễ/khó:** bật" in m.value for m in app.markdown)
    save = next(b for b in app.button if b.label == "Lưu cấu hình")
    assert save.disabled  # unchanged
    app.slider(key="cfg_pct").set_value(40).run()
    next(b for b in app.button if b.label == "Lưu cấu hình").click().run()
    saved = next(payload for call, payload in client.calls if call == "put_config")
    assert saved == {**CONFIG, "target_strong_pct": 40.0}


def test_chat_page_shows_routing_and_sends_feedback() -> None:
    client = FakeClient()
    app = _run("chat_page", client)
    app.chat_input[0].set_value("Giải thích chu trình Krebs").run()
    assert not app.exception
    sent = next(payload for call, payload in client.calls if call == "chat")
    assert sent == [{"role": "user", "content": "Giải thích chu trình Krebs"}]
    caption = " ".join(c.value for c in app.caption)
    assert "Khó" in caption and "P = 0.710" in caption and "820 ms" in caption
    app.button(key="up_1").click().run()
    assert ("feedback", (11, 1)) in client.calls


def test_chat_page_shows_api_errors() -> None:
    app = _run("chat_page", FakeClient(fail_chat=True))
    app.chat_input[0].set_value("hello").run()
    assert any("chưa cấu hình" in e.value for e in app.error)


def test_stats_page() -> None:
    app = _run("stats_page", FakeClient())
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["Số câu đã trả lời"] == "3" and labels["Số lần dự phòng"] == "1"
    assert labels["Tiết kiệm"] == "$0.002000"


def test_chat_page_feedback_failure_is_not_recorded() -> None:
    app = _run("chat_page", FakeClient(fail_feedback=True))
    app.chat_input[0].set_value("hello").run()
    app.button(key="up_1").click().run()
    assert not app.button(key="up_1").disabled  # not marked as sent
    assert any("Chưa ghi được đánh giá" in c.value for c in app.caption)
