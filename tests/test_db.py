"""Tests for store/db.py: model library, profiles, config history, request log, statistics."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from cryptography.fernet import Fernet  # noqa: E402

from llmrouter.store.crypto import KeyCipher  # noqa: E402
from llmrouter.store.db import Store, StoreError  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "app" / "db.sqlite", KeyCipher(Fernet.generate_key()))


def test_add_and_list_models_with_profile(store: Store) -> None:
    small = store.add_model("llama3.1:8b", "http://localhost:11434/v1/", tier=2)
    strong = store.add_model(
        "llama3.3:70b",
        "http://localhost:11434/v1",
        tier=5,
        tier_source="train_data",
        matched_name="meta-llama/Meta-Llama-3-70B-Instruct",
        input_usd_per_mtok=0.6,
        output_usd_per_mtok=0.8,
    )
    assert small.base_url == "http://localhost:11434/v1"  # trailing slash removed
    assert (small.tier, small.tier_source, small.matched_name) == (2, "manual", None)
    assert strong.tier_source == "train_data" and strong.input_usd_per_mtok == 0.6
    assert [m.name for m in store.list_models()] == ["llama3.1:8b", "llama3.3:70b"]


def test_duplicate_and_unknown_models_are_refused(store: Store) -> None:
    store.add_model("m", "http://x/v1")
    with pytest.raises(StoreError, match="already exists"):
        store.add_model("m", "http://x/v1")
    store.add_model("m", "http://x/v1", quantization="Q4_K_M")  # other quantisation is fine
    with pytest.raises(StoreError, match="no model"):
        store.get_model(99)
    with pytest.raises(StoreError, match="tier source"):
        store.set_profile(1, 2, "guess")


def test_api_key_is_encrypted_and_never_listed(store: Store, tmp_path: Path) -> None:
    record = store.add_model("gpt", "https://api.example.com/v1", api_key="sk-secret-xyz")
    assert record.has_api_key and "sk-secret" not in repr(record.to_dict())
    raw = sqlite3.connect(tmp_path / "app" / "db.sqlite").execute("SELECT api_key_enc FROM models")
    assert b"sk-secret-xyz" not in raw.fetchone()[0]
    assert store.api_key(record.id) == "sk-secret-xyz"
    store.update_model(record.id, {"api_key": None})  # keep
    assert store.api_key(record.id) == "sk-secret-xyz"
    store.update_model(record.id, {"api_key": ""})  # remove
    assert store.api_key(record.id) is None and not store.get_model(record.id).has_api_key


def test_without_cipher_keys_are_refused_but_keyless_models_work(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite", cipher=None)
    with pytest.raises(StoreError, match="encryption key"):
        store.add_model("gpt", "https://api.example.com/v1", api_key="sk-1")
    assert store.add_model("llama", "http://localhost:11434/v1").has_api_key is False


def test_update_model_tier_and_prices(store: Store) -> None:
    record = store.add_model("m", "http://x/v1", tier=3)
    updated = store.update_model(record.id, {"tier": 4, "input_usd_per_mtok": 1.0})
    assert updated.tier == 4 and updated.input_usd_per_mtok == 1.0
    cleared = store.update_model(record.id, {"tier": None})
    assert cleared.tier is None and cleared.tier_source is None


def test_delete_cascades_profile(store: Store) -> None:
    record = store.add_model("m", "http://x/v1", tier=3)
    store.delete_model(record.id)
    assert store.list_models() == []


def test_config_history(store: Store) -> None:
    assert store.current_config() is None
    store.save_config({"math": None, "small": 1, "strong": 2, "target_strong_pct": 25})
    store.save_config({"math": None, "small": 1, "strong": 2, "target_strong_pct": 40})
    assert store.current_config()["target_strong_pct"] == 40
    history = store.config_history()
    assert [entry["target_strong_pct"] for entry in history] == [40, 25]


def test_reopen_keeps_data(tmp_path: Path) -> None:
    Store(tmp_path / "db.sqlite").add_model("m", "http://x/v1")
    assert [m.name for m in Store(tmp_path / "db.sqlite").list_models()] == ["m"]


def test_stats_hand_computed(store: Store) -> None:
    r1 = store.log_request(
        prompt="a",
        role="small",
        model="s",
        tokens_in=10,
        tokens_out=20,
        cost_usd=0.001,
        strong_cost_usd=0.01,
        latency_ms=100.0,
    )
    store.log_request(
        prompt="b",
        role="strong",
        model="S",
        tokens_in=5,
        tokens_out=5,
        cost_usd=0.004,
        strong_cost_usd=0.004,
        latency_ms=300.0,
        fallback_from="small",
    )
    store.log_request(prompt="c", decided_role="math", error="down")
    store.log_request(
        prompt="d", role="math", model="m", tokens_in=1, tokens_out=1, latency_ms=200.0
    )
    store.set_feedback(r1, 1)
    store.set_feedback(r1, -1)  # changing one's mind replaces the vote
    stats = store.stats()
    assert (stats["n_requests"], stats["n_ok"], stats["n_failed"], stats["n_fallback"]) == (
        4,
        3,
        1,
        1,
    )
    assert stats["mean_latency_ms"] == pytest.approx(200.0)
    assert stats["cost_usd"] == pytest.approx(0.005)
    assert stats["all_strong_cost_usd"] == pytest.approx(0.014)
    assert stats["saving_usd"] == pytest.approx(0.009)
    assert stats["role_counts"] == {"small": 1, "strong": 1, "math": 1}
    assert stats["role_shares"]["small"] == pytest.approx(1 / 3)
    assert stats["n_feedback"] == 1 and stats["thumbs_up_rate"] == 0.0
    assert stats["recent"][0]["prompt"] == "d" and stats["recent"][-1]["thumbs"] == -1


def test_request_log_validation(store: Store) -> None:
    with pytest.raises(StoreError, match="unknown request fields"):
        store.log_request(prompt="a", api_key="x")
    with pytest.raises(StoreError, match="no request"):
        store.set_feedback(42, 1)
    with pytest.raises(StoreError, match="thumbs"):
        store.set_feedback(store.log_request(prompt="a"), 0)


def test_changing_base_url_drops_the_key_unless_a_new_one_is_given(store: Store) -> None:
    record = store.add_model("gpt", "https://api.example.com/v1", api_key="sk-1")
    moved = store.update_model(record.id, {"base_url": "http://evil.example/v1"})
    assert not moved.has_api_key and store.api_key(record.id) is None
    store.update_model(record.id, {"base_url": "https://api.example.com/v1", "api_key": "sk-2"})
    assert store.api_key(record.id) == "sk-2"
    same = store.update_model(record.id, {"base_url": "https://api.example.com/v1/"})
    assert same.has_api_key  # unchanged URL (after normalisation) keeps the key


def test_key_from_another_cipher_is_a_store_error(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    Store(path, KeyCipher(Fernet.generate_key())).add_model("gpt", "https://a/v1", api_key="sk-1")
    with pytest.raises(StoreError, match="cannot be decrypted"):
        Store(path, KeyCipher(Fernet.generate_key())).api_key(1)


def test_update_is_atomic(store: Store) -> None:
    store.add_model("a", "http://x/v1")
    b = store.add_model("b", "http://x/v1", tier=2)
    with pytest.raises(StoreError, match="already has"):
        store.update_model(b.id, {"name": "a", "tier": 4})
    unchanged = store.get_model(b.id)
    assert (unchanged.name, unchanged.tier) == ("b", 2)


def test_concurrent_request_logging(store: Store) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda i: store.log_request(prompt=f"q{i}", role="small"), range(50)))
    assert sorted(ids) == list(range(1, 51))
    assert store.stats()["n_ok"] == 50
