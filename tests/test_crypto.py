"""Tests for store/crypto.py: Fernet key from an environment variable."""

from __future__ import annotations

import pytest

pytest.importorskip("cryptography")

from cryptography.fernet import Fernet  # noqa: E402

from llmrouter.store.crypto import KeyCipher  # noqa: E402


def test_round_trip_and_ciphertext_hides_key() -> None:
    cipher = KeyCipher(Fernet.generate_key())
    token = cipher.encrypt("sk-secret-123")
    assert b"sk-secret-123" not in token
    assert cipher.decrypt(token) == "sk-secret-123"


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_ROUTER_KEY", raising=False)
    assert KeyCipher.from_env("TEST_ROUTER_KEY") is None
    monkeypatch.setenv("TEST_ROUTER_KEY", "   ")
    assert KeyCipher.from_env("TEST_ROUTER_KEY") is None
    monkeypatch.setenv("TEST_ROUTER_KEY", Fernet.generate_key().decode())
    assert KeyCipher.from_env("TEST_ROUTER_KEY") is not None
    monkeypatch.setenv("TEST_ROUTER_KEY", "not-a-fernet-key")
    with pytest.raises(ValueError, match="TEST_ROUTER_KEY"):
        KeyCipher.from_env("TEST_ROUTER_KEY")


def test_wrong_key_cannot_decrypt() -> None:
    token = KeyCipher(Fernet.generate_key()).encrypt("sk-1")
    with pytest.raises(ValueError, match="cannot be decrypted"):
        KeyCipher(Fernet.generate_key()).decrypt(token)
