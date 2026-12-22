"""Encryption of the model API keys stored in SQLite.

The Fernet key comes from an environment variable whose *name* is in the serving config
(``secrets.env_var``); its value never reaches a file written by the app, a log or a response.
"""

from __future__ import annotations

import os

from cryptography.fernet import Fernet, InvalidToken


class KeyCipher:
    """Encrypt / decrypt API keys with one Fernet key."""

    def __init__(self, key: str | bytes) -> None:
        self._fernet = Fernet(key.encode() if isinstance(key, str) else key)

    @classmethod
    def from_env(cls, env_var: str) -> KeyCipher | None:
        """The cipher for ``$env_var``, or ``None`` when the variable is unset or empty."""
        value = os.environ.get(env_var, "").strip()
        if not value:
            return None
        try:
            return cls(value)
        except ValueError as error:
            raise ValueError(
                f"environment variable '{env_var}' is not a valid Fernet key"
            ) from error

    def encrypt(self, plain: str) -> bytes:
        return self._fernet.encrypt(plain.encode("utf-8"))

    def decrypt(self, token: bytes) -> str:
        try:
            return self._fernet.decrypt(token).decode("utf-8")
        except InvalidToken as error:
            raise ValueError("stored API key cannot be decrypted with the current key") from error
