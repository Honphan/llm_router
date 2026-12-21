"""SQLite store of the router app: model library, role configuration, request log, feedback.

One connection guarded by a lock, so the FastAPI worker threads can share it. API keys are
stored encrypted (``crypto.KeyCipher``) and only :meth:`Store.api_key` returns them in clear,
for the server's own model calls.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmrouter.store.crypto import KeyCipher

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    base_url TEXT NOT NULL,
    quantization TEXT NOT NULL DEFAULT '',
    api_key_enc BLOB,
    input_usd_per_mtok REAL,
    output_usd_per_mtok REAL,
    created_at TEXT NOT NULL,
    UNIQUE (name, base_url, quantization)
);
CREATE TABLE IF NOT EXISTS profiles (
    model_id INTEGER PRIMARY KEY REFERENCES models (id) ON DELETE CASCADE,
    tier INTEGER,
    source TEXT NOT NULL,
    matched_name TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS config (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prompt TEXT NOT NULL,
    decided_role TEXT,
    role TEXT,
    model TEXT,
    p_math REAL,
    p_strong REAL,
    alpha REAL,
    tau REAL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost_usd REAL,
    strong_cost_usd REAL,
    latency_ms REAL,
    fallback_from TEXT,
    fallback_error TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    request_id INTEGER PRIMARY KEY REFERENCES requests (id) ON DELETE CASCADE,
    thumbs INTEGER NOT NULL CHECK (thumbs IN (-1, 1)),
    created_at TEXT NOT NULL
);
"""

#: Columns of ``requests`` that :meth:`Store.log_request` accepts.
REQUEST_FIELDS = (
    "prompt",
    "decided_role",
    "role",
    "model",
    "p_math",
    "p_strong",
    "alpha",
    "tau",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "strong_cost_usd",
    "latency_ms",
    "fallback_from",
    "fallback_error",
    "error",
)

TIER_SOURCES = ("train_data", "manual")


class StoreError(ValueError):
    """A request the store refuses (unknown id, duplicate, missing encryption key)."""


@dataclass(frozen=True)
class ModelRecord:
    """A model of the library with its profile; never carries the API key itself."""

    id: int
    name: str
    base_url: str
    quantization: str
    has_api_key: bool
    input_usd_per_mtok: float | None
    output_usd_per_mtok: float | None
    tier: int | None
    tier_source: str | None
    matched_name: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """All reads and writes of the app database."""

    def __init__(self, path: str | Path, cipher: KeyCipher | None = None) -> None:
        target = str(path)
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        self.cipher = cipher
        with self._tx() as conn:
            conn.executescript(_SCHEMA)
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            elif int(row["value"]) != SCHEMA_VERSION:
                raise StoreError(
                    f"database schema version {row['value']} != {SCHEMA_VERSION}; "
                    "move the old file away"
                )

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._conn:
            yield self._conn

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ models
    def _encrypt(self, api_key: str | None) -> bytes | None:
        if not api_key:
            return None
        if self.cipher is None:
            raise StoreError(
                "cannot store an API key: the encryption key environment variable is not set"
            )
        return self.cipher.encrypt(api_key)

    def add_model(
        self,
        name: str,
        base_url: str,
        *,
        quantization: str = "",
        api_key: str | None = None,
        input_usd_per_mtok: float | None = None,
        output_usd_per_mtok: float | None = None,
        tier: int | None = None,
        tier_source: str | None = None,
        matched_name: str | None = None,
    ) -> ModelRecord:
        name, base_url = name.strip(), base_url.strip().rstrip("/")
        if not name or not base_url:
            raise StoreError("a model needs a name and a base URL")
        encrypted = self._encrypt(api_key)
        try:
            with self._tx() as conn:
                cursor = conn.execute(
                    "INSERT INTO models (name, base_url, quantization, api_key_enc, "
                    "input_usd_per_mtok, output_usd_per_mtok, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        name,
                        base_url,
                        quantization.strip(),
                        encrypted,
                        input_usd_per_mtok,
                        output_usd_per_mtok,
                        _now(),
                    ),
                )
                model_id = int(cursor.lastrowid or 0)
        except sqlite3.IntegrityError as error:
            raise StoreError(
                f"model '{name}' at {base_url} ({quantization or 'no quantization'}) already exists"
            ) from error
        if tier is not None:
            self.set_profile(model_id, tier, tier_source or "manual", matched_name)
        return self.get_model(model_id)

    def update_model(self, model_id: int, changes: Mapping[str, Any]) -> ModelRecord:
        """Change some fields in one transaction.

        ``api_key=None`` keeps the key, ``api_key=''`` removes it. A stored key is also removed
        when the base URL changes without a new key: it never goes to a host it was not entered for.
        """
        current = self.get_model(model_id)
        columns: dict[str, Any] = {}
        for field in ("name", "base_url", "quantization"):
            if changes.get(field) is not None:
                value = str(changes[field]).strip()
                columns[field] = value.rstrip("/") if field == "base_url" else value
        for field in ("input_usd_per_mtok", "output_usd_per_mtok"):
            if field in changes:
                columns[field] = changes[field]
        if changes.get("api_key") is not None:
            columns["api_key_enc"] = self._encrypt(changes["api_key"])
        elif columns.get("base_url", current.base_url) != current.base_url:
            columns["api_key_enc"] = None
        profile: tuple[int, str, str | None] | None = None
        if changes.get("tier") is not None:
            profile = (
                int(changes["tier"]),
                changes.get("tier_source") or "manual",
                changes.get("matched_name"),
            )
            self._check_profile(profile[0], profile[1])
        try:
            with self._tx() as conn:
                if columns:
                    assignments = ", ".join(f"{column} = ?" for column in columns)
                    conn.execute(
                        f"UPDATE models SET {assignments} WHERE id = ?",  # noqa: S608 - fixed names
                        (*columns.values(), model_id),
                    )
                if "tier" in changes and profile is None:
                    conn.execute("DELETE FROM profiles WHERE model_id = ?", (model_id,))
                elif profile is not None:
                    self._write_profile(conn, model_id, *profile)
        except sqlite3.IntegrityError as error:
            raise StoreError("another model already has this name, URL and quantization") from error
        return self.get_model(model_id)

    @staticmethod
    def _check_profile(tier: int, source: str) -> None:
        if source not in TIER_SOURCES:
            raise StoreError(f"tier source must be one of {TIER_SOURCES}, got '{source}'")
        if tier < 1:
            raise StoreError(f"tiers start at 1, got {tier}")

    @staticmethod
    def _write_profile(
        conn: sqlite3.Connection, model_id: int, tier: int, source: str, matched_name: str | None
    ) -> None:
        conn.execute(
            "INSERT INTO profiles (model_id, tier, source, matched_name, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (model_id) DO UPDATE SET tier = excluded.tier, "
            "source = excluded.source, matched_name = excluded.matched_name, "
            "updated_at = excluded.updated_at",
            (model_id, tier, source, matched_name, _now()),
        )

    def set_profile(
        self, model_id: int, tier: int, source: str, matched_name: str | None = None
    ) -> None:
        self._check_profile(tier, source)
        with self._tx() as conn:
            self._write_profile(conn, model_id, tier, source, matched_name)

    def delete_model(self, model_id: int) -> None:
        self.get_model(model_id)
        with self._tx() as conn:
            conn.execute("DELETE FROM models WHERE id = ?", (model_id,))

    _MODEL_QUERY = (
        "SELECT m.id, m.name, m.base_url, m.quantization, m.api_key_enc IS NOT NULL AS has_key, "
        "m.input_usd_per_mtok, m.output_usd_per_mtok, p.tier, p.source, p.matched_name "
        "FROM models m LEFT JOIN profiles p ON p.model_id = m.id"
    )

    @staticmethod
    def _record(row: sqlite3.Row) -> ModelRecord:
        return ModelRecord(
            id=int(row["id"]),
            name=row["name"],
            base_url=row["base_url"],
            quantization=row["quantization"],
            has_api_key=bool(row["has_key"]),
            input_usd_per_mtok=row["input_usd_per_mtok"],
            output_usd_per_mtok=row["output_usd_per_mtok"],
            tier=row["tier"],
            tier_source=row["source"],
            matched_name=row["matched_name"],
        )

    def get_model(self, model_id: int) -> ModelRecord:
        with self._tx() as conn:
            row = conn.execute(f"{self._MODEL_QUERY} WHERE m.id = ?", (model_id,)).fetchone()
        if row is None:
            raise StoreError(f"no model with id {model_id}")
        return self._record(row)

    def list_models(self) -> list[ModelRecord]:
        with self._tx() as conn:
            rows = conn.execute(f"{self._MODEL_QUERY} ORDER BY m.id").fetchall()
        return [self._record(row) for row in rows]

    def api_key(self, model_id: int) -> str | None:
        """The model's API key in clear, for the server's own call; ``None`` when it has none."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT api_key_enc FROM models WHERE id = ?", (model_id,)
            ).fetchone()
        if row is None:
            raise StoreError(f"no model with id {model_id}")
        if row["api_key_enc"] is None:
            return None
        if self.cipher is None:
            raise StoreError("the model has an API key but the encryption key is not set")
        try:
            return self.cipher.decrypt(row["api_key_enc"])
        except ValueError as error:
            raise StoreError(
                "the stored API key cannot be decrypted: the encryption key changed; "
                "enter the API key again"
            ) from error

    # ------------------------------------------------------------------ config
    def save_config(self, data: Mapping[str, Any]) -> None:
        """Append a role configuration; the newest one is current, older ones are history."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO config (data, created_at) VALUES (?, ?)",
                (json.dumps(dict(data), ensure_ascii=False), _now()),
            )

    def current_config(self) -> dict[str, Any] | None:
        with self._tx() as conn:
            row = conn.execute("SELECT data FROM config ORDER BY id DESC LIMIT 1").fetchone()
        return None if row is None else json.loads(row["data"])

    def config_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT data, created_at FROM config ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"created_at": row["created_at"], **json.loads(row["data"])} for row in rows]

    # ------------------------------------------------------------------ requests
    def log_request(self, **fields: Any) -> int:
        unknown = set(fields) - set(REQUEST_FIELDS)
        if unknown:
            raise StoreError(f"unknown request fields: {sorted(unknown)}")
        columns = ["created_at", *fields]
        placeholders = ", ".join("?" for _ in columns)
        with self._tx() as conn:
            cursor = conn.execute(
                f"INSERT INTO requests ({', '.join(columns)}) VALUES ({placeholders})",  # noqa: S608
                (_now(), *fields.values()),
            )
        return int(cursor.lastrowid or 0)

    def set_feedback(self, request_id: int, thumbs: int) -> None:
        if thumbs not in (-1, 1):
            raise StoreError("thumbs must be 1 or -1")
        with self._tx() as conn:
            if (
                conn.execute("SELECT 1 FROM requests WHERE id = ?", (request_id,)).fetchone()
                is None
            ):
                raise StoreError(f"no request with id {request_id}")
            conn.execute(
                "INSERT INTO feedback (request_id, thumbs, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT (request_id) DO UPDATE SET thumbs = excluded.thumbs, "
                "created_at = excluded.created_at",
                (request_id, thumbs, _now()),
            )

    def stats(self, recent: int = 20) -> dict[str, Any]:
        """Aggregates for the Statistics screen; costs only over rows where they are known."""
        with self._tx() as conn:
            totals = conn.execute(
                "SELECT COUNT(*) AS n, "
                "SUM(error IS NULL) AS n_ok, "
                "SUM(error IS NOT NULL) AS n_failed, "
                "SUM(fallback_from IS NOT NULL AND error IS NULL) AS n_fallback, "
                "AVG(CASE WHEN error IS NULL THEN latency_ms END) AS mean_latency_ms, "
                "SUM(cost_usd) AS cost_usd, "
                "SUM(CASE WHEN cost_usd IS NOT NULL AND strong_cost_usd IS NOT NULL "
                "    THEN cost_usd END) AS cost_compared_usd, "
                "SUM(CASE WHEN cost_usd IS NOT NULL THEN strong_cost_usd END) AS strong_cost_usd, "
                "SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out "
                "FROM requests"
            ).fetchone()
            roles = conn.execute(
                "SELECT role, COUNT(*) AS n FROM requests WHERE error IS NULL GROUP BY role"
            ).fetchall()
            feedback = conn.execute(
                "SELECT COUNT(*) AS n, SUM(thumbs = 1) AS up FROM feedback"
            ).fetchone()
            last = conn.execute(
                "SELECT r.id, r.created_at, r.prompt, r.decided_role, r.role, r.model, r.p_math, "
                "r.p_strong, r.alpha, r.tokens_in, r.tokens_out, r.cost_usd, r.latency_ms, "
                "r.fallback_from, r.fallback_error, r.error, f.thumbs FROM requests r "
                "LEFT JOIN feedback f ON f.request_id = r.id ORDER BY r.id DESC LIMIT ?",
                (recent,),
            ).fetchall()
        n_ok = int(totals["n_ok"] or 0)
        role_counts = {row["role"]: int(row["n"]) for row in roles}
        cost_compared = totals["cost_compared_usd"]
        strong_cost = totals["strong_cost_usd"]
        n_feedback = int(feedback["n"] or 0)
        return {
            "n_requests": int(totals["n"] or 0),
            "n_ok": n_ok,
            "n_failed": int(totals["n_failed"] or 0),
            "n_fallback": int(totals["n_fallback"] or 0),
            "mean_latency_ms": totals["mean_latency_ms"],
            "cost_usd": totals["cost_usd"],
            "all_strong_cost_usd": strong_cost,
            "saving_usd": None
            if cost_compared is None or strong_cost is None
            else strong_cost - cost_compared,
            "tokens_in": int(totals["tokens_in"] or 0),
            "tokens_out": int(totals["tokens_out"] or 0),
            "role_counts": role_counts,
            "role_shares": {role: n / n_ok for role, n in role_counts.items()} if n_ok else {},
            "n_feedback": n_feedback,
            "thumbs_up_rate": None if not n_feedback else int(feedback["up"] or 0) / n_feedback,
            "recent": [dict(row) for row in last],
        }
