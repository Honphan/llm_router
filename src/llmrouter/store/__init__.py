"""SQLite storage of the router app (phase 2, minimal version).

Tables: ``models`` (name, base URL, encrypted API key, quantisation, prices), ``profiles``
(tier, source ``train_data`` / ``manual``, matched training-data name; one per model),
``config`` (role configuration; the newest row is current, older rows are history),
``requests`` (one row per routed question: role, model, P, p_math, alpha, tau, tokens, cost,
latency, fallback) and ``feedback``. Quick measure (``jobs``) is not implemented yet.

API keys are encrypted with a Fernet key read from an environment variable, never logged and
never sent back to the browser.

Design: ``docs/thiet-ke-3-vai-tro.md``, section "API và lưu trữ"; ADR 0008.
"""

from llmrouter.store.db import ModelRecord, Store, StoreError

__all__ = ["ModelRecord", "Store", "StoreError"]
