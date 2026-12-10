"""SQLite storage (phase 2, not implemented yet).

Tables: ``models`` (name, base URL, encrypted API key, quantisation, prices), ``profiles``
(tier, maths score, tokens/s, mean tokens, data source, date; key = name + base URL +
quantisation), ``config`` (current roles and history), ``requests`` (one row per routed
question: role, model, P, p_math, alpha, tokens, cost, latency, fallback), ``feedback`` and
``jobs`` (Quick measure runs).

API keys are encrypted server-side, never logged and never sent back to the browser.

Design: ``docs/thiet-ke-3-vai-tro.md``, section "API và lưu trữ".
"""
