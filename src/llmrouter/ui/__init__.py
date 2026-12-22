"""Streamlit user interface (phase 3, minimal version).

Four screens, all talking to the Router API only (``client.ApiClient``): Model library (tier
from the training data or by hand, connection test), Role configuration (Math / Small / Strong +
"Saving <-> Quality" slider, suggestion, errors and warnings), Chat (role label, model, P,
p_math, tokens, cost, latency, fallback, thumbs up/down) and Statistics (actual cost vs
all-Strong estimate, role shares, latency, thumbs-up rate, fallbacks).

Run: ``streamlit run src/llmrouter/ui/app.py`` with the API started first.
Not implemented yet: Quick measure, the "Compare with Strong" switch, per-hour prices.

Design: ``docs/thiet-ke-3-vai-tro.md``, section "Giao diện người dùng"; ADR 0008.
"""
