"""Router API (phase 2, minimal version): ``api.app.create_app``.

FastAPI server compatible with OpenAI's chat API, so any OpenAI client (Open WebUI included)
can use the router as one model:

* ``POST /v1/chat/completions`` — route the last user message with
  ``routing.roles.RoleRouter``, call exactly one model with the whole conversation, return its
  answer plus a ``routing`` field (role, model, P, p_math, alpha, tau, tokens, cost, latency).
* ``GET /v1/models`` — the single model ``router``.
* ``/api/status``, ``/api/tiers/{lookup,names}``, ``/api/models`` (+ ``/{id}/test``),
  ``/api/config`` (+ ``/check``, ``/suggest``), ``/api/feedback``, ``/api/stats`` — for the UI.
* Fallback when the chosen model fails: Math or Strong -> Small, Small -> Strong; logged.

Not implemented yet: Quick measure (``/api/models/{id}/measure``, ``/api/jobs/{id}``).
Run: ``python -m llmrouter.api --config configs/serving/app.yaml``.

Design: ``docs/thiet-ke-3-vai-tro.md``, sections "API và lưu trữ" and "Logic định tuyến";
ADR 0008.
"""
