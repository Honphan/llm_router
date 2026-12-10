"""Router API (phase 2, not implemented yet).

FastAPI server compatible with OpenAI's chat API, so any OpenAI client (Open WebUI included)
can use the router as one model:

* ``POST /v1/chat/completions`` — route the last user message with
  ``routing.roles.RoleRouter``, call exactly one model with the whole conversation, return its
  answer plus a ``routing`` field (role, model, P, p_math, alpha, tokens, cost, latency).
* ``GET /v1/models`` — the single model ``router``.
* ``/api/models``, ``/api/models/{id}/test``, ``/api/models/{id}/measure``, ``/api/jobs/{id}``,
  ``/api/config`` (+ ``/suggest``), ``/api/feedback``, ``/api/stats`` — model library,
  role configuration, feedback and statistics for the UI.
* Fallback when the chosen model fails: Math or Strong -> Small, Small -> Strong; logged.

Design: ``docs/thiet-ke-3-vai-tro.md``, sections "API và lưu trữ" and "Logic định tuyến".
"""
