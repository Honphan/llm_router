"""FastAPI Router API: OpenAI-compatible chat plus the endpoints of the Streamlit UI.

The routing core is untouched: a question goes through ``routing.roles.RoleRouter.decide`` with
the role configuration read from SQLite at each request, so changing a model or the slider
takes effect at once (alpha is recomputed from the stored reference scores, no refit).
Exactly one model is called per question; on failure Math / Strong fall back to Small and
Small to Strong, and the fallback is logged.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from llmrouter import config as cfg
from llmrouter.library.profiles import TierTable
from llmrouter.library.suggest import (
    ConfigCheck,
    LibraryModel,
    check_config,
    likely_role,
    role_config,
    suggest_roles,
)
from llmrouter.llm.client import ChatClient, ModelCallError
from llmrouter.llm.cost import ModelPrice, cost_usd
from llmrouter.routing.roles import ROLES, RoleRouter
from llmrouter.store.crypto import KeyCipher
from llmrouter.store.db import ModelRecord, Store, StoreError

log = logging.getLogger(__name__)

Config = dict[str, Any]

#: Labels shown with each answer (design: "Toán / Dễ / Khó").
ROLE_LABELS = {"math": "Toán", "small": "Dễ", "strong": "Khó"}
#: Where a failed call goes next.
FALLBACK = {"math": ("small", "strong"), "strong": ("small",), "small": ("strong",)}


# ---------------------------------------------------------------------- request bodies
def _check_base_url(value: str | None) -> str | None:
    """Only ``http(s)://host[...]``: the server sends API keys to this URL."""
    if value is None:
        return value
    parsed = urlsplit(value.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base URL phải có dạng http(s)://host[:port]/đường-dẫn")
    return value.strip()


class ModelIn(BaseModel):
    name: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    quantization: str = ""
    api_key: str | None = None
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)
    tier: int | None = Field(default=None, ge=1)
    matched_name: str | None = None

    _base_url = field_validator("base_url")(_check_base_url)


class ModelUpdate(BaseModel):
    name: str | None = None
    base_url: str | None = None
    quantization: str | None = None
    #: ``None`` keeps the stored key, ``""`` removes it.
    api_key: str | None = None
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)
    tier: int | None = Field(default=None, ge=1)
    matched_name: str | None = None

    _base_url = field_validator("base_url")(_check_base_url)


class ConfigIn(BaseModel):
    math: int | None = None
    small: int | None = None
    strong: int | None = None
    target_strong_pct: float = Field(default=50.0, ge=0, le=100)


class FeedbackIn(BaseModel):
    request_id: int
    thumbs: Literal[1, -1]


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    model: str = "router"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


# ---------------------------------------------------------------------- state
@dataclass
class AppState:
    config: Config
    store: Store
    role_router: RoleRouter
    tiers: TierTable
    chat_client: ChatClient
    load_errors: list[str] = field(default_factory=list)

    @property
    def n_tiers(self) -> int | None:
        router = self.role_router.router
        if router is not None and router.n_tiers:
            return int(router.n_tiers)
        return self.tiers.n_tiers or None

    @property
    def math_patterns(self) -> list[str]:
        return list(cfg.get(self.config, "library.math_name_patterns", []))

    @property
    def min_tier_gap(self) -> int:
        return int(cfg.get(self.config, "library.min_tier_gap", 2))


def load_role_router(config: Config) -> tuple[RoleRouter, list[str]]:
    """Router + gate of the configured experiments; whatever is missing is reported, not fatal."""
    from llmrouter import pipeline  # heavy imports (pandas, embedders) only when serving

    errors: list[str] = []
    loader_config = copy.deepcopy(config)
    loader_config.setdefault("serving", {})["roles"] = {}
    for key in ("router_experiment", "gate_experiment"):
        directory = cfg.get(config, f"serving.{key}", None)
        if directory and not Path(directory).exists():
            errors.append(f"serving.{key}: {directory} không tồn tại")
            loader_config["serving"][key] = None
    try:
        role_router, _ = pipeline.build_role_router(loader_config)
    except Exception as error:  # noqa: BLE001 - the API still serves 1-model configurations
        log.exception("loading the router / math gate failed")
        errors.append(f"không nạp được router/cổng toán: {type(error).__name__}: {error}")
        role_router = RoleRouter()
    return role_router, errors


def build_state(config: Config) -> AppState:
    cipher = KeyCipher.from_env(str(cfg.get(config, "secrets.env_var", "LLMROUTER_SECRET_KEY")))
    store = Store(cfg.get(config, "store.path"), cipher)
    role_router, errors = load_role_router(config)
    router_dir = cfg.get(config, "serving.router_experiment", None)
    tiers = TierTable.from_experiment(router_dir) if router_dir else TierTable({}, 0)
    client = ChatClient(
        timeout_s=float(cfg.get(config, "models.request_timeout_s", 120)),
        max_tokens=int(cfg.get(config, "models.max_tokens", 1024)),
        max_retries=int(cfg.get(config, "models.max_retries", 2)),
        backoff_s=float(cfg.get(config, "models.backoff_s", 1.0)),
    )
    for error in errors:
        log.warning(error)
    return AppState(config, store, role_router, tiers, client, errors)


# ---------------------------------------------------------------------- helpers
def _library_model(record: ModelRecord) -> LibraryModel:
    return LibraryModel(
        record.id,
        record.name,
        record.tier,
        record.input_usd_per_mtok,
        record.output_usd_per_mtok,
    )


def _price(record: ModelRecord) -> ModelPrice | None:
    if record.input_usd_per_mtok is None or record.output_usd_per_mtok is None:
        return None
    return ModelPrice(record.input_usd_per_mtok, record.output_usd_per_mtok)


def _model_view(state: AppState, record: ModelRecord) -> dict[str, Any]:
    return {
        **record.to_dict(),
        "likely_role": likely_role(_library_model(record), state.n_tiers, state.math_patterns),
    }


def _get_model(state: AppState, model_id: int) -> ModelRecord:
    try:
        return state.store.get_model(model_id)
    except StoreError as error:
        raise HTTPException(404, str(error)) from error


def _default_config(state: AppState) -> dict[str, Any]:
    pct = float(cfg.get(state.config, "serving.default_target_strong_pct", 50.0))
    return {"math": None, "small": None, "strong": None, "target_strong_pct": pct}


def _resolve(
    state: AppState, data: Mapping[str, Any]
) -> tuple[dict[str, ModelRecord | None], ConfigCheck]:
    """Records of the configured models and the full check (library rules + what is loaded)."""
    records: dict[str, ModelRecord | None] = {}
    missing = []
    for role in ROLES:
        model_id = data.get(role)
        if model_id is None:
            records[role] = None
            continue
        try:
            records[role] = state.store.get_model(int(model_id))
        except StoreError:
            records[role] = None
            missing.append(f"{role}: không có model id {model_id} trong thư viện")
    models = {role: None if r is None else _library_model(r) for role, r in records.items()}
    check = check_config(
        models,
        float(data.get("target_strong_pct", 50.0)),
        n_tiers=state.n_tiers,
        min_tier_gap=state.min_tier_gap,
    )
    check.errors[:0] = missing
    if check.ok:
        rr = state.role_router
        if check.gate_on and (rr.gate is None or rr.tau is None):
            check.errors.append(
                "Math có model nhưng chưa nạp cổng toán: chạy gate-fit và đặt "
                "serving.gate_experiment"
            )
        if check.router_on and (rr.router is None or rr.reference_scores is None):
            check.errors.append(
                "Small và Strong có model nhưng chưa nạp router: chạy fit + calibrate và đặt "
                "serving.router_experiment"
            )
    return records, check


def _alpha(state: AppState, data: Mapping[str, Any], check: ConfigCheck) -> float | None:
    if not (check.ok and check.router_on):
        return None
    records, _ = _resolve(state, data)
    models = {role: None if r is None else _library_model(r) for role, r in records.items()}
    try:
        return state.role_router.alpha(role_config(models, float(data["target_strong_pct"])))
    except ValueError as error:
        check.errors.append(str(error))
        return None


def _config_view(state: AppState, data: Mapping[str, Any]) -> dict[str, Any]:
    records, check = _resolve(state, data)
    alpha = _alpha(state, data, check)
    return {
        "config": dict(data),
        "roles": {
            role: None if r is None else _model_view(state, r) for role, r in records.items()
        },
        "check": check.to_dict(),
        "alpha": alpha,
    }


def _message_text(message: ChatMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    if not message.content:
        return ""
    return "\n".join(str(part.get("text", "")) for part in message.content if "text" in part)


def _fallback_chain(role: str, records: Mapping[str, ModelRecord | None]) -> list[str]:
    """The decided role, then its fallbacks that have a different model."""
    first = records[role]
    assert first is not None
    chain, seen = [role], {first.id}
    for candidate in FALLBACK[role]:
        record = records.get(candidate)
        if record is not None and record.id not in seen:
            chain.append(candidate)
            seen.add(record.id)
            break
    return chain


# ---------------------------------------------------------------------- app
def create_app(
    config: Config,
    *,
    store: Store | None = None,
    role_router: RoleRouter | None = None,
    tiers: TierTable | None = None,
    chat_client: ChatClient | None = None,
) -> FastAPI:
    """The API; pass ``store``, ``role_router``, ``tiers``, ``chat_client`` to skip loading them."""
    if store is None or role_router is None or tiers is None or chat_client is None:
        loaded = build_state(config)
        state = AppState(
            config,
            store or loaded.store,
            role_router or loaded.role_router,
            tiers or loaded.tiers,
            chat_client or loaded.chat_client,
            loaded.load_errors,
        )
    else:
        state = AppState(config, store, role_router, tiers, chat_client)

    app = FastAPI(title="llm-router", version="0.1.0")
    app.state.router_state = state
    # No authentication yet (ADR 0008): only local hosts, which also blocks DNS rebinding.
    allowed_hosts = list(cfg.get(config, "api.allowed_hosts", ["127.0.0.1", "localhost"]))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    @app.exception_handler(RequestValidationError)
    def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        # FastAPI echoes the request body in ``input``; it may hold an API key.
        detail = [
            {key: value for key, value in item.items() if key not in ("input", "ctx")}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    # -------------------------------------------------------------- OpenAI-compatible
    @app.get("/v1/models")
    def list_router_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "router", "object": "model", "owned_by": "llmrouter"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatRequest) -> dict[str, Any]:
        if body.stream:
            raise HTTPException(400, "streaming chưa được hỗ trợ: gửi stream=false")
        user_messages = [m for m in body.messages if m.role == "user"]
        prompt = _message_text(user_messages[-1]).strip() if user_messages else ""
        if not prompt:
            raise HTTPException(400, "không có câu hỏi của người dùng")
        data = state.store.current_config()
        if data is None:
            raise HTTPException(409, "chưa cấu hình vai trò: mở màn hình Cấu hình vai trò")
        records, check = _resolve(state, data)
        if not check.ok:
            raise HTTPException(409, {"errors": check.errors, "warnings": check.warnings})
        models = {role: None if r is None else _library_model(r) for role, r in records.items()}
        roles = role_config(models, float(data["target_strong_pct"]))
        try:
            decision = state.role_router.decide([prompt], roles)[0]
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

        messages = [
            {"role": m.role, "content": _message_text(m)}
            for m in body.messages
            if m.content is not None
        ]
        errors: list[str] = []
        served: str | None = None
        result = None
        for role in _fallback_chain(decision.role, records):
            record = records[role]
            assert record is not None
            try:
                api_key = state.store.api_key(record.id)
                result = state.chat_client.chat(
                    record.base_url, record.name, messages, api_key, body.max_tokens
                )
            except (ModelCallError, StoreError) as error:
                log.warning("call to %s (%s) failed: %s", record.name, role, error)
                errors.append(f"{role}: {error}")
                continue
            served = role
            break

        logged: dict[str, Any] = {
            "prompt": prompt,
            "decided_role": decision.role,
            "p_math": decision.p_math,
            "p_strong": decision.p_strong,
            "alpha": decision.alpha,
            "tau": decision.tau,
        }
        if served is None or result is None:
            request_id = state.store.log_request(**logged, error="; ".join(errors))
            raise HTTPException(
                502, {"errors": errors, "request_id": request_id, "decided_role": decision.role}
            )

        record = records[served]
        assert record is not None
        price = _price(record)
        cost = None if price is None else cost_usd(price, result.tokens_in, result.tokens_out)
        baseline = records.get("strong") or records.get("small")
        baseline_price = None if baseline is None else _price(baseline)
        baseline_cost = (
            None
            if baseline_price is None
            else cost_usd(baseline_price, result.tokens_in, result.tokens_out)
        )
        fallback_from = decision.role if served != decision.role else None
        request_id = state.store.log_request(
            **logged,
            role=served,
            model=record.name,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            cost_usd=cost,
            strong_cost_usd=baseline_cost,
            latency_ms=result.latency_ms,
            fallback_from=fallback_from,
            fallback_error="; ".join(errors) if errors else None,
        )
        return {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "router",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": result.tokens_in,
                "completion_tokens": result.tokens_out,
                "total_tokens": result.tokens_in + result.tokens_out,
            },
            "routing": {
                "request_id": request_id,
                "role": served,
                "label": ROLE_LABELS[served],
                "decided_role": decision.role,
                "model": record.name,
                "p_math": decision.p_math,
                "p_strong": decision.p_strong,
                "alpha": decision.alpha,
                "tau": decision.tau,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "usage_estimated": result.usage_estimated,
                "cost_usd": cost,
                "latency_ms": result.latency_ms,
                "fallback_from": fallback_from,
                "errors": errors,
                "gate_on": check.gate_on,
                "router_on": check.router_on,
                "notes": check.notes,
            },
        }

    # -------------------------------------------------------------- status and tiers
    @app.get("/api/status")
    def status() -> dict[str, Any]:
        rr = state.role_router
        router = rr.router
        gate = rr.gate
        return {
            "router": None
            if router is None
            else {
                "name": router.registry_name,
                "n_tiers": router.n_tiers,
                "embedder": getattr(router, "_embedder_name", None),
                "experiment": cfg.get(state.config, "serving.router_experiment", None),
            },
            "gate": None
            if gate is None
            else {
                "name": gate.registry_name,
                "tau": rr.tau,
                "embedder": getattr(gate, "_embedder_name", None),
                "experiment": cfg.get(state.config, "serving.gate_experiment", None),
            },
            "tiers": {
                "source": state.tiers.source,
                "n_models": len(state.tiers),
                "n_tiers": state.n_tiers,
            },
            "encryption": state.store.cipher is not None,
            "secret_env_var": cfg.get(state.config, "secrets.env_var", "LLMROUTER_SECRET_KEY"),
            "default_base_url": cfg.get(state.config, "models.default_base_url", ""),
            "load_errors": state.load_errors,
        }

    @app.get("/api/tiers/lookup")
    def tier_lookup(name: str) -> dict[str, Any]:
        return {
            "matches": [match.to_dict() for match in state.tiers.lookup(name)],
            "n_tiers": state.n_tiers,
        }

    @app.get("/api/tiers/names")
    def tier_names(q: str, limit: int = Query(10, ge=1, le=100)) -> dict[str, Any]:
        names = state.tiers.suggest_names(q, limit)
        return {"names": [{"name": name, "tier": state.tiers.tiers[name]} for name in names]}

    # -------------------------------------------------------------- model library
    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [_model_view(state, record) for record in state.store.list_models()]

    def _tier_fields(name: str, tier: int | None, matched: str | None) -> dict[str, Any]:
        """Tier, its source and the matched training-data name, plus candidates to confirm."""
        if tier is not None:
            from_data = matched is not None and state.tiers.tiers.get(matched) == tier
            return {
                "tier": tier,
                "tier_source": "train_data" if from_data else "manual",
                "matched_name": matched if from_data else None,
                "candidates": [],
            }
        matches = state.tiers.lookup(name)
        if matches and matches[0].exact:
            best = matches[0]
            return {
                "tier": best.tier,
                "tier_source": "train_data",
                "matched_name": best.name,
                "candidates": [],
            }
        return {"tier": None, "tier_source": None, "matched_name": None, "candidates": matches}

    @app.post("/api/models", status_code=201)
    def add_model(body: ModelIn) -> dict[str, Any]:
        tier = _tier_fields(body.name, body.tier, body.matched_name)
        try:
            record = state.store.add_model(
                body.name,
                body.base_url,
                quantization=body.quantization,
                api_key=body.api_key,
                input_usd_per_mtok=body.input_usd_per_mtok,
                output_usd_per_mtok=body.output_usd_per_mtok,
                tier=tier["tier"],
                tier_source=tier["tier_source"],
                matched_name=tier["matched_name"],
            )
        except StoreError as error:
            raise HTTPException(400, str(error)) from error
        return {
            **_model_view(state, record),
            "tier_candidates": [match.to_dict() for match in tier["candidates"]],
        }

    @app.put("/api/models/{model_id}")
    def update_model(model_id: int, body: ModelUpdate) -> dict[str, Any]:
        record = _get_model(state, model_id)
        changes = body.model_dump(exclude_unset=True)
        if "tier" in changes:
            tier = changes["tier"]
            if tier is None:
                changes.update(tier_source=None, matched_name=None)
            else:
                fields = _tier_fields(record.name, tier, changes.get("matched_name"))
                changes.update(
                    tier_source=fields["tier_source"], matched_name=fields["matched_name"]
                )
        try:
            updated = state.store.update_model(model_id, changes)
        except StoreError as error:
            raise HTTPException(400, str(error)) from error
        view = _model_view(state, updated)
        current = state.store.current_config()
        if current is not None and model_id in [current.get(role) for role in ROLES]:
            _, config_check = _resolve(state, current)
            view["config_errors"] = config_check.errors  # the running configuration broke
        return view

    @app.delete("/api/models/{model_id}", status_code=204)
    def delete_model(model_id: int) -> None:
        _get_model(state, model_id)
        current = state.store.current_config() or {}
        used = [role for role in ROLES if current.get(role) == model_id]
        if used:
            raise HTTPException(
                409, f"model đang được dùng cho vai {', '.join(used)}: đổi cấu hình trước"
            )
        state.store.delete_model(model_id)

    @app.post("/api/models/{model_id}/test")
    def test_model(model_id: int) -> dict[str, Any]:
        record = _get_model(state, model_id)
        try:
            api_key = state.store.api_key(model_id)
            result = state.chat_client.ping(record.base_url, record.name, api_key)
        except (ModelCallError, StoreError) as error:
            return {"ok": False, "error": str(error)}
        return {"ok": True, "latency_ms": result.latency_ms, "reply": result.text[:200]}

    # -------------------------------------------------------------- role configuration
    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return _config_view(state, state.store.current_config() or _default_config(state))

    @app.post("/api/config/check")
    def check(body: ConfigIn) -> dict[str, Any]:
        return _config_view(state, body.model_dump())

    @app.put("/api/config")
    def put_config(body: ConfigIn) -> dict[str, Any]:
        data = body.model_dump()
        view = _config_view(state, data)
        if not view["check"]["ok"]:
            raise HTTPException(422, view["check"])
        state.store.save_config(data)
        return view

    @app.post("/api/config/suggest")
    def suggest() -> dict[str, Any]:
        models = [_library_model(record) for record in state.store.list_models()]
        choice, reasons = suggest_roles(models, state.math_patterns, state.min_tier_gap)
        current = state.store.current_config() or _default_config(state)
        proposal = {**choice, "target_strong_pct": current["target_strong_pct"]}
        return {**_config_view(state, proposal), "reasons": reasons}

    # -------------------------------------------------------------- feedback and statistics
    @app.post("/api/feedback")
    def feedback(body: FeedbackIn) -> dict[str, Any]:
        try:
            state.store.set_feedback(body.request_id, body.thumbs)
        except StoreError as error:
            raise HTTPException(404, str(error)) from error
        return {"ok": True}

    @app.get("/api/stats")
    def stats(recent: int = Query(20, ge=0, le=500)) -> dict[str, Any]:
        return state.store.stats(recent)

    return app
