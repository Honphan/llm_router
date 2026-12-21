"""The four Streamlit screens: Model library, Role configuration, Chat, Statistics.

Every page talks to the Router API through ``ApiClient`` only. The client is taken from
``st.session_state["api_client"]`` when present (tests put a fake there), otherwise built from
the serving config (``LLMROUTER_CONFIG``, default ``configs/serving/app.yaml``).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import pandas as pd
import streamlit as st

from llmrouter import config as cfg
from llmrouter.ui.client import ApiClient, ApiError

T = TypeVar("T")

ROLE_NAMES = {"math": "Math", "small": "Small", "strong": "Strong"}
ROLE_LABELS = {"math": "Toán", "small": "Dễ", "strong": "Khó"}
ROLE_COLORS = {"math": "violet", "small": "green", "strong": "orange"}
NO_TIER = "chưa đặt"
MANUAL = "(tự chọn tier)"


# ---------------------------------------------------------------------- helpers
def get_client() -> ApiClient:
    if "api_client" not in st.session_state:
        path = os.environ.get("LLMROUTER_CONFIG", "configs/serving/app.yaml")
        config = cfg.load_config(path)
        st.session_state["api_client"] = ApiClient(
            str(cfg.get(config, "ui.api_url", "http://127.0.0.1:8000")),
            float(cfg.get(config, "ui.request_timeout_s", 180)),
        )
    return st.session_state["api_client"]


def call(action: Callable[[], T]) -> T | None:
    """Run an API call; show its error and return ``None`` on failure."""
    try:
        return action()
    except ApiError as error:
        for line in error.messages():
            st.error(line)
        return None


def fmt_usd(value: float | None) -> str:
    if value is None:
        return "—"
    return f"${value:,.6f}" if abs(value) < 0.01 else f"${value:,.4f}"


def fmt_num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def role_badge(role: str) -> str:
    return f":{ROLE_COLORS.get(role, 'gray')}-background[{ROLE_LABELS.get(role, role)}]"


def model_label(model: Mapping[str, Any] | None) -> str:
    if model is None:
        return "(trống)"
    tier = f"tier {model['tier']}" if model.get("tier") is not None else "chưa có tier"
    return f"{model['name']} · {tier} · {model['base_url']}"


def tier_text(model: Mapping[str, Any]) -> str:
    if model.get("tier") is None:
        return "chưa có tier"
    if model.get("tier_source") == "train_data":
        return f"tier {model['tier']} (dữ liệu train: {model.get('matched_name')})"
    return f"tier {model['tier']} (tự chọn)"


def price_text(model: Mapping[str, Any]) -> str:
    i, o = model.get("input_usd_per_mtok"), model.get("output_usd_per_mtok")
    if i is None or o is None:
        return "chưa có giá"
    return f"${i:g} vào / ${o:g} ra mỗi 1M token"


# ---------------------------------------------------------------------- Model library
def _tier_options(n_tiers: int | None) -> list[Any]:
    return [NO_TIER, *range(1, (n_tiers or 5) + 1)]


def library_page() -> None:
    client = get_client()
    st.title("Thư viện model")
    status = call(client.status)
    models = call(client.list_models)
    if status is None or models is None:
        return
    tiers = status["tiers"]
    n_tiers = tiers["n_tiers"]
    st.caption(
        f"Tier tra từ dữ liệu train: {tiers['n_models']} model, {n_tiers or '?'} tier "
        f"(`{tiers['source'] or 'chưa có'}`). Tier 1 = yếu nhất."
    )
    for error in status.get("load_errors", []):
        st.warning(error)
    if not status["encryption"]:
        st.info(
            f"Chưa đặt biến môi trường `{status['secret_env_var']}` (khoá mã hoá): chỉ lưu được "
            "model không cần API key, ví dụ Ollama trên máy."
        )

    for error in st.session_state.pop("lib_config_errors", []):
        st.error(f"Cấu hình vai trò đang dùng không còn hợp lệ: {error}")

    with st.expander("➕ Thêm model", expanded=not models):
        _add_model_form(client, status, n_tiers)

    if not models:
        st.info("Thư viện trống. Thêm ít nhất một model để cấu hình vai trò.")
    for model in models:
        _model_card(client, model, n_tiers)


def _add_model_form(client: ApiClient, status: Mapping[str, Any], n_tiers: int | None) -> None:
    name = st.text_input(
        "Tên model ở endpoint",
        key="lib_name",
        placeholder="llama3.1:8b",
        help="Đúng tên mà endpoint nhận trong trường `model`.",
    )
    search = st.text_input(
        "Tìm tên khác trong dữ liệu train (tuỳ chọn)", key="lib_search", placeholder="llama 3 8b"
    )
    candidates: list[dict[str, Any]] = []
    if name.strip():
        found = call(lambda: client.tier_lookup(name.strip()))
        candidates += [] if found is None else found["matches"]
    if search.strip():
        found_names = call(lambda: client.tier_names(search.strip()))
        known = {c["name"] for c in candidates}
        candidates += [
            {"name": n["name"], "tier": n["tier"], "exact": False, "score": None}
            for n in found_names or []
            if n["name"] not in known
        ]

    def describe(candidate: Mapping[str, Any]) -> str:
        how = (
            "khớp đúng"
            if candidate["exact"]
            else (f"gần đúng {candidate['score']:.2f}" if candidate.get("score") else "tìm thấy")
        )
        return f"{candidate['name']} — tier {candidate['tier']} ({how})"

    labels = [MANUAL, *(describe(c) for c in candidates)]
    default = 1 if candidates and candidates[0]["exact"] else 0
    picked = st.selectbox(
        "Tier theo dữ liệu train",
        labels,
        index=default,
        key="lib_match",
        help="Chọn một dòng gần đúng nghĩa là xác nhận đó là cùng model (cùng cỡ, cùng họ).",
    )
    match = None if picked == MANUAL else candidates[labels.index(picked) - 1]
    if match is None:
        manual = st.selectbox(
            "Tier tự chọn (để trống với model toán)", _tier_options(n_tiers), key="lib_tier"
        )
        tier = None if manual == NO_TIER else int(manual)
    else:
        tier = int(match["tier"])
        if not match["exact"]:
            st.caption("Nhà cung cấp, phiên bản, mức lượng tử có thể khác dữ liệu train.")

    base_url = st.text_input("Base URL", value=status.get("default_base_url", ""), key="lib_url")
    api_key = st.text_input(
        "API key (để trống nếu không cần)",
        type="password",
        key="lib_key",
        disabled=not status["encryption"],
    )
    quantization = st.text_input("Mức lượng tử (tuỳ chọn)", key="lib_quant", placeholder="Q4_K_M")
    left, right = st.columns(2)
    price_in = left.number_input(
        "Giá vào ($/1M token)", min_value=0.0, value=None, format="%.4f", key="lib_in"
    )
    price_out = right.number_input(
        "Giá ra ($/1M token)", min_value=0.0, value=None, format="%.4f", key="lib_out"
    )
    if st.button("Lưu model", type="primary", key="lib_save", disabled=not name.strip()):
        payload = {
            "name": name.strip(),
            "base_url": base_url.strip(),
            "quantization": quantization.strip(),
            "api_key": api_key or None,
            "input_usd_per_mtok": price_in,
            "output_usd_per_mtok": price_out,
            "tier": tier,
            "matched_name": None if match is None else match["name"],
        }
        saved = call(lambda: client.add_model(payload))
        if saved is not None:
            st.session_state["lib_flash"] = f"Đã lưu '{saved['name']}' ({tier_text(saved)})."
            for key in ("lib_name", "lib_search", "lib_key"):
                st.session_state.pop(key, None)
            st.rerun()
    if flash := st.session_state.pop("lib_flash", None):
        st.success(flash)


def _model_card(client: ApiClient, model: Mapping[str, Any], n_tiers: int | None) -> None:
    model_id = model["id"]
    with st.container(border=True):
        head, actions = st.columns([4, 1])
        head.markdown(f"**{model['name']}**  \n`{model['base_url']}`")
        key_text = "API key ••••" if model["has_api_key"] else "không có API key"
        quant = f" · {model['quantization']}" if model.get("quantization") else ""
        head.caption(f"{tier_text(model)} · {price_text(model)} · {key_text}{quant}")
        if model.get("likely_role"):
            head.caption(f"Thường hợp vai **{ROLE_NAMES[model['likely_role']]}**")
        if actions.button("Kiểm tra kết nối", key=f"test_{model_id}"):
            st.session_state[f"test_result_{model_id}"] = call(lambda: client.test_model(model_id))
        result = st.session_state.get(f"test_result_{model_id}")
        if result:
            if result["ok"]:
                st.success(
                    f"Kết nối được · {result['latency_ms']:.0f} ms · trả lời: {result['reply']!r}"
                )
            else:
                st.error(f"Không kết nối được: {result['error']}")
        with st.expander("Sửa / xoá"):
            options = _tier_options(n_tiers)
            current = model.get("tier") if model.get("tier") in options else NO_TIER
            tier = st.selectbox(
                "Tier", options, index=options.index(current), key=f"tier_{model_id}"
            )
            left, right = st.columns(2)
            price_in = left.number_input(
                "Giá vào ($/1M)",
                min_value=0.0,
                value=model.get("input_usd_per_mtok"),
                format="%.4f",
                key=f"in_{model_id}",
            )
            price_out = right.number_input(
                "Giá ra ($/1M)",
                min_value=0.0,
                value=model.get("output_usd_per_mtok"),
                format="%.4f",
                key=f"out_{model_id}",
            )
            new_key = st.text_input(
                "API key mới (để trống: giữ nguyên)", type="password", key=f"key_{model_id}"
            )
            drop_key = st.checkbox(
                "Xoá API key", key=f"dropkey_{model_id}", disabled=not model["has_api_key"]
            )
            save, delete = st.columns(2)
            if save.button("Lưu thay đổi", key=f"save_{model_id}"):
                changes: dict[str, Any] = {
                    "input_usd_per_mtok": price_in,
                    "output_usd_per_mtok": price_out,
                }
                new_tier = None if tier == NO_TIER else int(tier)
                if new_tier != model.get("tier"):
                    changes["tier"] = new_tier
                    if new_tier is not None and model.get("tier_source") == "train_data":
                        changes["matched_name"] = model.get("matched_name")
                if drop_key:
                    changes["api_key"] = ""
                elif new_key:
                    changes["api_key"] = new_key
                updated = call(lambda: client.update_model(model_id, changes))
                if updated is not None:
                    broken = updated.get("config_errors") or []
                    if broken:
                        st.session_state["lib_config_errors"] = broken
                    st.rerun()
            if delete.button("Xoá model", key=f"delete_{model_id}"):
                try:
                    client.delete_model(model_id)
                except ApiError as error:
                    for line in error.messages():
                        st.error(line)
                else:
                    st.rerun()


# ---------------------------------------------------------------------- Role configuration
_CFG_KEYS = {"math": "cfg_math", "small": "cfg_small", "strong": "cfg_strong"}


def _apply_to_widgets(config: Mapping[str, Any]) -> None:
    for role, key in _CFG_KEYS.items():
        st.session_state[key] = config.get(role)
    st.session_state["cfg_pct"] = int(round(float(config.get("target_strong_pct", 50))))


def _suggest(client: ApiClient) -> None:
    proposal = call(client.suggest_config)
    if proposal is not None:
        _apply_to_widgets(proposal["config"])
        st.session_state["cfg_reasons"] = proposal.get("reasons", [])


def config_page() -> None:
    client = get_client()
    st.title("Cấu hình vai trò")
    models = call(client.list_models)
    saved = call(client.get_config)
    if models is None or saved is None:
        return
    if not models:
        st.info("Thư viện trống: thêm model ở màn hình Thư viện model trước.")
        return
    by_id = {m["id"]: m for m in models}
    if not st.session_state.get("cfg_loaded"):
        _apply_to_widgets(saved["config"])
        st.session_state["cfg_loaded"] = True
    for key in _CFG_KEYS.values():  # a deleted model may still sit in the widget state
        if st.session_state.get(key) not in by_id:
            st.session_state[key] = None

    st.button("💡 Gợi ý cấu hình", on_click=_suggest, args=(client,))
    for reason in st.session_state.get("cfg_reasons", []):
        st.caption(f"• {reason}")

    options: list[int | None] = [None, *by_id]
    columns = st.columns(3)
    helps = {
        "math": "Câu toán (p_math ≥ τ) đi thẳng vào đây.",
        "small": "Câu thường, dễ (P < α).",
        "strong": "Câu thường, khó (P ≥ α).",
    }
    for column, (role, key) in zip(columns, _CFG_KEYS.items(), strict=True):
        column.selectbox(
            ROLE_NAMES[role],
            options,
            key=key,
            help=helps[role],
            format_func=lambda i: model_label(None if i is None else by_id[i]),
        )
    st.slider(
        "Tiết kiệm ↔ Chất lượng: % câu thường gửi Strong",
        min_value=0,
        max_value=100,
        step=5,
        key="cfg_pct",
        help="α là phân vị (1 − t) của P trên tập tham chiếu (val); "
        "đổi thanh trượt có hiệu lực ngay.",
    )
    proposal = {role: st.session_state[key] for role, key in _CFG_KEYS.items()}
    proposal["target_strong_pct"] = float(st.session_state["cfg_pct"])
    view = call(lambda: client.check_config(proposal))
    if view is None:
        return
    _show_check(view)

    changed = {k: proposal[k] for k in proposal} != {k: saved["config"].get(k) for k in proposal}
    if st.button("Lưu cấu hình", type="primary", disabled=not view["check"]["ok"] or not changed):
        if call(lambda: client.put_config(proposal)) is not None:
            st.session_state.pop("cfg_reasons", None)
            st.toast("Đã lưu cấu hình")
            st.rerun()
    st.caption(
        "Đang dùng: " + _config_summary(saved, by_id) + ("" if changed else " (trùng với trên)")
    )


def _show_check(view: Mapping[str, Any]) -> None:
    check = view["check"]
    gate = "bật" if check["gate_on"] else "tắt"
    router = "bật" if check["router_on"] else "tắt"
    alpha = "" if view.get("alpha") is None else f" · α = {view['alpha']:.4f}"
    st.markdown(f"**Cổng toán:** {gate} · **Router dễ/khó:** {router}{alpha}")
    for error in check["errors"]:
        st.error(error)
    for warning in check["warnings"]:
        st.warning(warning)
    for note in check["notes"]:
        st.caption(f"ℹ️ {note}")


def _config_summary(saved: Mapping[str, Any], by_id: Mapping[int, Mapping[str, Any]]) -> str:
    parts = []
    for role in ("math", "small", "strong"):
        model_id = saved["config"].get(role)
        name = by_id[model_id]["name"] if model_id in by_id else "—"
        parts.append(f"{ROLE_NAMES[role]} = {name}")
    parts.append(f"{saved['config'].get('target_strong_pct', 0):g}% Strong")
    return " · ".join(parts)


# ---------------------------------------------------------------------- Chat
def routing_caption(routing: Mapping[str, Any]) -> str:
    parts = [role_badge(routing["role"]), f"`{routing['model']}`"]
    if routing.get("p_strong") is not None:
        parts.append(f"P = {fmt_num(routing['p_strong'])} (α = {fmt_num(routing.get('alpha'))})")
    if routing.get("p_math") is not None:
        parts.append(f"p_math = {fmt_num(routing['p_math'])} (τ = {fmt_num(routing.get('tau'))})")
    approx = "≈" if routing.get("usage_estimated") else ""
    parts.append(f"{approx}{routing['tokens_in']} + {routing['tokens_out']} token")
    parts.append(fmt_usd(routing.get("cost_usd")))
    parts.append(f"{routing['latency_ms']:.0f} ms")
    return " · ".join(parts)


def _send_feedback(client: ApiClient, message: dict[str, Any], thumbs: int) -> None:
    routing = message["routing"]
    try:
        client.feedback(routing["request_id"], thumbs)
    except ApiError as error:
        message["feedback_error"] = "; ".join(error.messages())
    else:
        message["thumbs"] = thumbs
        message.pop("feedback_error", None)


def chat_page() -> None:
    client = get_client()
    st.title("Chat")
    messages: list[dict[str, Any]] = st.session_state.setdefault("chat_messages", [])
    if st.button("Hội thoại mới", disabled=not messages):
        messages.clear()
        st.rerun()

    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            if message.get("error"):
                for line in message["error"]:
                    st.error(line)
                continue
            st.markdown(message["content"])
            routing = message.get("routing")
            if routing is None:
                continue
            st.caption(routing_caption(routing))
            if routing.get("fallback_from"):
                st.caption(
                    f"⚠️ Dự phòng: {ROLE_NAMES[routing['fallback_from']]} lỗi → "
                    f"{ROLE_NAMES[routing['role']]}"
                )
            for note in routing.get("notes", []):
                st.caption(f"ℹ️ {note}")
            if message.get("feedback_error"):
                st.caption(f"⚠️ Chưa ghi được đánh giá: {message['feedback_error']}")
            up, down, _ = st.columns([1, 1, 8])
            thumbs = message.get("thumbs")
            up.button(
                "👍",
                key=f"up_{index}",
                disabled=thumbs == 1,
                on_click=_send_feedback,
                args=(client, message, 1),
            )
            down.button(
                "👎",
                key=f"down_{index}",
                disabled=thumbs == -1,
                on_click=_send_feedback,
                args=(client, message, -1),
            )

    prompt = st.chat_input("Nhập câu hỏi…")
    if prompt:
        messages.append({"role": "user", "content": prompt})
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if not m.get("error") and m.get("content") is not None
        ]
        with st.spinner("Đang định tuyến và gọi model…"):
            try:
                answer = client.chat(history)
            except ApiError as error:
                messages.append({"role": "assistant", "content": None, "error": error.messages()})
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": answer["choices"][0]["message"]["content"],
                        "routing": answer["routing"],
                    }
                )
        st.rerun()


# ---------------------------------------------------------------------- Statistics
def stats_page() -> None:
    client = get_client()
    st.title("Thống kê")
    stats = call(lambda: client.stats(50))
    if stats is None:
        return
    if not stats["n_requests"]:
        st.info("Chưa có câu hỏi nào qua router.")
        return
    row = st.columns(4)
    row[0].metric(
        "Số câu đã trả lời",
        stats["n_ok"],
        help="Câu mà mọi model (kể cả dự phòng) đều lỗi không được tính ở đây.",
    )
    row[1].metric("Chi phí thực tế", fmt_usd(stats["cost_usd"]))
    row[2].metric(
        "Nếu gửi hết Strong (ước tính)",
        fmt_usd(stats["all_strong_cost_usd"]),
        help="Cùng số token vào/ra, tính theo giá model Strong "
        "(hoặc model chung khi không có Strong). Strong thật thường trả lời dài hơn, "
        "nên đây là ước tính thấp.",
    )
    row[3].metric("Tiết kiệm", fmt_usd(stats["saving_usd"]))
    if stats["n_failed"]:
        st.caption(f"⚠️ {stats['n_failed']} câu không trả lời được vì mọi model được chọn đều lỗi.")
    row = st.columns(4)
    latency = stats["mean_latency_ms"]
    row[0].metric("Độ trễ trung bình", "—" if latency is None else f"{latency:.0f} ms")
    rate = stats["thumbs_up_rate"]
    row[1].metric(
        "Tỉ lệ 👍",
        "—" if rate is None else f"{rate:.0%}",
        help=f"{stats['n_feedback']} lượt đánh giá",
    )
    row[2].metric("Số lần dự phòng", stats["n_fallback"])
    row[3].metric("Token vào / ra", f"{stats['tokens_in']:,} / {stats['tokens_out']:,}")

    if stats["role_counts"]:
        st.subheader("Tỉ lệ từng vai")
        shares = pd.DataFrame(
            {
                "vai": [f"{ROLE_NAMES[r]} ({ROLE_LABELS[r]})" for r in stats["role_counts"]],
                "số câu": list(stats["role_counts"].values()),
            }
        ).set_index("vai")
        st.bar_chart(shares)
    st.subheader("Câu gần đây")
    recent = pd.DataFrame(stats["recent"])
    if not recent.empty:
        recent["prompt"] = recent["prompt"].str.slice(0, 80)
        st.dataframe(
            recent[
                [
                    "created_at",
                    "prompt",
                    "role",
                    "model",
                    "p_strong",
                    "alpha",
                    "p_math",
                    "cost_usd",
                    "latency_ms",
                    "fallback_from",
                    "thumbs",
                    "error",
                ]
            ],
            hide_index=True,
        )
