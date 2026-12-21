"""Configuration checks and role suggestions for the model library.

Mandatory errors come from ``routing.roles.RoleConfig.validate`` (the router cannot serve the
configuration); the recommended rules of the design ("Quy tắc kiểm tra cấu hình") only warn.
Thresholds (minimum tier gap, maths name patterns) come from the serving config.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from llmrouter.routing.roles import ROLES, RoleConfig, RoleSlot, active_components


@dataclass(frozen=True)
class LibraryModel:
    """What the checks need to know about a model of the library."""

    id: int
    name: str
    tier: int | None = None
    input_usd_per_mtok: float | None = None
    output_usd_per_mtok: float | None = None

    @property
    def price(self) -> float | None:
        """Mean of the input and output price (USD / 1M tokens), ``None`` if either is unknown."""
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return (self.input_usd_per_mtok + self.output_usd_per_mtok) / 2


@dataclass
class ConfigCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    gate_on: bool = False
    router_on: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def matches_math_name(name: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, name, flags=re.IGNORECASE) for pattern in patterns)


def role_config(roles: Mapping[str, LibraryModel | None], target_strong_pct: float) -> RoleConfig:
    """The ``RoleConfig`` for models placed in roles (Math carries no tier)."""
    slots: dict[str, RoleSlot | None] = {}
    for role in ROLES:
        model = roles.get(role)
        if model is None:
            slots[role] = None
        else:
            slots[role] = RoleSlot(model.name, None if role == "math" else model.tier)
    return RoleConfig(**slots, target_strong_pct=float(target_strong_pct))


def check_config(
    roles: Mapping[str, LibraryModel | None],
    target_strong_pct: float,
    *,
    n_tiers: int | None = None,
    min_tier_gap: int = 2,
) -> ConfigCheck:
    """Errors (cannot route) and warnings (allowed but not recommended) for a configuration."""
    config = role_config(roles, target_strong_pct)
    check = ConfigCheck()
    try:
        config.validate()
    except ValueError as error:
        check.errors.append(str(error))
        return check
    check.gate_on, check.router_on = active_components(config)
    small, strong, math = roles.get("small"), roles.get("strong"), roles.get("math")

    if n_tiers:
        for role, model in (("small", small), ("strong", strong)):
            if check.router_on and model is not None and model.tier is not None:
                if not 1 <= model.tier <= n_tiers:
                    check.errors.append(
                        f"Tier của {role.capitalize()} ({model.tier}) nằm ngoài 1..{n_tiers} "
                        "của router"
                    )

    if not check.router_on:
        general = small or strong
        if math is None:
            check.notes.append("chỉ một model: mọi câu vào model đó, không có tối ưu chi phí")
        elif general is not None and math.id == general.id:
            check.notes.append(
                "Math và model chung là cùng một model: định tuyến không có tác dụng"
            )
    if check.router_on and small is not None and strong is not None:
        assert small.tier is not None and strong.tier is not None
        if strong.tier - small.tier < min_tier_gap:
            check.warnings.append(
                f"Strong chỉ cao hơn Small {strong.tier - small.tier} tier "
                f"(khuyến nghị ít nhất {min_tier_gap}): router phân biệt kém các tier gần nhau"
            )
        if small.price is not None and strong.price is not None:
            if small.price > strong.price:
                check.warnings.append(
                    f"'{strong.name}' vừa mạnh hơn vừa rẻ hơn '{small.name}': "
                    "nên dùng nó cho cả hai vai"
                )
            elif small.price == strong.price:
                check.warnings.append("Small không rẻ hơn Strong: định tuyến không tiết kiệm được")
    if math is not None and strong is not None and math.id != strong.id:
        if math.price is not None and strong.price is not None and math.price >= strong.price:
            check.warnings.append("Math không rẻ hơn Strong")
    for role, model in (("small", small), ("strong", strong), ("math", math)):
        if model is not None and model.price is None:
            check.notes.append(f"{role.capitalize()} chưa có giá: chi phí của nó không được tính")
    return check


def likely_role(
    model: LibraryModel, n_tiers: int | None, math_patterns: Sequence[str]
) -> str | None:
    """The role a model usually fits ("thường hợp vai …"), or ``None`` if nothing stands out."""
    if matches_math_name(model.name, math_patterns):
        return "math"
    if model.tier is None or not n_tiers:
        return None
    if model.tier >= n_tiers - 1:
        return "strong"
    if model.tier <= max(1, n_tiers - 2):
        return "small"
    return None


def suggest_roles(
    models: Sequence[LibraryModel], math_patterns: Sequence[str], min_tier_gap: int = 2
) -> tuple[dict[str, int | None], list[str]]:
    """Suggested ``{role: model id}`` for the whole library, with the reasons.

    Strong = highest tier (cheapest on ties); Small = cheapest model at least ``min_tier_gap``
    tiers below Strong (any lower tier if none is that far); Math = cheapest model whose name
    looks like a maths model.
    """
    reasons: list[str] = []
    choice: dict[str, int | None] = dict.fromkeys(ROLES)

    def cost_key(model: LibraryModel) -> float:
        return model.price if model.price is not None else float("inf")

    maths = [m for m in models if matches_math_name(m.name, math_patterns)]
    general = [m for m in models if m not in maths and m.tier is not None]
    if maths:
        best = min(maths, key=lambda m: (cost_key(m), m.id))
        choice["math"] = best.id
        reasons.append(f"Math = '{best.name}': tên giống model toán")
    if not general:
        if maths and len(models) > len(maths):
            reasons.append("chưa model chung nào có tier: đặt tier trong thư viện")
        elif not models:
            reasons.append("thư viện trống")
        if choice["math"] is not None:
            choice["math"] = None
            reasons.append("Math cần ít nhất một model chung: chưa gợi ý")
        return choice, reasons

    strong = max(general, key=lambda m: (m.tier or 0, -cost_key(m), -m.id))
    choice["strong"] = strong.id
    reasons.append(f"Strong = '{strong.name}': tier cao nhất ({strong.tier})")
    assert strong.tier is not None
    lower = [m for m in general if m.tier is not None and m.tier < strong.tier]
    far = [m for m in lower if strong.tier - (m.tier or 0) >= min_tier_gap]
    pool = far or lower
    if pool:
        small = min(pool, key=lambda m: (cost_key(m), -(m.tier or 0), m.id))
        choice["small"] = small.id
        gap = "" if far else f" (không model nào thấp hơn {min_tier_gap} tier)"
        reasons.append(
            f"Small = '{small.name}': rẻ nhất trong các tier thấp hơn ({small.tier}){gap}"
        )
    else:
        reasons.append("không model nào có tier thấp hơn Strong: router dễ/khó tắt")
    return choice, reasons
