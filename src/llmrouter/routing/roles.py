"""Send each prompt to exactly one of the three roles: Math, Small, Strong.

The two components switch on by themselves when the roles they need have a model, so every
configuration of one to three models goes through the same code path:

=========================  ==========  ===============  ==========================================
Roles with a model         Math gate   Easy/hard router  Behaviour
=========================  ==========  ===============  ==========================================
one general model          off         off              everything to that model
Math + one general model   on          off              maths -> Math, rest -> the general model
Small + Strong             off         on               P >= alpha -> Strong, else Small
Math + Small + Strong      on          on               maths -> Math; the rest via the router
=========================  ==========  ===============  ==========================================

alpha is the ``(1 - t)`` quantile of ``P`` on a reference question set, with ``t`` the target
share of Strong calls; it is recomputed from stored reference tier scores, so changing the
models (their tiers) or the slider needs no model call and no refit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llmrouter.evaluation.calibrate import threshold_for_rate
from llmrouter.gate.base import MathGate
from llmrouter.routers.base import Router

ROLES = ("math", "small", "strong")


@dataclass(frozen=True)
class RoleSlot:
    """The model placed in a role, and its capability tier (general models only)."""

    model: str
    tier: int | None = None


@dataclass(frozen=True)
class RoleConfig:
    math: RoleSlot | None = None
    small: RoleSlot | None = None
    strong: RoleSlot | None = None
    #: Desired share of non-maths prompts sent to Strong, in percent (the UI slider).
    target_strong_pct: float = 50.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoleConfig:
        """Build from ``{math: {model, tier?}, small: ..., strong: ..., target_strong_pct}``."""
        slots: dict[str, RoleSlot | None] = {}
        for role in ROLES:
            entry = data.get(role)
            if entry is None or not entry.get("model"):
                slots[role] = None
            else:
                tier = entry.get("tier")
                slots[role] = RoleSlot(str(entry["model"]), None if tier is None else int(tier))
        return cls(**slots, target_strong_pct=float(data.get("target_strong_pct", 50.0)))

    def general(self) -> list[tuple[str, RoleSlot]]:
        """The general-purpose roles that have a model, as ``(role, slot)``."""
        return [(role, slot) for role in ("small", "strong") if (slot := getattr(self, role))]

    def validate(self) -> None:
        """Raise on configurations the router cannot serve (the mandatory rules)."""
        general = self.general()
        if not general:
            if self.math is None:
                raise ValueError("no role has a model")
            raise ValueError("Math needs at least one general model (Small or Strong)")
        if not 0.0 <= self.target_strong_pct <= 100.0:
            raise ValueError("target_strong_pct must be in [0, 100]")
        if self.small is not None and self.strong is not None:
            if self.small.tier is None or self.strong.tier is None:
                raise ValueError("Small and Strong need a tier for the easy/hard router")
            if self.small.tier < 1:
                raise ValueError(f"tiers start at 1, got Small tier {self.small.tier}")
            if self.small.tier >= self.strong.tier:
                raise ValueError(
                    f"Small tier ({self.small.tier}) must be lower than "
                    f"Strong tier ({self.strong.tier})"
                )


def active_components(config: RoleConfig) -> tuple[bool, bool]:
    """``(math gate on, easy/hard router on)`` for a configuration."""
    general = config.general()
    gate_on = config.math is not None and len(general) >= 1
    router_on = config.small is not None and config.strong is not None
    return gate_on, router_on


@dataclass(frozen=True)
class Decision:
    """Where one prompt goes and why."""

    role: str
    model: str
    p_math: float | None
    p_strong: float | None
    alpha: float | None
    tau: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RoleRouter:
    """Apply the math gate and the easy/hard router according to a role configuration."""

    def __init__(
        self,
        gate: MathGate | None = None,
        tau: float | None = None,
        router: Router | None = None,
        reference_scores: NDArray[np.floating] | None = None,
        reference_is_math: NDArray[np.bool_] | None = None,
    ) -> None:
        self.gate = gate
        self.tau = tau
        self.router = router
        self.reference_scores = (
            None if reference_scores is None else np.asarray(reference_scores, dtype=np.float64)
        )
        self.reference_is_math = (
            None if reference_is_math is None else np.asarray(reference_is_math, dtype=bool)
        )
        if (
            self.reference_scores is not None
            and self.reference_is_math is not None
            and len(self.reference_is_math) != len(self.reference_scores)
        ):
            raise ValueError("reference_is_math must have one entry per reference question")

    def alpha(self, config: RoleConfig) -> float:
        """Threshold giving ``target_strong_pct`` Strong calls on the reference set.

        When Math has a model, maths questions go to Math before the router, so the slider is a
        share of the non-maths questions: alpha is then computed on the reference questions not
        labelled maths (if those labels were stored by ``calibrate``).
        """
        if self.reference_scores is None:
            raise ValueError("no reference scores: run 'calibrate' for the router")
        assert config.small is not None and config.strong is not None
        assert config.small.tier is not None and config.strong.tier is not None
        if self.router is not None:
            self.router.check_pair(config.strong.tier, config.small.tier)
        reference = self.reference_scores
        gate_on, _ = active_components(config)
        if gate_on and self.reference_is_math is not None and not self.reference_is_math.all():
            reference = reference[~self.reference_is_math]
        p = Router.pair_probability(reference, config.strong.tier, config.small.tier)
        return threshold_for_rate(p, config.target_strong_pct / 100.0)

    def decide(self, prompts: Sequence[str], config: RoleConfig) -> list[Decision]:
        config.validate()
        gate_on, router_on = active_components(config)
        n = len(prompts)
        roles = np.empty(n, dtype=object)
        p_math: NDArray[np.float64] | None = None
        p_strong = np.full(n, np.nan)
        alpha: float | None = None

        rest = np.ones(n, dtype=bool)
        if gate_on:
            if self.gate is None or self.tau is None:
                raise ValueError("Math has a model but no math gate (and tau) is loaded")
            p_math = self.gate.math_probability(list(prompts))
            rest = p_math < self.tau
            roles[~rest] = "math"
        idx = np.flatnonzero(rest)
        if router_on:
            if self.router is None:
                raise ValueError("Small and Strong have models but no router is loaded")
            assert config.small is not None and config.strong is not None
            assert config.small.tier is not None and config.strong.tier is not None
            alpha = self.alpha(config)
            if idx.size:
                p = self.router.strong_win_rate(
                    [prompts[i] for i in idx], config.strong.tier, config.small.tier
                )
                p_strong[idx] = p
                roles[idx] = np.where(p >= alpha, "strong", "small")
        else:
            roles[idx] = config.general()[0][0]

        decisions = []
        for i in range(n):
            role = str(roles[i])
            slot = getattr(config, role)
            decisions.append(
                Decision(
                    role=role,
                    model=slot.model,
                    p_math=None if p_math is None else float(p_math[i]),
                    p_strong=None if np.isnan(p_strong[i]) else float(p_strong[i]),
                    alpha=alpha,
                    tau=self.tau if gate_on else None,
                )
            )
        return decisions
