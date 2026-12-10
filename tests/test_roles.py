"""Tests for role selection (routing/roles.py): the 1/2/3-model table and alpha."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from llmrouter.gate.base import MathGate
from llmrouter.routers.base import Router
from llmrouter.routing import RoleConfig, RoleRouter, RoleSlot, active_components


class WordGate(MathGate):
    """p_math = 1 if the prompt contains 'math', else 0."""

    uses_embeddings = False
    registry_name = "_word_gate"

    def math_probability(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        return np.array([1.0 if "math" in p else 0.0 for p in prompts])


class LengthRouter(Router):
    """theta[t] = t * (len(prompt) - 20) / 10: longer prompts need stronger tiers."""

    uses_embeddings = False
    registry_name = "_length_router"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.n_tiers = 5

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        x = np.array([(len(p) - 20) / 10 for p in prompts], dtype=np.float64)
        return x[:, None] * np.arange(1, 6)[None, :]


MATH = RoleSlot("math-7b")
SMALL = RoleSlot("small-8b", tier=2)
STRONG = RoleSlot("strong-70b", tier=5)
PROMPTS = [
    "short one",  # 9 chars
    "a math question here",  # maths
    "a somewhat longer question about history",  # 40 chars
    "medium length question",  # 22 chars
]
# Reference set: prompt lengths 0..59 -> P increases with length; 50% -> alpha at length 30.
REFERENCE = LengthRouter().tier_scores(["x" * n for n in range(60)])


def _router() -> RoleRouter:
    return RoleRouter(WordGate(), 0.5, LengthRouter(), REFERENCE)


def _roles(config: RoleConfig) -> list[str]:
    return [d.role for d in _router().decide(PROMPTS, config)]


def test_active_components_table() -> None:
    assert active_components(RoleConfig(small=SMALL)) == (False, False)
    assert active_components(RoleConfig(strong=STRONG)) == (False, False)
    assert active_components(RoleConfig(math=MATH, small=SMALL)) == (True, False)
    assert active_components(RoleConfig(small=SMALL, strong=STRONG)) == (False, True)
    assert active_components(RoleConfig(math=MATH, small=SMALL, strong=STRONG)) == (True, True)


def test_one_general_model_takes_everything() -> None:
    decisions = _router().decide(PROMPTS, RoleConfig(strong=STRONG))
    assert {d.model for d in decisions} == {"strong-70b"}
    assert all(d.p_math is None and d.p_strong is None for d in decisions)


def test_math_plus_one_general_model() -> None:
    assert _roles(RoleConfig(math=MATH, small=SMALL)) == ["small", "math", "small", "small"]


def test_small_and_strong_without_math_route_everything() -> None:
    # 50% target -> alpha at length 30: only the 40-character prompt goes Strong; the maths
    # prompt is routed like any other because there is no Math role.
    config = RoleConfig(small=SMALL, strong=STRONG, target_strong_pct=50)
    decisions = _router().decide(PROMPTS, config)
    assert [d.role for d in decisions] == ["small", "small", "strong", "small"]
    assert all(d.p_strong is not None for d in decisions)


def test_three_roles() -> None:
    config = RoleConfig(math=MATH, small=SMALL, strong=STRONG, target_strong_pct=50)
    decisions = _router().decide(PROMPTS, config)
    assert [d.role for d in decisions] == ["small", "math", "strong", "small"]
    assert decisions[1].p_strong is None and decisions[1].p_math == 1.0
    assert decisions[0].tau == 0.5 and decisions[0].alpha is not None


def test_slider_moves_alpha_without_refit() -> None:
    router = _router()
    base = RoleConfig(math=MATH, small=SMALL, strong=STRONG)
    shares = []
    for pct in (0, 10, 50, 100):
        config = RoleConfig(base.math, base.small, base.strong, target_strong_pct=pct)
        reference_p = Router.pair_probability(REFERENCE, 5, 2)
        shares.append(float(np.mean(reference_p >= router.alpha(config))))
    assert shares == pytest.approx([0.0, 0.1, 0.5, 1.0])
    roles_none = _roles(RoleConfig(math=MATH, small=SMALL, strong=STRONG, target_strong_pct=0))
    roles_all = _roles(RoleConfig(math=MATH, small=SMALL, strong=STRONG, target_strong_pct=100))
    assert roles_none == ["small", "math", "small", "small"]
    assert roles_all == ["strong", "math", "strong", "strong"]


def test_alpha_ignores_maths_reference_questions_when_math_is_on() -> None:
    # The 30 longest reference prompts are labelled maths: with Math on, the slider is a share
    # of the other 30, so 50% puts alpha at length 15 instead of 30.
    is_math = np.arange(60) >= 30
    router = RoleRouter(WordGate(), 0.5, LengthRouter(), REFERENCE, is_math)
    three = RoleConfig(math=MATH, small=SMALL, strong=STRONG)
    two = RoleConfig(small=SMALL, strong=STRONG)
    p = Router.pair_probability(REFERENCE, 5, 2)
    assert np.mean(p[~is_math] >= router.alpha(three)) == pytest.approx(0.5)
    assert np.mean(p >= router.alpha(two)) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one entry per reference"):
        RoleRouter(reference_scores=REFERENCE, reference_is_math=is_math[:10])


def test_mandatory_rules() -> None:
    with pytest.raises(ValueError, match="no role"):
        RoleConfig().validate()
    with pytest.raises(ValueError, match="general model"):
        RoleConfig(math=MATH).validate()
    with pytest.raises(ValueError, match="lower than"):
        RoleConfig(small=RoleSlot("a", 4), strong=RoleSlot("b", 3)).validate()
    with pytest.raises(ValueError, match="tiers start at 1"):
        RoleConfig(small=RoleSlot("a", 0), strong=STRONG).validate()
    with pytest.raises(ValueError, match="need a tier"):
        RoleConfig(small=RoleSlot("a"), strong=STRONG).validate()
    with pytest.raises(ValueError, match="target_strong_pct"):
        RoleConfig(small=SMALL, target_strong_pct=120).validate()


def test_missing_components_are_reported() -> None:
    with pytest.raises(ValueError, match="math gate"):
        RoleRouter().decide(PROMPTS, RoleConfig(math=MATH, small=SMALL))
    with pytest.raises(ValueError, match="no router"):
        RoleRouter().decide(PROMPTS, RoleConfig(small=SMALL, strong=STRONG))
    with pytest.raises(ValueError, match="calibrate"):
        RoleRouter(router=LengthRouter()).decide(PROMPTS, RoleConfig(small=SMALL, strong=STRONG))


def test_from_dict() -> None:
    config = RoleConfig.from_dict(
        {
            "math": {"model": "m"},
            "small": {"model": "s", "tier": "2"},
            "strong": {"model": ""},
            "target_strong_pct": 30,
        }
    )
    assert config == RoleConfig(RoleSlot("m"), RoleSlot("s", 2), None, 30.0)
    assert _router().decide([], RoleConfig(small=SMALL)) == []
