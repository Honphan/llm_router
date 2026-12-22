from __future__ import annotations

import pytest

from llmrouter.llm.cost import ModelPrice, blended_usd_per_mtok, cost_usd, mixed_cost_usd

GPT4 = ModelPrice(10.0, 30.0)
MIXTRAL = ModelPrice(0.24, 0.24)
MATH = ModelPrice(0.1, 0.2)


def test_paper_appendix_d_blended_prices() -> None:
    # (95 * 10 + 264 * 30) / (95 + 264) = 24.7 USD per million tokens
    assert blended_usd_per_mtok(GPT4, 95, 264) == pytest.approx(24.7, abs=0.05)
    assert blended_usd_per_mtok(MIXTRAL, 95, 264) == pytest.approx(0.24)


def test_cost_usd_and_mixed_cost() -> None:
    assert cost_usd(GPT4, 1_000_000, 1_000_000) == pytest.approx(40.0)
    prices = {"strong": GPT4, "small": MIXTRAL, "math": MATH}
    each = {role: cost_usd(price, 95, 264) for role, price in prices.items()}
    assert mixed_cost_usd({"strong": 1.0}, prices, 95, 264) == pytest.approx(each["strong"])
    shares = {"math": 0.2, "small": 0.5, "strong": 0.3}
    expected = sum(shares[role] * each[role] for role in shares)
    assert mixed_cost_usd(shares, prices, 95, 264) == pytest.approx(expected)
    # A role with zero share needs no price.
    assert mixed_cost_usd({"small": 1.0, "other": 0.0}, prices, 95, 264) == pytest.approx(
        each["small"]
    )


def test_from_config_and_validation() -> None:
    price = ModelPrice.from_config({"name": "x", "input_usd_per_mtok": 1, "output_usd_per_mtok": 2})
    assert price == ModelPrice(1.0, 2.0)
    with pytest.raises(ValueError):
        blended_usd_per_mtok(price, 0, 0)
    with pytest.raises(ValueError, match="sum to 1"):
        mixed_cost_usd({"small": 0.5}, {"small": price}, 1, 1)
    with pytest.raises(ValueError, match="no price"):
        mixed_cost_usd({"strong": 1.0}, {"small": price}, 1, 1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        mixed_cost_usd({"small": 1.2}, {"small": price}, 1, 1)
