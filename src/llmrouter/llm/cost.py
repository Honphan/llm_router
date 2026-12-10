"""Token cost arithmetic (RouteLLM appendix D). Prices are entered per model, never hard-coded."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelPrice:
    """USD per one million input / output tokens."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float

    @classmethod
    def from_config(cls, model: Mapping[str, Any]) -> ModelPrice:
        return cls(
            input_usd_per_mtok=float(model["input_usd_per_mtok"]),
            output_usd_per_mtok=float(model["output_usd_per_mtok"]),
        )


def cost_usd(price: ModelPrice, tokens_in: float, tokens_out: float) -> float:
    """Cost of one call (or a batch) with the given token counts."""
    return (tokens_in * price.input_usd_per_mtok + tokens_out * price.output_usd_per_mtok) / 1e6


def blended_usd_per_mtok(price: ModelPrice, tokens_in: float, tokens_out: float) -> float:
    """Average price per million tokens for a given input/output token mix."""
    total = tokens_in + tokens_out
    if total <= 0:
        raise ValueError("token counts must sum to a positive number")
    return cost_usd(price, tokens_in, tokens_out) / total * 1e6


def mixed_cost_usd(
    shares: Mapping[str, float],
    prices: Mapping[str, ModelPrice],
    tokens_in: float,
    tokens_out: float,
) -> float:
    """Expected cost per query when ``shares[role]`` of queries go to each role.

    Shares must be in [0, 1] and sum to 1; every role with a share needs a price.
    """
    total = 0.0
    for role, share in shares.items():
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"share of '{role}' must be in [0, 1]")
        if share and role not in prices:
            raise ValueError(f"no price for role '{role}'")
        if share:
            total += share * cost_usd(prices[role], tokens_in, tokens_out)
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError("shares must sum to 1")
    return total
