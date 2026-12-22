"""The one interface every easy/hard routing algorithm implements.

A router is fit once on battles between capability tiers (``1`` = weakest .. ``n_tiers`` =
strongest) and knows nothing about concrete models. For each prompt it gives a score
``theta[t]`` per tier; the probability that the Strong role's tier beats the Small role's tier
is ``P = sigmoid(theta[strong] - theta[weak])``. Which two tiers are compared is only known at
run time (from the role configuration), so swapping models never needs a new fit.

The decision rule is fixed: ``P >= alpha -> Strong``; alpha comes from calibration on a
reference question set, never from the router.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from llmrouter.embeddings.base import Embedder
from llmrouter.registry import ROUTERS

SCHEMA_VERSION = 2
_META_FILE = "meta.json"


def sigmoid(x: NDArray[np.floating]) -> NDArray[np.float64]:
    """Numerically stable logistic function."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def unique_prompts(battles: pd.DataFrame) -> list[str]:
    """The distinct prompts of ``battles`` in sorted order: the rows ``fit`` expects."""
    return sorted(battles["prompt"].astype(str).unique().tolist())


class Router(ABC):
    """Base class. Subclasses implement ``tier_scores`` and, if they learn, ``fit``."""

    registry_name: ClassVar[str]
    #: Set to False for routers that never look at embeddings (skips embedding at fit time).
    uses_embeddings: ClassVar[bool] = True

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.n_tiers = 0
        self._embedder: Embedder | None = None
        self._embedder_name: str | None = None

    # ------------------------------------------------------------------ learning
    def fit(
        self,
        battles: pd.DataFrame,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        """Learn from tier battles (standard schema plus ``tier_a``/``tier_b``).

        ``embeddings[i]`` is the embedding of ``unique_prompts(battles)[i]`` (one row per
        distinct prompt, sorted), not one per battle. Subclasses call ``super().fit(...)``
        first so the embedder and the number of tiers are recorded.
        """
        for column in ("tier_a", "tier_b"):
            if column not in battles.columns:
                raise ValueError(f"router '{self.registry_name}' needs tier_a / tier_b columns")
        if len(battles):
            self.n_tiers = int(max(battles["tier_a"].max(), battles["tier_b"].max()))
        if self.uses_embeddings:
            if embedder is None or embeddings is None:
                raise ValueError(f"router '{self.registry_name}' needs embeddings to fit")
            if len(embeddings) != battles["prompt"].nunique():
                raise ValueError("embeddings need one row per distinct prompt of the battles")
            self._embedder = embedder
            self._embedder_name = embedder.name

    # ----------------------------------------------------------------- inference
    @abstractmethod
    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        """Per-prompt tier scores, shape ``(n, n_tiers)``; column ``t - 1`` is tier ``t``.

        Higher means the tier is more likely to answer this prompt well. Only differences
        between columns matter.
        """

    def check_pair(self, strong_tier: int, weak_tier: int) -> None:
        """Raise unless both tiers exist and the strong tier is strictly higher."""
        for tier in (strong_tier, weak_tier):
            if not 1 <= tier <= self.n_tiers:
                raise ValueError(f"tier {tier} outside 1..{self.n_tiers}")
        if strong_tier <= weak_tier:
            raise ValueError(
                f"Strong tier ({strong_tier}) must be higher than Small tier ({weak_tier})"
            )

    @staticmethod
    def pair_probability(
        scores: NDArray[np.floating], strong_tier: int, weak_tier: int
    ) -> NDArray[np.float64]:
        """``P(strong tier beats weak tier)`` from tier scores: ``sigmoid(theta_s - theta_w)``."""
        scores = np.asarray(scores, dtype=np.float64)
        return sigmoid(scores[:, strong_tier - 1] - scores[:, weak_tier - 1])

    def strong_win_rate(
        self, prompts: Sequence[str], strong_tier: int, weak_tier: int
    ) -> NDArray[np.float64]:
        """``P(strong wins)`` per prompt: shape ``(n,)``, values in [0, 1], no NaN."""
        self.check_pair(strong_tier, weak_tier)
        if len(prompts) == 0:
            return np.empty(0, dtype=np.float64)
        p = self.pair_probability(self.tier_scores(prompts), strong_tier, weak_tier)
        return self.check_probabilities(p, len(prompts))

    def route(
        self, prompts: Sequence[str], strong_tier: int, weak_tier: int, alpha: float
    ) -> NDArray[np.bool_]:
        """True where the prompt goes to the Strong role (``P(strong) >= alpha``)."""
        return self.strong_win_rate(prompts, strong_tier, weak_tier) >= alpha

    def explain(
        self, prompts: Sequence[str], strong_tier: int, weak_tier: int
    ) -> list[dict[str, Any]]:
        """Per-prompt details for ``route --explain``; routers may add their own fields."""
        return [
            {"p_strong": float(p)} for p in self.strong_win_rate(prompts, strong_tier, weak_tier)
        ]

    @staticmethod
    def check_probabilities(p: NDArray[np.float64], n: int) -> NDArray[np.float64]:
        """Validate the ``strong_win_rate`` contract and return ``p``."""
        if p.shape != (n,):
            raise ValueError(f"expected shape ({n},), got {p.shape}")
        if n and not np.all((p >= 0.0) & (p <= 1.0)):
            raise ValueError("strong_win_rate must be in [0, 1] with no NaN")
        return p

    # --------------------------------------------------------------- persistence
    def get_params(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this router; subclasses extend this."""
        return {"seed": self.seed}

    def _save_state(self, path: Path) -> None:  # noqa: B027 - optional hook
        """Write learned state into directory ``path``."""

    def _load_state(self, path: Path) -> None:  # noqa: B027 - optional hook
        """Read learned state from directory ``path``."""

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "router": self.registry_name,
            "embedder": self._embedder_name,
            "n_tiers": self.n_tiers,
            "params": self.get_params(),
        }
        (directory / _META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self._save_state(directory)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> Router:
        """Rebuild a saved router; refuses an embedder different from the one used to fit."""
        directory = Path(path)
        meta = json.loads((directory / _META_FILE).read_text(encoding="utf-8"))
        if meta["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"router state has schema version {meta['schema_version']}, "
                f"this code expects {SCHEMA_VERSION}; fit again"
            )
        router_cls = ROUTERS.get(meta["router"])
        if not issubclass(router_cls, cls):
            raise TypeError(f"saved router is '{meta['router']}', not a {cls.__name__}")
        saved_embedder = meta["embedder"]
        if saved_embedder is not None:
            current = embedder.name if embedder is not None else None
            if current != saved_embedder:
                raise ValueError(
                    f"router was fit with embedder '{saved_embedder}' "
                    f"but is being loaded with '{current}'"
                )
        router = router_cls(**meta["params"])
        router.n_tiers = int(meta["n_tiers"])
        if saved_embedder is not None:
            router._embedder = embedder
            router._embedder_name = saved_embedder
        router._load_state(directory)
        return router
