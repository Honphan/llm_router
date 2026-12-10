"""Similarity-weighted (SW) ranking router (RouteLLM section 4.2, eq. 9-10), over tiers.

For each query, every training prompt is weighted by how similar it is to the query; a
Bradley-Terry model over capability tiers is fit on the weighted tier battles of those prompts
and the tier scores are ``theta[t] = log strength[t]``, so
``P(strong) = sigmoid(theta[strong] - theta[weak]) = p_s / (p_s + p_w)``. Nothing is trained
ahead of time: ``fit`` only stores per-prompt embeddings and tier win matrices.

Differences from the paper / reference code:

* Battles are between tiers, not models, and the (strong, weak) tier pair is chosen at
  inference time: one fit serves every model pair.
* State is one embedding and one tier-by-tier win matrix per distinct training prompt; the
  Bradley-Terry problems of a batch of queries are solved together (MM algorithm). The optimum
  is the one the reference gets from one logistic regression per query.
* Battles inside one tier are dropped: they carry no information for a tier-level model.
* Optional ``top_k`` keeps only the k most similar training prompts per query (paper: all).
* The embedder is whatever the config names, not necessarily ``text-embedding-3-small``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from llmrouter.data.tiers import battles_to_tensor
from llmrouter.embeddings.base import Embedder
from llmrouter.registry import ROUTERS
from llmrouter.routers.base import Router
from llmrouter.routers.sw_ranking import bradley_terry as bt

log = logging.getLogger(__name__)

_STATE_FILE = "state.npz"


def _unit_rows(matrix: NDArray[np.floating]) -> NDArray[np.float32]:
    out = np.asarray(matrix, dtype=np.float32)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@ROUTERS.register("sw_ranking")
class SWRankingRouter(Router):
    def __init__(
        self,
        seed: int = 0,
        gamma: float = 10.0,
        normalize_by_max: bool = True,
        top_k: int | None = None,
        prior: float = 0.0,
        max_iter: int = 5000,
        tol: float = 1e-9,
        batch_size: int = 256,
        store_dtype: str = "float32",
    ) -> None:
        super().__init__(seed)
        if store_dtype not in {"float16", "float32"}:
            raise ValueError("store_dtype must be float16 or float32")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1 or None")
        self.gamma = gamma
        self.normalize_by_max = normalize_by_max
        self.top_k = top_k
        self.prior = prior
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.store_dtype = store_dtype
        self._embeddings: NDArray[np.floating] | None = None
        self._wins: NDArray[np.float32] | None = None

    # ------------------------------------------------------------------ learning
    def fit(
        self,
        battles: pd.DataFrame,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        super().fit(battles, embeddings, embedder)
        assert embeddings is not None
        if self.n_tiers < 2:
            raise ValueError("sw_ranking needs battles between at least two tiers")
        _, wins = battles_to_tensor(battles, self.n_tiers)
        played = wins.sum(axis=(1, 2)) > 0
        log.info(
            "sw_ranking: %d battles, %d prompts, %d with cross-tier games",
            len(battles),
            len(wins),
            int(played.sum()),
        )
        self._wins = wins[played].astype(np.float32)
        self._embeddings = _unit_rows(np.asarray(embeddings)[played]).astype(self.store_dtype)

    # ----------------------------------------------------------------- inference
    def _scores(self, prompts: Sequence[str]) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
        """Return ``(tier scores, highest similarity to a training prompt)`` per prompt."""
        if self._embeddings is None or self._embedder is None or self._wins is None:
            raise ValueError("sw_ranking router is not fitted")
        queries = _unit_rows(self._embedder.embed(prompts))
        train = self._embeddings.astype(np.float32, copy=False)
        scores = np.empty((len(prompts), self.n_tiers), dtype=np.float64)
        peak = np.empty(len(prompts), dtype=np.float32)
        for start in range(0, len(prompts), self.batch_size):
            stop = start + self.batch_size
            sims = queries[start:stop] @ train.T
            peak[start:stop] = sims.max(axis=1)
            weights = bt.similarity_weights(sims, self.gamma, self.normalize_by_max)
            weights = bt.top_k_weights(weights, sims, self.top_k)
            wins = bt.aggregate_prompt_wins(weights, self._wins)
            strength = bt.fit_bradley_terry_batch(wins, self.prior, self.max_iter, self.tol)
            scores[start:stop] = np.log(strength)
        return scores, peak

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if len(prompts) == 0:
            return np.empty((0, self.n_tiers), dtype=np.float64)
        return self._scores(prompts)[0]

    def explain(
        self, prompts: Sequence[str], strong_tier: int, weak_tier: int
    ) -> list[dict[str, Any]]:
        self.check_pair(strong_tier, weak_tier)
        if len(prompts) == 0:
            return []
        scores, peak = self._scores(prompts)
        p = self.pair_probability(scores, strong_tier, weak_tier)
        return [
            {"p_strong": float(prob), "max_similarity": float(sim)}
            for prob, sim in zip(p, peak, strict=True)
        ]

    # --------------------------------------------------------------- persistence
    def get_params(self) -> dict[str, Any]:
        return {
            **super().get_params(),
            "gamma": self.gamma,
            "normalize_by_max": self.normalize_by_max,
            "top_k": self.top_k,
            "prior": self.prior,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "batch_size": self.batch_size,
            "store_dtype": self.store_dtype,
        }

    def _save_state(self, path: Path) -> None:
        if self._embeddings is None or self._wins is None:
            raise ValueError("sw_ranking router is not fitted")
        np.savez(path / _STATE_FILE, embeddings=self._embeddings, wins=self._wins)

    def _load_state(self, path: Path) -> None:
        with np.load(path / _STATE_FILE) as state:
            self._embeddings = state["embeddings"]
            self._wins = state["wins"]
