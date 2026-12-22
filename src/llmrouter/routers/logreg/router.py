"""Linear baseline router: logistic regression on the embedding, per tier.

``theta_t(q) = e(q) . w_t + b_t`` is learned from the tier battles of the training prompts
(``linear_bt.py``), so ``P(strong) = sigmoid(theta_s - theta_w)`` is a logistic regression on
the embedding for every tier pair at once. This is the "logistic regression on embeddings"
baseline of the design document; SW Ranking and MF must beat it on the val/test sets.

Difference from a plain per-pair logistic regression: one model is fit for all pairs, so the
pair can still be chosen at inference time like for the other routers.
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
from llmrouter.routers.logreg import linear_bt

log = logging.getLogger(__name__)

_STATE_FILE = "state.npz"


@ROUTERS.register("logreg")
class LogRegRouter(Router):
    def __init__(self, seed: int = 0, l2: float = 1e-3, max_iter: int = 500) -> None:
        super().__init__(seed)
        self.l2 = l2
        self.max_iter = max_iter
        self._weights: NDArray[np.float64] | None = None
        self._bias: NDArray[np.float64] | None = None

    def fit(
        self,
        battles: pd.DataFrame,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        super().fit(battles, embeddings, embedder)
        assert embeddings is not None
        if self.n_tiers < 2:
            raise ValueError("logreg needs battles between at least two tiers")
        _, wins = battles_to_tensor(battles, self.n_tiers)
        self._weights, self._bias = linear_bt.fit_linear_bt(
            np.asarray(embeddings, dtype=np.float64), wins, self.l2, self.max_iter
        )
        log.info("logreg: fit on %d prompts, %d tiers", len(wins), self.n_tiers)

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if self._weights is None or self._bias is None or self._embedder is None:
            raise ValueError("logreg router is not fitted")
        if len(prompts) == 0:
            return np.empty((0, self.n_tiers), dtype=np.float64)
        return linear_bt.tier_logits(self._embedder.embed(prompts), self._weights, self._bias)

    def get_params(self) -> dict[str, Any]:
        return {**super().get_params(), "l2": self.l2, "max_iter": self.max_iter}

    def _save_state(self, path: Path) -> None:
        if self._weights is None or self._bias is None:
            raise ValueError("logreg router is not fitted")
        np.savez(path / _STATE_FILE, weights=self._weights, bias=self._bias)

    def _load_state(self, path: Path) -> None:
        with np.load(path / _STATE_FILE) as state:
            self._weights = state["weights"]
            self._bias = state["bias"]
