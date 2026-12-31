"""Matrix factorization (MF) router (RouteLLM section 4.2, eq. 11-12), over tiers.

Every tier has a learned vector ``v_t`` and the question embedding is projected into the same
space; ``theta_t(q) = w2 . (v_t * (W1^T e(q) + b))`` and ``P = sigmoid(theta_s - theta_w)``.

Differences from the paper / reference code:

* The factorized entities are the tiers, not the models: the router never sees model names and
  one fit serves every (strong, weak) pair. With so few entities the factorization does not
  constrain the score: for a fixed pair it is a logistic regression on the embedding.
* A mini-batch is ``batch_size`` questions with all their tier pairs, not single battles.
* Ties count as half a win for each side (``data.tie_policy``); the reference drops them.
* The bias ``b`` follows the paper (the reference code has none); normalising ``v_t`` follows
  the reference code (the paper does not mention it).
* Defaults follow the paper: 10 epochs, no input noise. The reference script uses 100 epochs
  and noise 0.1 on the embeddings; both are parameters here.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from llmrouter.data.tiers import battles_to_tensor
from llmrouter.embeddings.base import Embedder
from llmrouter.registry import ROUTERS
from llmrouter.routers.base import Router
from llmrouter.routers.matrix_factorization import bilinear

log = logging.getLogger(__name__)

_STATE_FILE = "state.npz"


@ROUTERS.register("matrix_factorization")
class MatrixFactorizationRouter(Router):
    """``init_seed`` (default: ``seed``) drives initialisation, batch order and noise only.

    The experiment-level ``seed`` also decides the data split, so use ``init_seed`` to measure
    how much the result depends on the random start.
    """

    def __init__(
        self,
        seed: int = 0,
        dim: int = 128,
        lr: float = 3e-4,
        weight_decay: float = 1e-5,
        batch_size: int = 64,
        epochs: int = 10,
        noise_std: float = 0.0,
        init_seed: int | None = None,
    ) -> None:
        super().__init__(seed)
        self.dim = dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.noise_std = noise_std
        self.init_seed = init_seed
        self._params: bilinear.BilinearParams | None = None

    def fit(
        self,
        battles: pd.DataFrame,
        embeddings: NDArray[np.floating] | None,
        embedder: Embedder | None,
    ) -> None:
        super().fit(battles, embeddings, embedder)
        assert embeddings is not None
        if self.n_tiers < 2:
            raise ValueError("matrix_factorization needs battles between at least two tiers")
        _, wins = battles_to_tensor(battles, self.n_tiers)
        played = wins.sum(axis=(1, 2)) > 0
        self._params, history = bilinear.fit_bilinear(
            np.asarray(embeddings)[played],
            wins[played],
            dim=self.dim,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            epochs=self.epochs,
            noise_std=self.noise_std,
            seed=self.seed if self.init_seed is None else self.init_seed,
        )
        log.info(
            "matrix_factorization: %d prompts, %d tiers, training loss %.4f -> %.4f (%d epochs)",
            int(played.sum()),
            self.n_tiers,
            history[0],
            history[-1],
            len(history),
        )

    def tier_scores(self, prompts: Sequence[str]) -> NDArray[np.float64]:
        if self._params is None or self._embedder is None:
            raise ValueError("matrix_factorization router is not fitted")
        if len(prompts) == 0:
            return np.empty((0, self.n_tiers), dtype=np.float64)
        return bilinear.tier_logits(self._embedder.embed(prompts), self._params)

    def get_params(self) -> dict[str, Any]:
        return {
            **super().get_params(),
            "dim": self.dim,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "noise_std": self.noise_std,
            "init_seed": self.init_seed,
        }

    def _save_state(self, path: Path) -> None:
        if self._params is None:
            raise ValueError("matrix_factorization router is not fitted")
        np.savez(path / _STATE_FILE, **asdict(self._params))

    def _load_state(self, path: Path) -> None:
        with np.load(path / _STATE_FILE) as state:
            self._params = bilinear.BilinearParams(**{name: state[name] for name in state.files})
