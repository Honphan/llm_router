"""Pure math for similarity-weighted ranking: weights, per-query tier wins, Bradley-Terry.

Everything works on a batch of queries at once. No file or network access here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_MIN_STRENGTH = 1e-12


def similarity_weights(
    similarities: NDArray[np.floating], gamma: float = 10.0, normalize_by_max: bool = True
) -> NDArray[np.float32]:
    """Battle weights for each query, shape ``(n_queries, n_battles)``.

    ``omega = gamma ** (1 + s')`` (paper eq. 9) with ``s' = s / max_j s_j`` per query when
    ``normalize_by_max`` (what the reference code does), else ``s' = s``.
    """
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    sims = np.asarray(similarities, dtype=np.float32)
    if normalize_by_max and sims.shape[1] > 0:
        peak = sims.max(axis=1, keepdims=True)
        sims = sims / np.where(peak > 1e-6, peak, 1.0)
    return np.exp(np.float32(np.log(gamma)) * (1.0 + sims))


def top_k_weights(
    weights: NDArray[np.floating], similarities: NDArray[np.floating], top_k: int | None
) -> NDArray[np.floating]:
    """Zero every weight outside the ``top_k`` most similar training prompts of each query.

    ``None`` (or ``top_k`` >= number of prompts) keeps all weights, as in the paper.
    """
    if top_k is None or top_k >= weights.shape[1]:
        return weights
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    cutoff = np.partition(similarities, -top_k, axis=1)[:, -top_k][:, None]
    return np.where(similarities >= cutoff, weights, 0.0).astype(weights.dtype)


def aggregate_prompt_wins(
    weights: NDArray[np.floating], prompt_wins: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Weighted win matrices per query, shape ``(n_queries, n_tiers, n_tiers)``.

    ``weights`` is ``(n_queries, n_prompts)``; ``prompt_wins[p, t, u]`` is the (fractional)
    number of wins of tier ``t`` over tier ``u`` on training prompt ``p``.
    ``out[q] = sum_p weights[q, p] * prompt_wins[p]``.
    """
    n_prompts, n_tiers, _ = prompt_wins.shape
    flat = np.asarray(prompt_wins, dtype=np.float64).reshape(n_prompts, n_tiers * n_tiers)
    out = np.asarray(weights, dtype=np.float64) @ flat
    return out.reshape(-1, n_tiers, n_tiers)


def fit_bradley_terry_batch(
    wins: NDArray[np.floating],
    prior: float = 0.0,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> NDArray[np.float64]:
    """Bradley-Terry strengths for a batch of win matrices, shape ``(n_queries, n_tiers)``.

    Maximum-likelihood fit with the MM algorithm (Hunter, 2004); ties must already be
    split as half a win each. This is the same optimum as the reference implementation's
    unpenalised logistic regression on +/-1 indicator rows. ``prior`` adds that many wins
    and losses against a virtual player of strength 1 (0 = pure MLE, like the paper).
    Tiers without games keep strength 1. Stops when no log-strength moves by more than
    ``tol``.
    """
    wins = np.asarray(wins, dtype=np.float64)
    games = wins + np.swapaxes(wins, 1, 2)
    total_wins = wins.sum(axis=2) + prior
    played = games.sum(axis=2) > 0
    strength = np.ones(wins.shape[:2], dtype=np.float64)
    for _ in range(max_iter):
        pair_sum = strength[:, :, None] + strength[:, None, :]
        denominator = (games / pair_sum).sum(axis=2) + 2.0 * prior / (strength + 1.0)
        updated = np.where(played, total_wins / np.maximum(denominator, 1e-300), 1.0)
        updated = np.maximum(updated, _MIN_STRENGTH)
        if prior == 0.0:
            # Without a prior the scale is free: pin the geometric mean of played tiers to 1.
            log_mean = (np.log(updated) * played).sum(axis=1) / np.maximum(played.sum(axis=1), 1)
            updated = np.where(played, updated / np.exp(log_mean)[:, None], 1.0)
        change = np.max(np.abs(np.log(updated) - np.log(strength)))
        strength = updated
        if change < tol:
            break
    return strength
