"""Pure math for the linear Bradley-Terry baseline: ``theta_t(x) = x . w_t + b_t``.

The loss is the weighted logistic loss of every tier-vs-tier outcome,
``sum_{p,i,j} wins[p,i,j] * softplus(-(theta_i(x_p) - theta_j(x_p))) / total + l2/2 * ||W||^2``,
minimised with L-BFGS. For two tiers it is exactly an L2 logistic regression on the
embedding predicting "the higher tier wins" (see the tests).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize


def _softplus(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.logaddexp(0.0, x)


def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.exp(-np.logaddexp(0.0, -x))


def tier_logits(
    features: NDArray[np.floating], weights: NDArray[np.floating], bias: NDArray[np.floating]
) -> NDArray[np.float64]:
    """``theta = features @ weights + bias``, shape ``(n, n_tiers)``."""
    return np.asarray(features, dtype=np.float64) @ weights + bias


def loss_and_grad(
    features: NDArray[np.float64],
    wins: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: NDArray[np.float64],
    l2: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Objective and its gradients with respect to ``weights`` and ``bias``."""
    total = float(wins.sum())
    if total <= 0:
        raise ValueError("no tier games to learn from")
    theta = tier_logits(features, weights, bias)
    diff = theta[:, :, None] - theta[:, None, :]  # diff[p, i, j] = theta_i - theta_j
    loss = float((wins * _softplus(-diff)).sum()) / total + 0.5 * l2 * float((weights**2).sum())
    pull = wins * _sigmoid(-diff)  # d loss / d diff[p, i, j] = -pull
    grad_theta = (pull.sum(axis=1) - pull.sum(axis=2)) / total
    grad_weights = features.T @ grad_theta + l2 * weights
    grad_bias = grad_theta.sum(axis=0)
    return loss, grad_weights, grad_bias


def fit_linear_bt(
    features: NDArray[np.floating],
    wins: NDArray[np.floating],
    l2: float = 1e-3,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit ``(weights (d, n_tiers), bias (n_tiers,))`` from features and per-row win matrices.

    The scores are only defined up to a shared shift, so the returned bias has mean zero.
    """
    x = np.asarray(features, dtype=np.float64)
    w = np.asarray(wins, dtype=np.float64)
    if x.shape[0] != w.shape[0]:
        raise ValueError("features and wins must have the same number of rows")
    if l2 < 0:
        raise ValueError("l2 must be >= 0")
    dim, n_tiers = x.shape[1], w.shape[1]

    def objective(flat: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        weights = flat[: dim * n_tiers].reshape(dim, n_tiers)
        bias = flat[dim * n_tiers :]
        loss, g_weights, g_bias = loss_and_grad(x, w, weights, bias, l2)
        return loss, np.concatenate([g_weights.ravel(), g_bias])

    start = np.zeros(dim * n_tiers + n_tiers)
    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": tol, "gtol": tol},
    )
    weights = result.x[: dim * n_tiers].reshape(dim, n_tiers)
    bias = result.x[dim * n_tiers :]
    return weights, bias - bias.mean()
