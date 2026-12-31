"""Pure math for the matrix factorization router: a bilinear score per (question, tier).

``theta_t(x) = out . (v_t / |v_t| * (proj @ x + bias))`` where ``v_t`` is a learned vector for
tier ``t`` and ``*`` is element-wise. The loss is the weighted logistic loss of every
tier-vs-tier outcome, ``sum wins[p,i,j] * softplus(-(theta_i - theta_j)) / sum wins``,
minimised with Adam on mini-batches of questions.

For a fixed set of tiers the score is linear in ``x`` (see ``collapse``), so with
``dim >= n_tiers`` the factorization can represent any linear score per tier; what differs from
a plain linear model is the regularisation and the optimiser.

Only ``fit_bilinear`` needs PyTorch, and it is imported there: scoring is plain numpy.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BilinearParams:
    """Learned parameters; ``dim`` is the latent size, ``d`` the embedding size."""

    proj: NDArray[np.float32]  # (dim, d), W1^T in the paper
    bias: NDArray[np.float32]  # (dim,), b
    tiers: NDArray[np.float32]  # (n_tiers, dim), v_t before normalisation
    out: NDArray[np.float32]  # (dim,), w2


def collapse(params: BilinearParams) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The equivalent linear model ``(weights (d, n_tiers), bias (n_tiers,))``."""
    tiers = np.asarray(params.tiers, dtype=np.float64)
    unit = tiers / np.maximum(np.linalg.norm(tiers, axis=1, keepdims=True), 1e-12)
    mixed = unit * np.asarray(params.out, dtype=np.float64)  # (n_tiers, dim)
    weights = np.asarray(params.proj, dtype=np.float64).T @ mixed.T
    return weights, mixed @ np.asarray(params.bias, dtype=np.float64)


def tier_logits(features: NDArray[np.floating], params: BilinearParams) -> NDArray[np.float64]:
    """``theta`` for every row of ``features`` and every tier, shape ``(n, n_tiers)``."""
    weights, bias = collapse(params)
    return np.asarray(features, dtype=np.float64) @ weights + bias


@contextmanager
def _flush_subnormals() -> Iterator[None]:
    """Round subnormal floats to zero while training, then restore the previous CPU mode.

    Weight decay shrinks unused factors into the subnormal range (below 1e-38), where every CPU
    operation is tens of times slower. Such values are too small to change a score.
    """
    import torch

    was_flushing = bool((torch.tensor([1e-40]) * 1.0 == 0).item())  # torch has no getter
    torch.set_flush_denormal(True)
    try:
        yield
    finally:
        torch.set_flush_denormal(was_flushing)


def fit_bilinear(
    features: NDArray[np.floating],
    wins: NDArray[np.floating],
    dim: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    batch_size: int = 64,
    epochs: int = 10,
    noise_std: float = 0.0,
    seed: int = 0,
) -> tuple[BilinearParams, list[float]]:
    """Fit the factors; returns them with the mean training loss of each epoch.

    ``wins[p, i, j]`` is the weighted number of wins of tier ``i + 1`` over tier ``j + 1`` on
    question ``p``. ``noise_std`` adds Gaussian noise to the features at training time only.
    The global PyTorch random state and floating-point mode are left untouched.
    """
    x_np = np.asarray(features, dtype=np.float32)
    wins_np = np.asarray(wins, dtype=np.float32)
    if x_np.shape[0] != wins_np.shape[0]:
        raise ValueError("features and wins must have the same number of rows")
    if dim < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("dim, batch_size and epochs must be >= 1")
    if lr <= 0 or weight_decay < 0 or noise_std < 0:
        raise ValueError("lr must be > 0, weight_decay and noise_std >= 0")
    if wins_np.sum() <= 0:
        raise ValueError("no tier games to learn from")
    try:
        import torch
        from torch.nn import functional
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ValueError(
            'fitting matrix_factorization needs PyTorch: uv pip install -e ".[mf]"'
        ) from error

    n, text_dim = x_np.shape
    x = torch.from_numpy(x_np)
    games = torch.from_numpy(wins_np)
    history: list[float] = []
    with _flush_subnormals(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)  # CPU only: CUDA state untouched
        # Same layers and default initialisation as the RouteLLM code, plus the paper's bias b.
        text_proj = torch.nn.Linear(text_dim, dim)
        tier_table = torch.nn.Embedding(wins_np.shape[1], dim)
        classifier = torch.nn.Linear(dim, 1, bias=False)
        parameters = [
            *text_proj.parameters(),
            *tier_table.parameters(),
            *classifier.parameters(),
        ]
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            loss_sum = weight_sum = 0.0
            for rows in torch.randperm(n).split(batch_size):
                batch_games = games[rows]
                weight = batch_games.sum()
                if weight <= 0:
                    continue
                batch = x[rows]
                if noise_std > 0:
                    batch = batch + torch.randn_like(batch) * noise_std
                unit = functional.normalize(tier_table.weight, dim=1)
                theta = (text_proj(batch) * classifier.weight) @ unit.T
                diff = theta[:, :, None] - theta[:, None, :]
                loss = (batch_games * functional.softplus(-diff)).sum() / weight
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * float(weight)
                weight_sum += float(weight)
            history.append(loss_sum / weight_sum)

    def numpy(tensor: torch.Tensor) -> NDArray[np.float32]:
        return tensor.detach().numpy().astype(np.float32, copy=True)

    params = BilinearParams(
        proj=numpy(text_proj.weight),
        bias=numpy(text_proj.bias),
        tiers=numpy(tier_table.weight),
        out=numpy(classifier.weight[0]),
    )
    if not all(np.isfinite(a).all() for a in (params.proj, params.bias, params.tiers, params.out)):
        raise ValueError("matrix factorization diverged; lower lr")
    return params, history
