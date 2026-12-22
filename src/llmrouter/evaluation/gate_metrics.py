"""Quality of the math gate at a threshold: precision, recall, F1, share sent to Math."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def gate_metrics(p_math: ArrayLike, labels: ArrayLike, tau: float) -> dict[str, Any]:
    """Confusion-based metrics of ``p_math >= tau`` against ``labels`` (1 = maths)."""
    scores = np.asarray(p_math, dtype=np.float64)
    truth = np.asarray(labels).astype(bool)
    if scores.shape != truth.shape:
        raise ValueError("p_math and labels must have the same shape")
    predicted = scores >= tau
    tp = int(np.sum(predicted & truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tau": float(tau),
        "n": int(scores.size),
        "n_math": int(truth.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "math_rate": float(predicted.mean()) if scores.size else 0.0,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
    }
