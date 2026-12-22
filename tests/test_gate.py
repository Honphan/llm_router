"""Tests for the math gate (gate/): tau selection, logreg gate, keyword baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llmrouter.embeddings.providers import HashingEmbedder
from llmrouter.evaluation.gate_metrics import gate_metrics
from llmrouter.gate import MathGate, threshold_for_precision
from llmrouter.registry import GATES


def test_threshold_for_precision_by_hand() -> None:
    # Sorted by score: 0.9 (math), 0.8 (math), 0.7 (chat), 0.6 (math), 0.2 (chat)
    p = [0.9, 0.2, 0.8, 0.6, 0.7]
    y = [1, 0, 1, 1, 0]
    # tau=0.6 -> precision 3/4; tau=0.7 -> 2/3; tau=0.8 -> 1.0
    assert threshold_for_precision(p, y, 0.75) == 0.6
    assert threshold_for_precision(p, y, 0.9) == 0.8
    assert threshold_for_precision(p, y, 0.5) == 0.2  # 3/5 already reaches 0.5
    # Unreachable target: best precision wins (1.0 at tau 0.8).
    assert threshold_for_precision([0.5, 0.5], [1, 0], 0.9) == 0.5
    with pytest.raises(ValueError, match="maths example"):
        threshold_for_precision([0.1], [0], 0.9)
    with pytest.raises(ValueError, match="target_precision"):
        threshold_for_precision([0.1], [1], 0.0)


def test_gate_metrics_by_hand() -> None:
    result = gate_metrics([0.9, 0.2, 0.8, 0.6, 0.7], [1, 0, 1, 1, 0], tau=0.7)
    assert (result["true_positive"], result["false_positive"], result["false_negative"]) == (
        2, 1, 1
    )  # fmt: skip
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["math_rate"] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="same shape"):
        gate_metrics([0.1], [1, 0], 0.5)


def _questions(correctness: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    questions = correctness.drop_duplicates("prompt_id")
    return questions["prompt"].tolist(), (questions["category"] == "gsm8k").to_numpy()


def test_logreg_gate_separates_maths_and_roundtrips(
    tmp_path: Path, correctness: pd.DataFrame, embedder: HashingEmbedder
) -> None:
    prompts, labels = _questions(correctness)
    train, test = slice(0, 160), slice(160, None)
    gate = GATES.create("logreg", c=10.0)
    gate.fit(prompts[train], labels[train], embedder.embed(prompts[train]), embedder)
    p = gate.math_probability(prompts[test])
    assert p.shape == (80,) and np.all((p >= 0) & (p <= 1))
    tau = threshold_for_precision(p, labels[test], 0.95)
    metrics = gate_metrics(p, labels[test], tau)
    assert metrics["precision"] >= 0.95 and metrics["recall"] > 0.8
    assert gate.is_math(prompts[test], tau).tolist() == (p >= tau).tolist()

    gate.save(tmp_path / "gate")
    loaded = MathGate.load(tmp_path / "gate", embedder)
    assert np.allclose(loaded.math_probability(prompts[test]), p)
    with pytest.raises(ValueError, match="fit with embedder"):
        MathGate.load(tmp_path / "gate", HashingEmbedder(dim=128))


def test_logreg_gate_rejects_bad_input(embedder: HashingEmbedder) -> None:
    gate = GATES.create("logreg")
    with pytest.raises(ValueError, match="both maths and non-maths"):
        gate.fit(["a b c", "d e f"], [1, 1], embedder.embed(["a b c", "d e f"]), embedder)
    with pytest.raises(ValueError, match="same length"):
        gate.fit(["a"], [1, 0], None, None)
    with pytest.raises(ValueError, match="needs embeddings"):
        gate.fit(["a"], [1], None, None)
    with pytest.raises(ValueError, match="not fitted"):
        gate.math_probability(["x"])


def test_keyword_gate(tmp_path: Path) -> None:
    gate = GATES.create("keyword", patterns=[r"\d+\s*[+*/-]\s*\d+", r"\bsolve\b"], saturation=2)
    p = gate.math_probability(["solve 3 + 4", "solve this riddle", "hello there"])
    assert p.tolist() == [1.0, 0.5, 0.0]
    gate.save(tmp_path / "gate")
    loaded = MathGate.load(tmp_path / "gate")
    assert loaded.math_probability(["solve 3 + 4"]).tolist() == [1.0]
    with pytest.raises(ValueError, match="no patterns"):
        GATES.create("keyword").math_probability(["x"])
