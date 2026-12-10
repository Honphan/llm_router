"""Synthetic correctness data in the EmbedLLM format, for tests only (offline, seconds).

Questions come from four categories whose words a hashing embedder can tell apart. Easy
questions are answered by almost every model, hard ones mostly by the strong models, so the
tier battles carry a real easy/hard signal. One maths specialist is included so the
``exclude_models`` rule has something to exclude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORY_WORDS: dict[str, list[str]] = {
    "mmlu_easy": ["capital", "colour", "animal", "weather", "friend", "coffee", "holiday", "river"],
    "mmlu_hard": ["theorem", "eigenvalue", "lemma", "topology", "manifold", "quantum", "entropy"],
    "gsm8k": ["apples", "dollars", "minutes", "total", "each", "bought", "left", "sum"],
    "gpqa_main": ["enzyme", "catalyst", "isotope", "receptor", "genome", "photon", "orbital"],
}
DIFFICULTY: dict[str, float] = {"mmlu_easy": -2.0, "mmlu_hard": 1.2, "gsm8k": 0.4, "gpqa_main": 1.6}
SPECIALIST = "acme/math-specialist-7b"


def model_abilities(n_models: int = 12) -> dict[str, float]:
    """General models ``org/model-XX`` with evenly spread abilities, plus the specialist."""
    abilities = {
        f"org/model-{i:02d}": float(a) for i, a in enumerate(np.linspace(-2, 2.5, n_models))
    }
    abilities[SPECIALIST] = 0.0
    return abilities


def make_correctness(n_questions: int = 240, seed: int = 0, n_models: int = 12) -> pd.DataFrame:
    """Correctness table ``prompt_id, prompt, category, model, correct``."""
    rng = np.random.default_rng(seed)
    categories = list(CATEGORY_WORDS)
    abilities = model_abilities(n_models)
    rows = []
    for q in range(n_questions):
        category = categories[q % len(categories)]
        words = rng.choice(CATEGORY_WORDS[category], size=5)
        prompt = f"{' '.join(words)} question number {q}"
        difficulty = DIFFICULTY[category] + rng.normal(0, 0.3)
        for model, ability in abilities.items():
            skill = ability + (2.5 if model == SPECIALIST and category == "gsm8k" else 0.0)
            p_correct = 1.0 / (1.0 + np.exp(-2.0 * (skill - difficulty)))
            rows.append((f"q{q:04d}", prompt, category, model, float(rng.random() < p_correct)))
    return pd.DataFrame(rows, columns=["prompt_id", "prompt", "category", "model", "correct"])


def to_embedllm_raw(table: pd.DataFrame) -> pd.DataFrame:
    """The same data in EmbedLLM's raw CSV layout (one row per question and model)."""
    models = sorted(table["model"].unique())
    categories = sorted(table["category"].unique())
    return pd.DataFrame(
        {
            "prompt_id": table["prompt_id"].str[1:].astype(int),
            "model_id": table["model"].map({m: i for i, m in enumerate(models)}),
            "category_id": table["category"].map({c: i for i, c in enumerate(categories)}),
            "label": table["correct"].astype(int),
            "prompt": table["prompt"],
            "model_name": table["model"].str.replace("/", "__", regex=False),
            "category": table["category"],
        }
    )
