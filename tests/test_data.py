"""Tests for llmrouter.data: schema, io, filters, split, contamination."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llmrouter.data.contamination import find_contaminated, max_similarity
from llmrouter.data.filters import filter_short_prompts
from llmrouter.data.io import load_battles, load_benchmark, load_correctness
from llmrouter.data.schema import (
    BATTLE_COLUMNS,
    validate_battles,
    validate_benchmark,
    validate_correctness,
)
from llmrouter.data.split import sample_prompt_ids, split_prompt_ids


def _battles() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "prompt": ["explain recursion in python", "hi", "write a haiku about rain"],
            "model_a": ["m1", "m1", "m2"],
            "model_b": ["m2", "m3", "m3"],
            "winner": ["model_a", "tie", "model_b"],
            "source": ["t", "t", "t"],
            "weight": [1, 1, 2],
        }
    )


# ------------------------------------------------------------------------ schema
def test_validate_battles_accepts_and_normalises() -> None:
    out = validate_battles(_battles())
    assert list(out.columns[:6]) == list(BATTLE_COLUMNS)
    assert out["weight"].dtype == np.float64


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("winner", "strong", "winner must be one of"),
        ("weight", 0, "weight must be finite"),
        ("model_b", "m1", "must differ"),
    ],
)
def test_validate_battles_rejects_bad_rows(column: str, value: object, message: str) -> None:
    battles = _battles()
    battles.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_battles(battles)


def test_validate_battles_requires_all_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        validate_battles(_battles().drop(columns=["source"]))


def test_validate_benchmark() -> None:
    bench = pd.DataFrame({"prompt": ["a"], "strong_score": [1], "weak_score": [0]})
    assert validate_benchmark(bench)["strong_score"].dtype == np.float64
    bench["weak_score"] = ["x"]
    with pytest.raises(ValueError, match="weak_score"):
        validate_benchmark(bench)


# ---------------------------------------------------------------------------- io
def test_load_battles_applies_source_weight_and_name(tmp_path: Path) -> None:
    parquet = tmp_path / "a.parquet"
    jsonl = tmp_path / "b.jsonl"
    _battles().to_parquet(parquet, index=False)
    _battles().drop(columns=["weight", "source"]).to_json(jsonl, orient="records", lines=True)
    out = load_battles([{"path": str(parquet), "weight": 3}, {"path": str(jsonl), "source": "vi"}])
    assert len(out) == 6
    assert out["weight"].tolist() == [3.0, 3.0, 6.0, 1.0, 1.0, 1.0]
    assert out["source"].tolist() == ["t"] * 3 + ["vi"] * 3


def test_load_battles_rejects_empty_sources() -> None:
    with pytest.raises(ValueError, match="empty"):
        load_battles([])


def test_load_benchmark_roundtrip(tmp_path: Path) -> None:
    bench = pd.DataFrame(
        {"prompt": ["a", "b"], "strong_score": [1.0, 0.0], "weak_score": [0.0, 0.0]}
    )
    path = tmp_path / "bench.parquet"
    bench.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(load_benchmark(path), bench)


def test_correctness_schema_and_loader(tmp_path: Path, correctness: pd.DataFrame) -> None:
    path = tmp_path / "c.parquet"
    correctness.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(load_correctness(path), validate_correctness(correctness))
    bad = correctness.head(3).assign(correct=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_correctness(bad)
    with pytest.raises(ValueError, match="duplicate"):
        validate_correctness(pd.concat([correctness.head(2), correctness.head(1)]))


# ----------------------------------------------------------------------- filters
def test_filter_drops_short_prompts() -> None:
    out = filter_short_prompts(_battles(), min_prompt_chars=16)
    assert out["prompt"].tolist() == ["explain recursion in python", "write a haiku about rain"]


# ------------------------------------------------------------------------- split
def test_split_is_by_question_sized_and_deterministic(correctness: pd.DataFrame) -> None:
    fractions = {"train": 0.8, "val": 0.1, "test": 0.1}
    splits = split_prompt_ids(correctness["prompt_id"], fractions, seed=3)
    assert set(splits) == set(correctness["prompt_id"])
    counts = pd.Series(splits).value_counts()
    assert counts.to_dict() == {"train": 192, "val": 24, "test": 24}
    assert split_prompt_ids(correctness["prompt_id"], fractions, seed=3) == splits
    assert split_prompt_ids(correctness["prompt_id"], fractions, seed=4) != splits


def test_split_rejects_bad_fractions(correctness: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        split_prompt_ids(correctness["prompt_id"], {"train": 0.8, "test": 0.1}, seed=0)
    with pytest.raises(ValueError, match="no split"):
        split_prompt_ids(correctness["prompt_id"], {}, seed=0)


def test_sample_keeps_category_shares(correctness: pd.DataFrame) -> None:
    chosen = sample_prompt_ids(correctness, 40, seed=0)
    assert len(chosen) == 40
    picked = correctness.loc[correctness["prompt_id"].isin(chosen)].drop_duplicates("prompt_id")
    assert picked["category"].value_counts().to_dict() == {
        "gpqa_main": 10,
        "gsm8k": 10,
        "mmlu_easy": 10,
        "mmlu_hard": 10,
    }
    assert sample_prompt_ids(correctness, 40, seed=0) == chosen
    assert len(sample_prompt_ids(correctness, 10_000, seed=0)) == 240


# ----------------------------------------------------------------- contamination
def test_contamination_flags_near_duplicates_only() -> None:
    train = np.array([[1.0, 0.0], [0.0, 1.0]])
    bench = np.array([[2.0, 0.01], [1.0, 1.0], [0.0, -3.0]])
    similarity = max_similarity(bench, train)
    assert similarity == pytest.approx([1.0, np.sqrt(0.5), 0.0], abs=1e-4)
    assert find_contaminated(bench, train, threshold=0.95).tolist() == [True, False, False]


def test_contamination_with_no_training_rows() -> None:
    assert not find_contaminated(np.ones((2, 3)), np.empty((0, 3))).any()


def test_prepare_data_keeps_ids_sharing_a_text_in_one_split(
    tmp_path: Path, correctness: pd.DataFrame
) -> None:
    from llmrouter.pipeline import prepare_data

    copy = correctness.assign(
        prompt_id="dup-" + correctness["prompt_id"].astype(str),
        prompt="  " + correctness["prompt"].str.upper() + " ",  # same text after normalising
    )
    path = tmp_path / "correctness.parquet"
    pd.concat([correctness, copy], ignore_index=True).to_parquet(path)
    data = prepare_data({"name": "t", "data": {"correctness_path": str(path), "n_tiers": 3}})
    split_of = data.table.drop_duplicates("prompt_id").set_index("prompt_id")["split"]
    originals = correctness["prompt_id"].astype(str).unique()
    assert (split_of[originals].to_numpy() == split_of["dup-" + originals].to_numpy()).all()
    assert set(split_of) == {"train", "val", "test"}


def _prepared(tmp_path: Path, table: pd.DataFrame, **data: object):  # type: ignore[no-untyped-def]
    from llmrouter.pipeline import prepare_data

    path = tmp_path / "correctness.parquet"
    table.to_parquet(path)
    config = {
        "name": "t",
        "data": {"correctness_path": str(path), "n_tiers": 3, **data},
        "eval": {"benchmark_groups": {"mmlu": "^mmlu_", "gsm8k": "^gsm8k$", "gpqa": "^gpqa_"}},
    }
    return prepare_data(config)


def test_split_group_patterns_keep_variants_together(
    tmp_path: Path, correctness: pd.DataFrame
) -> None:
    variant = correctness.assign(
        prompt_id="v-" + correctness["prompt_id"].astype(str),
        prompt=correctness["prompt"] + "\nChoices:\n(B) two\n(A) one",  # reshuffled choices
    )
    table = pd.concat([correctness.assign(prompt=correctness["prompt"] + "\nChoices:\n(A) one"),
                       variant], ignore_index=True)  # fmt: skip
    data = _prepared(tmp_path, table, split_group_patterns=[r"(?s)\n\s*Choices:.*$"])
    split_of = data.table.drop_duplicates("prompt_id").set_index("prompt_id")["split"]
    originals = correctness["prompt_id"].astype(str).unique()
    assert (split_of[originals].to_numpy() == split_of["v-" + originals].to_numpy()).all()


def test_holdout_groups_go_entirely_to_test(tmp_path: Path, correctness: pd.DataFrame) -> None:
    data = _prepared(tmp_path, correctness, holdout_groups=["gsm8k"])
    questions = data.table.drop_duplicates("prompt_id")
    held = questions["category"] == "gsm8k"
    assert (questions.loc[held, "split"] == "test").all()
    assert set(questions.loc[~held, "split"]) == {"train", "val", "test"}
    assert data.holdout_groups == ["gsm8k"]
    with pytest.raises(ValueError, match="match no question"):
        _prepared(tmp_path, correctness, holdout_groups=["nope"])


def test_holdout_models_are_left_out_of_tiers_and_assigned(
    tmp_path: Path, correctness: pd.DataFrame
) -> None:
    held = ["org/model-11", "org/model-00"]  # strongest and weakest synthetic models
    data = _prepared(tmp_path, correctness, holdout_models=held)
    assert not set(held) & set(data.tiers)
    assert data.assigned == {"org/model-11": 3, "org/model-00": 1}
    assert data.side("org/model-11").tier == 3
    with pytest.raises(ValueError, match="not in the data"):
        _prepared(tmp_path, correctness, holdout_models=["org/unknown"])


def test_correctness_round_trip_shares_prompt_strings(
    tmp_path: Path, correctness: pd.DataFrame
) -> None:
    from llmrouter.data.io import load_correctness

    path = tmp_path / "c.parquet"
    text = ["prompt_id", "prompt", "category", "model"]
    correctness.astype({c: "category" for c in text}).to_parquet(path)  # as convert_all writes
    loaded = load_correctness(path)
    assert all(loaded[c].dtype == object for c in text)
    rows = loaded.loc[loaded["prompt_id"] == loaded["prompt_id"].iloc[0], "prompt"]
    assert len(rows) > 1 and len({id(p) for p in rows}) == 1  # one shared str, not copies
    plain = tmp_path / "plain.parquet"
    correctness.to_parquet(plain)  # files written without categories load the same way
    pd.testing.assert_frame_equal(load_correctness(plain), loaded)
