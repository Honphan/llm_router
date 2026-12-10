"""Tests for raw-data conversion and download (data/sources/embedllm.py, prepare, download).

All rows are synthetic; no real dataset content and no network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from llmrouter.data.download import MANIFEST_FILE, download_files, expand_downloads
from llmrouter.data.prepare import convert_all
from llmrouter.data.schema import CORRECTNESS_COLUMNS
from llmrouter.data.sources.embedllm import (
    clean_model_name,
    convert_embedllm,
    extract_question,
    read_embedllm,
)
from synthetic import make_correctness, to_embedllm_raw

HEADER = "^Here are some example questions"
QUESTION = r"(?:^|\n)\s*Question\s*:"


def test_extract_question_keeps_only_the_last_question() -> None:
    prompt = (
        "Here are some example questions from experts. Answer the final question yourself.\n"
        "Question: What is 2+2?\nAnswer: 4\n\n"
        "Question: Which gas do plants absorb?\nAnswer: CO2\n\n"
        "Question: Who wrote Hamlet?\nAnswer:"
    )
    assert extract_question(prompt, HEADER, QUESTION) == "Who wrote Hamlet?\nAnswer:"
    assert extract_question("  plain question?  ", HEADER, QUESTION) == "plain question?"
    no_marker = "Here are some example questions but no marker"
    assert extract_question(no_marker, HEADER, QUESTION) == no_marker
    assert extract_question(prompt, None, None) == prompt.strip()


def test_configured_patterns_on_harness_shaped_prompts() -> None:
    """The patterns in configs/data/embedllm.yaml on hand-written prompts of each harness shape."""
    from llmrouter import config as cfg

    repo = Path(__file__).resolve().parents[1]
    loaded = cfg.load_config(repo / "configs" / "data" / "embedllm.yaml")
    table = loaded["data"]["prepare"]["tables"][0]
    patterns = (
        table["fewshot_header_pattern"],
        table["question_pattern"],
        table["strip_patterns"],
    )
    cases = {
        # solved few-shot examples, then the real question
        "Question: Tom has 3 pens and buys 2.\nAnswer: 3 + 2 = 5\n#### 5\n\n"
        "Question: Ann reads 4 books a week. How many in 3 weeks?\nAnswer:": (
            "Ann reads 4 books a week. How many in 3 weeks?"
        ),
        "Q: What colour is the sky?\nA: Blue.\n\nQ: Who painted the ceiling?\nA:": (
            "Who painted the ceiling?"
        ),
        "Here are some example questions from experts. Answer the final question yourself."
        "Question: Which particle is charged?\nChoices:\n(A) photon\n(B) electron\nAnswer:": (
            "Which particle is charged?\nChoices:\n(A) photon\n(B) electron"
        ),
        "What is the correct answer to this question:Which particle is charged?\nChoices:\n"
        "(A) electron\n(B) photon\nLet's think step by step: ": (
            "Which particle is charged?\nChoices:\n(A) electron\n(B) photon"
        ),
        "The following are multiple choice questions (with answers) about astronomy.\n"
        "Which planet is largest?\nA. Mars\nB. Jupiter\nAnswer:": (
            "Which planet is largest?\nA. Mars\nB. Jupiter"
        ),
        # a passage before the question is kept
        "Six cats sit on a mat.\nQuestion:How many cats are there?\nAnswer:": (
            "Six cats sit on a mat.\nQuestion:How many cats are there?"
        ),
    }
    for prompt, expected in cases.items():
        assert extract_question(prompt, *patterns) == expected


def test_strip_patterns_never_empty_a_prompt() -> None:
    assert extract_question("Answer:", None, None, [r"\s*Answer:\s*$"]) == "Answer:"
    assert extract_question("Hi there. Answer:", None, None, [r"\s*Answer:\s*$"]) == "Hi there."


def test_clean_model_name() -> None:
    assert clean_model_name("Qwen__Qwen1.5-7B-Chat") == "Qwen/Qwen1.5-7B-Chat"
    assert clean_model_name("plain") == "plain"


def test_convert_embedllm_rows_to_correctness() -> None:
    table = make_correctness(n_questions=8, n_models=3)
    raw = to_embedllm_raw(table)
    chunks = [raw.iloc[:10], raw.iloc[10:], raw.iloc[:5]]  # last chunk repeats rows
    out = convert_embedllm(chunks)
    assert list(out.columns) == list(CORRECTNESS_COLUMNS)
    assert len(out) == len(table)
    assert set(out["model"]) == set(table["model"])
    first = out.loc[out["prompt_id"] == "3"].iloc[0]
    expected = table.loc[table["prompt_id"] == "q0003"].iloc[0]
    assert (first["prompt"], first["category"]) == (expected["prompt"], expected["category"])
    assert out["correct"].sum() == table["correct"].sum()


def test_convert_embedllm_averages_repeated_evaluations() -> None:
    raw = to_embedllm_raw(make_correctness(n_questions=4, n_models=2))
    first = raw.iloc[[0]]
    flipped = first.assign(label=1 - first["label"])  # the same (question, model), other run
    out = convert_embedllm([raw, flipped, first])
    assert len(out) == len(raw)
    pid, model = str(first["prompt_id"].iloc[0]), clean_model_name(first["model_name"].iloc[0])
    value = out.loc[(out["prompt_id"] == pid) & (out["model"] == model), "correct"].item()
    original = float(first["label"].iloc[0])
    assert value == pytest.approx((2 * original + (1 - original)) / 3)


def test_convert_embedllm_rejects_ids_with_different_texts() -> None:
    raw = to_embedllm_raw(make_correctness(n_questions=4, n_models=2))
    other = raw.copy()
    other["prompt"] = other["prompt"] + " (another file, same ids)"
    with pytest.raises(ValueError, match="not global"):
        convert_embedllm([raw, other])


def test_read_embedllm_uses_lookup_files_when_columns_are_missing(tmp_path: Path) -> None:
    table = make_correctness(n_questions=6, n_models=2)
    raw = to_embedllm_raw(table)
    raw[["prompt_id", "model_id", "label"]].to_csv(tmp_path / "rows.csv", index=False)
    models = raw.drop_duplicates("model_id")[["model_id", "model_name"]]
    models.to_csv(tmp_path / "models.csv")  # with the unnamed index column, like the real file
    raw.drop_duplicates("prompt_id")[["prompt_id", "prompt", "category"]].to_csv(
        tmp_path / "questions.csv", index=False
    )
    spec = {"files": ["rows.csv"], "model_file": "models.csv", "question_file": "questions.csv"}
    out = read_embedllm(tmp_path, spec)
    assert len(out) == len(table) and set(out["model"]) == set(table["model"])
    with pytest.raises(ValueError, match="model_file"):
        read_embedllm(tmp_path, {"files": ["rows.csv"]})


def test_expand_downloads_both_forms() -> None:
    pairs = expand_downloads(
        [
            {"url": "http://x/a.csv", "path": "one/a.csv"},
            {"base_url": "http://y/dir/", "dir": "two", "files": ["b.csv", "c.csv"]},
        ]
    )
    assert pairs == [
        ("http://x/a.csv", "one/a.csv"),
        ("http://y/dir/b.csv", "two/b.csv"),
        ("http://y/dir/c.csv", "two/c.csv"),
    ]


def test_download_and_convert_from_local_files(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    raw = to_embedllm_raw(make_correctness(n_questions=10, n_models=3))
    raw.iloc[:20].to_csv(remote / "train.csv", index=False)
    raw.iloc[20:].to_csv(remote / "test.csv", index=False)

    raw_dir = tmp_path / "raw"
    specs = [{"base_url": remote.as_uri(), "dir": "embedllm", "files": ["train.csv", "test.csv"]}]
    assert download_files(specs, raw_dir)["downloaded"] == 2
    manifest = json.loads((raw_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert set(manifest) == {"embedllm/train.csv", "embedllm/test.csv"}
    again = download_files(specs, raw_dir)  # raw files are never fetched twice
    assert (again["downloaded"], again["already_present"]) == (0, 2)

    output = tmp_path / "processed" / "c.parquet"
    prepare = {
        "tables": [
            {
                "kind": "embedllm",
                "files": ["embedllm/train.csv", "embedllm/test.csv"],
                "output": str(output),
                "chunk_rows": 7,
            }
        ]
    }
    written = convert_all(prepare, raw_dir)
    assert written == [
        {"kind": "embedllm", "output": str(output), "rows": 40, "questions": 10, "models": 4}
    ]
    assert len(pd.read_parquet(output)) == 40
    with pytest.raises(ValueError, match="unknown data kind"):
        convert_all({"tables": [{"kind": "nope", "output": "x"}]}, raw_dir)
