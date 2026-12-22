"""Tests for library/profiles.py: matching endpoint names to training-data tiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmrouter.library.profiles import TierTable, major_version, normalise, parameter_size

TIERS = {
    "meta-llama/Meta-Llama-3-8B-Instruct": 3,
    "meta-llama/Meta-Llama-3-70B-Instruct": 5,
    "meta-llama/Llama-2-70b-chat-hf": 4,
    "mistralai/Mistral-7B-Instruct-v0.2": 2,
    "Qwen/Qwen1.5-7B-Chat": 2,
}


@pytest.fixture
def table() -> TierTable:
    return TierTable(TIERS, n_tiers=5)


@pytest.mark.parametrize(
    ("name", "size", "version"),
    [
        ("llama3.1:8b", "8", "3"),
        ("meta-llama/Meta-Llama-3-70B-Instruct", "70", "3"),
        ("Mixtral_11Bx2_MoE_19B", "19", "11"),
        ("qwen2.5:0.5b", "0.5", "2"),
        ("gpt-4o", None, "4"),
    ],
)
def test_size_and_version(name: str, size: str | None, version: str | None) -> None:
    assert parameter_size(name) == size
    assert major_version(name) == version


def test_normalise_drops_org_noise_and_punctuation() -> None:
    assert normalise("meta-llama/Meta-Llama-3-8B-Instruct") == "metallama38b"
    assert normalise("Llama-2-70b-chat-hf") == "llama270b"


def test_exact_match(table: TierTable) -> None:
    matches = table.lookup("Meta-Llama-3-70B-Instruct")
    assert [(m.name, m.tier, m.exact) for m in matches] == [
        ("meta-llama/Meta-Llama-3-70B-Instruct", 5, True)
    ]


def test_approximate_match_respects_size_and_version(table: TierTable) -> None:
    # llama3.1:8b -> only 8B candidates; never the 70B models.
    assert [m.name for m in table.lookup("llama3.1:8b")] == ["meta-llama/Meta-Llama-3-8B-Instruct"]
    # llama3:70b -> Llama 3 70B ranked above Llama 2 70B (version penalty).
    ranked = [m.name for m in table.lookup("llama3:70b", cutoff=0.0)]
    assert ranked[0] == "meta-llama/Meta-Llama-3-70B-Instruct"
    assert ranked.index("meta-llama/Llama-2-70b-chat-hf") > 0
    assert all(not m.exact for m in table.lookup("llama3:70b"))


def test_unknown_or_empty_names(table: TierTable) -> None:
    assert table.lookup("gemma2:9b") == []
    assert table.lookup("  ") == []


def test_suggest_names(table: TierTable) -> None:
    assert table.suggest_names("llama 70b") == [
        "meta-llama/Llama-2-70b-chat-hf",
        "meta-llama/Meta-Llama-3-70B-Instruct",
    ]
    assert table.suggest_names("") == []


def test_from_experiment(tmp_path: Path) -> None:
    (tmp_path / "tiers.json").write_text(
        json.dumps({"n_tiers": 5, "tiers": TIERS}), encoding="utf-8"
    )
    table = TierTable.from_experiment(tmp_path)
    assert len(table) == len(TIERS) and table.n_tiers == 5
    empty = TierTable.from_experiment(tmp_path / "missing")
    assert len(empty) == 0 and empty.lookup("llama3:8b") == []
