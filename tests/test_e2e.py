"""End-to-end run of the CLI (cli.py + pipeline.py) on synthetic EmbedLLM-format data, offline.

The config includes the real ``configs/data/embedllm.yaml`` and only overrides paths, the
evaluated pairs and the maths categories, so the shipped config is exercised too.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from llmrouter.cli import main
from llmrouter.config import load_config
from llmrouter.pipeline import prepare_data
from synthetic import make_correctness, to_embedllm_raw

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("e2e")
    remote = root / "remote"
    remote.mkdir()
    raw = to_embedllm_raw(make_correctness(n_questions=400, seed=3))
    half = len(raw) // 2
    raw.iloc[:half].to_csv(remote / "train.csv", index=False)
    raw.iloc[half:].to_csv(remote / "test.csv", index=False)

    base = {
        "include": [
            str(REPO / "configs" / "embeddings" / "hashing.yaml"),
            str(REPO / "configs" / "data" / "embedllm.yaml"),
        ],
        "seed": 0,
        "output_dir": str(root / "experiments"),
        "embedder": {"cache_dir": str(root / "cache")},
        "data": {
            "correctness_path": str(root / "processed" / "correctness.parquet"),
            "splits": {"train": 0.6, "val": 0.2, "test": 0.2},
            "prepare": {
                "raw_dir": str(root / "raw"),
                "downloads": [
                    {
                        "base_url": remote.as_uri(),
                        "dir": "embedllm",
                        "files": ["train.csv", "test.csv"],
                    }
                ],  # fmt: skip
                "tables": [
                    {
                        "kind": "embedllm",
                        "files": ["embedllm/train.csv", "embedllm/test.csv"],
                        "output": str(root / "processed" / "correctness.parquet"),
                    }
                ],
            },
        },
        "gate": {"math_categories": ["gsm8k"]},
        "eval": {
            "pairs": [
                {"name": "t5_t2", "strong": "tier:5", "weak": "tier:2"},
                {"name": "models", "strong": "org/model-11", "weak": "org/model-02"},
            ],
            "min_group_questions": 10,
        },
    }
    for name, extra in {
        "random": {"router": {"name": "random", "params": {}}},
        "sw": {"router": {"name": "sw_ranking", "params": {"gamma": 10.0}}},
        "logreg": {"router": {"name": "logreg", "params": {"l2": 0.001}}},
        "mf": {
            "router": {
                "name": "matrix_factorization",
                "params": {"dim": 16, "lr": 0.01, "epochs": 30},
            }
        },
        "gate": {
            "gate": {
                "name": "logreg",
                "params": {"c": 10.0},
                "target_precision": 0.9,
                "baseline": {"name": "keyword", "params": {"patterns": ["apples", "dollars"]}},
            }
        },
    }.items():
        config = {**base, "name": name, **extra}
        if name == "gate":
            config["gate"] = {**base["gate"], **extra["gate"]}
        (root / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> object:
    capsys.readouterr()
    assert main(list(argv)) == 0
    return json.loads(capsys.readouterr().out)


def _config(workspace: Path, name: str) -> list[str]:
    return ["--config", str(workspace / f"{name}.yaml")]


def test_full_cycle(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prepared = _run(capsys, "prepare-data", *_config(workspace, "sw"))
    assert prepared["written"][0]["questions"] == 400

    info = _run(capsys, "info", *_config(workspace, "sw"))
    assert info["n_questions"] == {"test": 80, "train": 240, "val": 80}
    assert info["excluded_models"] == ["acme/math-specialist-7b"]
    assert sorted(info["tiers"]) == ["1", "2", "3", "4", "5"] and info["n_models"] == 12
    assert set(info["battle_weight_by_tier_pair"]) == {
        f"{lo}-{hi}" for lo in range(1, 6) for hi in range(lo + 1, 6)
    }

    summaries = {}
    for name in ("random", "sw", "logreg"):
        config = _config(workspace, name)
        fitted = _run(capsys, "fit", *config)
        assert fitted["n_tiers"] == 5
        calibrated = _run(capsys, "calibrate", *config, "--pct", "0.25", "--pct", "0.5")
        rates = calibrated["pairs"]["t5_t2"]["rates"]
        assert rates["0.25"]["alpha"] >= rates["0.5"]["alpha"]
        assert rates["0.5"]["achieved_rate"] == pytest.approx(0.5, abs=0.05)
        assert calibrated["n_reference_removed"] >= 0 and calibrated["n_reference_math"] > 0
        summaries[name] = _run(capsys, "evaluate", *config)

    experiments = workspace / "experiments"
    assert (experiments / "sw" / "reference_scores.npz").exists()
    tiers = json.loads((experiments / "sw" / "tiers.json").read_text(encoding="utf-8"))
    assert tiers["n_tiers"] == 5 and "org/model-11" in tiers["tiers"]

    sw = summaries["sw"]["pairs"]["t5_t2"]
    assert sw["strong"]["tier"] == 5 and sw["weak"]["tier"] == 2
    assert {"all", "gsm8k", "mmlu", "gpqa"} <= set(sw)
    assert abs(summaries["random"]["pairs"]["t5_t2"]["all"]["apgr"] - 0.5) < 0.15
    # Only the easy category (25% of questions) separates the tiers here and the weak tier fails
    # almost every other question, so even a perfect category router tops out near 0.62.
    for name in ("sw", "logreg"):
        overall = summaries[name]["pairs"]["t5_t2"]["all"]
        assert overall["apgr"] > overall["random_apgr"] + 0.05
    saved = json.loads(
        (experiments / "sw" / "eval" / "t5_t2" / "all" / "summary.json").read_text(encoding="utf-8")
    )
    assert saved["apgr"] == sw["all"]["apgr"] and len(saved["curve"]["pgr"]) == 11
    per_question = pd.read_parquet(
        experiments / "sw" / "eval" / "t5_t2" / "all" / "per_question.parquet"
    )
    assert len(per_question) == sw["all"]["n_questions"]

    gate_fit = _run(capsys, "gate-fit", *_config(workspace, "gate"))
    assert 0.0 < gate_fit["train_math_share"] < 0.5 and gate_fit["val"]["precision"] >= 0.9
    gate_eval = _run(capsys, "gate-evaluate", *_config(workspace, "gate"))
    assert gate_eval["gate"]["recall"] > 0.8 and gate_eval["baseline"]["name"] == "keyword"
    assert gate_fit["target_reached"] is True and gate_eval["n_contaminated_removed"] >= 0

    serving = {
        "serving": {
            "router_experiment": str(experiments / "sw"),
            "gate_experiment": str(experiments / "gate"),
            "roles": {
                "math": {"model": "math-model"},
                "small": {"model": "small-model", "tier": 2},
                "strong": {"model": "strong-model", "tier": 5},
                "target_strong_pct": 50,
            },
        }
    }
    serving_path = workspace / "serving.yaml"
    serving_path.write_text(yaml.safe_dump(serving), encoding="utf-8")
    prompts = [
        "apples dollars total each bought question about money",
        "theorem eigenvalue lemma topology manifold question",
        "capital colour animal weather friend question",
    ]
    routed = _run(
        capsys, "route", "--config", str(serving_path), *sum((["--prompt", p] for p in prompts), [])
    )
    assert [r["role"] for r in routed] == ["math", "strong", "small"]
    assert routed[1]["model"] == "strong-model" and routed[1]["p_strong"] >= routed[1]["alpha"]

    # Two-model configuration from the same experiments: the maths prompt now goes via the router.
    no_math = _run(
        capsys,
        "route",
        "--config",
        str(serving_path),
        "--set",
        "serving.roles.math=null",
        "--prompt",
        prompts[0],
    )
    assert no_math[0]["role"] in {"small", "strong"} and no_math[0]["p_math"] is None

    # Leave-models-out: held-out models get a tier from val accuracy, no refit for them;
    # a pair of two neighbouring models that land in one tier is skipped, not fatal.
    lomo = [
        *_config(workspace, "logreg"),
        "--set",
        "name=logreg_lomo",
        "--set",
        "data.holdout_models=[org/model-11, org/model-10, org/model-01]",
        "--set",
        "eval.pairs=[{name: held, strong: org/model-11, weak: org/model-01},"
        " {name: same, strong: org/model-11, weak: org/model-10}]",
    ]
    lomo_info = _run(capsys, "info", *lomo)
    assert set(lomo_info["holdout_models"]) == {"org/model-11", "org/model-10", "org/model-01"}
    assert "org/model-11" not in {m for t in lomo_info["tiers"].values() for m in t}
    _run(capsys, "fit", *lomo)
    _run(capsys, "calibrate", *lomo)
    lomo_eval = _run(capsys, "evaluate", *lomo)
    assert "same" in lomo_eval["skipped_pairs"] and "held" in lomo_eval["pairs"]
    held = lomo_eval["pairs"]["held"]
    assert held["strong"]["held_out"] and held["all"]["apgr"] > held["all"]["random_apgr"]

    report = _run(capsys, "report", *_config(workspace, "sw"))
    assert {row["benchmark"] for row in report["router"]} >= {"all", "gsm8k"}
    assert report["gate"] is None


def test_matrix_factorization_cycle(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("torch")  # only fitting MF needs it; not in the base install
    config = _config(workspace, "mf")
    _run(capsys, "prepare-data", *config)
    assert _run(capsys, "fit", *config)["n_tiers"] == 5
    rates = _run(capsys, "calibrate", *config, "--pct", "0.5")["pairs"]["t5_t2"]["rates"]
    assert rates["0.5"]["achieved_rate"] == pytest.approx(0.5, abs=0.05)
    overall = _run(capsys, "evaluate", *config)["pairs"]["t5_t2"]["all"]
    assert overall["apgr"] > overall["random_apgr"] + 0.05


def test_sweep_scores_val_only(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, "prepare-data", *_config(workspace, "sw"))
    grid = "sweep.grid={gamma: [10.0, 1.0e+4], top_k: [null, 20]}"
    args = [*_config(workspace, "sw"), "--set", "name=sw_sweep", "--set", grid]
    result = _run(capsys, "sweep", *args)
    assert [r["params"] for r in result["results"]] == [
        {"gamma": 10.0, "top_k": None},
        {"gamma": 10.0, "top_k": 20},
        {"gamma": 10000.0, "top_k": None},
        {"gamma": 10000.0, "top_k": 20},
    ]
    assert result["best"]["mean_apgr"] == max(r["mean_apgr"] for r in result["results"])
    assert result["split"] == "val" and set(result["random"]) == {"t5_t2", "models"}
    out_dir = workspace / "experiments" / "sw_sweep"
    assert json.loads((out_dir / "sweep.json").read_text(encoding="utf-8")) == result
    assert not (out_dir / "router").exists() and not (out_dir / "eval").exists()

    # Flipping every test label must not change anything; flipping val labels must.
    config = load_config(workspace / "sw.yaml")
    table = prepare_data(config).table
    for split, unchanged in (("test", True), ("val", False)):
        flipped = table.assign(
            correct=table["correct"].where(table["split"] != split, 1.0 - table["correct"])
        )
        path = workspace / "processed" / f"flipped_{split}.parquet"
        flipped.drop(columns="split").to_parquet(path, index=False)
        other = _run(capsys, "sweep", *args, "--set", f"data.correctness_path={path.as_posix()}")
        assert (other["results"] == result["results"]) is unchanged


def test_errors_return_exit_code_1(workspace: Path) -> None:
    config = str(workspace / "sw.yaml")
    assert main(["evaluate", "--config", config, "--set", "name=never_fitted"]) == 1
    assert main(["fit", "--config", config, "--set", "router.name=missing"]) == 1
    assert main(["route", "--config", config]) == 1  # no --prompt
    # tiers changed since 'fit' (needs the full cycle to have fitted 'sw' first)
    if (workspace / "experiments" / "sw" / "tiers.json").exists():
        assert main(["evaluate", "--config", config, "--set", "data.n_tiers=3"]) == 1
