"""Tests for report/tools/export_results.py (summary.json -> LaTeX macros and curves)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPORT_DIR = Path(__file__).resolve().parents[1] / "report"
SCRIPT = REPORT_DIR / "tools" / "export_results.py"

# The report template of 2026-12-30 has no export script; the tests run again if it comes back.
pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason="report/tools/export_results.py is not part of the report"
)


def _load():
    spec = importlib.util.spec_from_file_location("export_results", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_summary(root: Path) -> None:
    summary = {
        "experiment": "exp_a",
        "router": "sw_ranking",
        "benchmark": "toy",
        "n_contaminated_removed": 3,
        "n_questions": 100,
        "strong_mean": 0.9,
        "weak_mean": 0.6,
        "apgr": 0.64514,
        "cpt_50": 0.41666,
        "cpt_80": 0.5416,
        "curve": {"call_fraction": [0.0, 0.5, 1.0], "pgr": [0.0, 0.75, 1.0]},
        "random": {
            "n_seeds": 20,
            "apgr_mean": 0.4847,
            "apgr_ci95": 0.0208,
            "cpt_50_mean": 0.5048,
            "cpt_80_mean": 0.8055,
        },
        "cost": {"saving_ratio_at_cpt_50": 2.3678, "saving_ratio_at_cpt_80": 1.8311},
    }
    path = root / "exp_a" / "eval" / "toy" / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    thresholds = {
        "n_calibration_prompts": 50,
        "thresholds": {"0.5": {"target_rate": 0.5, "alpha": 0.69772, "achieved_rate": 0.5}},
    }
    (root / "exp_a" / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")


def test_export_writes_macros_and_curve(tmp_path: Path) -> None:
    module = _load()
    experiments, out = tmp_path / "experiments", tmp_path / "out"
    _write_summary(experiments)

    exported = module.export(experiments, out)

    assert len(exported) == 1
    tex = (out / "results.tex").read_text(encoding="utf-8")
    assert r"\resdef{exp_a}{toy}{apgr}{0.645}" in tex
    assert r"\resdef{exp_a}{toy}{cpt50}{41.7}" in tex
    assert r"\resdef{exp_a}{toy}{cpt80}{54.2}" in tex
    assert r"\resdef{exp_a}{toy}{rapgr}{0.485}" in tex
    assert r"\resdef{exp_a}{toy}{rapgrci}{0.021}" in tex
    assert r"\resdef{exp_a}{toy}{nq}{100}" in tex
    assert r"\resdef{exp_a}{toy}{save50}{2.37}" in tex
    assert r"\resdef{exp_a}{calib}{alpha50}{0.6977}" in tex
    curve = (out / "curves" / "exp_a__toy.dat").read_text(encoding="utf-8").splitlines()
    assert curve == ["x y", "0.0 0.000000", "50.0 0.750000", "100.0 1.000000"]


def test_export_is_read_only_on_experiments(tmp_path: Path) -> None:
    module = _load()
    experiments, out = tmp_path / "experiments", tmp_path / "out"
    _write_summary(experiments)
    before = sorted(p.relative_to(experiments) for p in experiments.rglob("*"))

    module.export(experiments, out)

    assert sorted(p.relative_to(experiments) for p in experiments.rglob("*")) == before


def test_export_reads_pair_gate_and_tier_layout(tmp_path: Path) -> None:
    module = _load()
    experiments, out = tmp_path / "experiments", tmp_path / "out"

    def write(path: str, data: dict) -> None:
        target = experiments / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding="utf-8")

    curve = {"call_fraction": [0.0, 1.0], "pgr": [0.0, 1.0]}
    write("sw/eval/tier2_vs_tier5/all/summary.json", {"apgr": 0.6633, "curve": curve})
    # APGR is null when both sides score the same: no macro, so the PDF shows "??".
    write("sw/eval/tier2_vs_tier5/piqa/summary.json", {"apgr": None, "curve": curve})
    rates = {"0.2": {"alpha": 0.64723}}
    write("sw/thresholds.json", {"pairs": {"tier2_vs_tier5": {"rates": rates}}})
    tiers = {"n_tiers": 2, "tiers": {"a": 1, "b": 2, "c": 2}}
    # Excluded models have an accuracy but no tier.
    write("sw/tiers.json", {**tiers, "accuracy": {"a": 0.2, "b": 0.4, "c": 0.5, "math": 0.9}})
    gate = {"gate": {"precision": 0.9533, "n": 10}, "baseline": {"precision": 0.627}}
    write("gate/eval/gate/summary.json", gate)

    exported = module.export(experiments, out)

    assert exported == ["gate/gate", "sw/tier2_vs_tier5/all", "sw/tier2_vs_tier5/piqa"]
    tex = (out / "results.tex").read_text(encoding="utf-8")
    assert r"\resdef{sw}{tier2_vs_tier5/all}{apgr}{0.663}" in tex
    assert r"{tier2_vs_tier5/piqa}{apgr}" not in tex
    assert r"\resdef{sw}{calib/tier2_vs_tier5}{alpha20}{0.6472}" in tex
    assert r"\resdef{sw}{tiers}{nmodels}{3}" in tex
    assert r"\resdef{sw}{tiers}{mean2}{0.450}" in tex
    assert r"\resdef{gate}{gate}{precision}{0.953}" in tex
    assert r"\resdef{gate}{gate}{bprecision}{0.627}" in tex
    assert (out / "curves" / "sw__tier2_vs_tier5" / "all.dat").is_file()
