"""Tests for report/tools/export_results.py (summary.json -> LaTeX macros and curves)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPORT_DIR = Path(__file__).resolve().parents[1] / "report"
SCRIPT = REPORT_DIR / "tools" / "export_results.py"

# report/ is a separate git repo; an empty directory means it was not checked out. When it has
# content, a missing script must still fail.
pytestmark = pytest.mark.skipif(
    not REPORT_DIR.is_dir() or not any(REPORT_DIR.iterdir()),
    reason="report/ is not checked out",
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
