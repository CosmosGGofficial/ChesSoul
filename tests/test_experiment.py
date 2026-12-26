"""End-to-end test for experiment.py dry-run, final_info.json schema, and plot.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiment import MODEL_ORDER, _build_parser, run_experiment
from plot import generate_all_plots


def test_dry_run_experiment_and_plots(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    args = _build_parser().parse_args(
        [
            "--mode", "dry-run",
            "--n-games", "90",
            "--plies-per-game", "20",
            "--epochs", "18",
            "--batch-size", "128",
            "--bootstrap-replicates", "40",
            "--out-dir", str(out_dir),
        ]
    )
    info = run_experiment(args)

    info_path = out_dir / "final_info.json"
    assert info_path.exists()
    loaded = json.loads(info_path.read_text(encoding="utf-8"))

    for key in ("schema_version", "primary_summary", "models", "counterfactual_clock_probe", "training_curves", "artifacts"):
        assert key in loaded

    for model_name in MODEL_ORDER:
        assert model_name in loaded["models"]
        tm = loaded["models"][model_name]["test_metrics"]
        for metric_key in (
            "top1_acc",
            "top3_acc",
            "cross_entropy_nats",
            "blunder_rate_ratio_100cp",
            "quiet_kl_from_prior",
            "time_trouble_buckets",
            "think_time_mae_sec",
            "think_time_spearman_rho",
            "bootstrap_ci_95",
        ):
            assert metric_key in tm

    base_m = loaded["models"]["base_prior"]["test_metrics"]
    full_m = loaded["models"]["chessoul_full"]["test_metrics"]
    assert full_m["cross_entropy_nats"] < base_m["cross_entropy_nats"]
    assert full_m["think_time_mae_sec"] < base_m["think_time_mae_sec"]
    assert loaded["counterfactual_clock_probe"]["expected_cpl_shift"] > 0.0

    # Ensure no-clock probe is strictly invariant to clock edits.
    assert loaded["counterfactual_clock_probe_no_clock"]["expected_cpl_shift"] == pytest.approx(0.0, abs=1e-5)

    figs = generate_all_plots(info_path, out_dir / "figures")
    assert len(figs) == 4
    for fig_path in figs:
        assert fig_path.exists()
        assert fig_path.stat().st_size > 1024
