"""Tier 1 Feature Coverage — F5: Full 6-Model Magnus Training, Locked Eval & PoC Bundle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.e2e.helpers.guards import assert_valid_png, require_artifact, require_dir, require_module

pytestmark = [pytest.mark.tier1, pytest.mark.f5, pytest.mark.live_model]

MODEL_ORDER = (
    "base_prior",
    "temp_scaled_prior",
    "linear_tactical_fusion",
    "chessoul_no_clock",
    "chessoul_no_kl",
    "chessoul_full",
)
FIGURE_NAMES = (
    "model_comparison.png",
    "time_trouble_calibration.png",
    "think_time_pacing.png",
    "training_curves.png",
)


def test_poc_bundle_layout_size_and_v2_checkpoint_schema(magnus_artifacts_dir: Path) -> None:
    """T1-F5-01: artifacts/magnus_carlsen_v1/ is <5 MB, contains all required files & v2.0 checkpoint."""
    art_dir = require_dir(
        magnus_artifacts_dir,
        feature="F5",
        milestone="M2",
        hint="Package compact PoC bundle at artifacts/magnus_carlsen_v1/ in M2.",
    )
    ckpt_path = require_artifact(art_dir / "chessoul_best.pt", feature="F5", milestone="M2", min_bytes=50_000)
    require_artifact(art_dir / "final_info.json", feature="F5", milestone="M2", min_bytes=500)
    require_artifact(art_dir / "dataset_manifest.json", feature="F5", milestone="M2", min_bytes=100)
    fig_dir = require_dir(art_dir / "figures", feature="F5", milestone="M2")
    for fname in FIGURE_NAMES:
        require_artifact(fig_dir / fname, feature="F5", milestone="M2", min_bytes=5_000)

    total_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())
    assert total_bytes < 5 * 1024 * 1024, f"PoC bundle too large: {total_bytes / (1024*1024):.2f} MB >= 5 MB"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert isinstance(ckpt, dict)
    assert ckpt.get("schema_version") == "2.0", f"Expected v2.0 checkpoint, got {ckpt.get('schema_version')!r}"
    for key in (
        "config",
        "state_dict",
        "metadata",
        "player_profile",
        "prior_config",
        "stockfish_config",
        "feature_stats",
        "eval_summary",
    ):
        assert key in ckpt, f"v2.0 checkpoint missing key {key!r}"

    fstats = ckpt["feature_stats"]
    assert len(fstats["cand_mean"]) == 10 and len(fstats["cand_std"]) == 10
    assert len(fstats["ctx_mean"]) == 12 and len(fstats["ctx_std"]) == 12
    assert all(math.isfinite(float(v)) for v in fstats["cand_mean"] + fstats["ctx_mean"])
    assert int(fstats["n_train_rows"]) > 0


def test_final_info_all_6_models_and_bootstrap_cis(magnus_artifacts_dir: Path) -> None:
    """T1-F5-02: final_info.json has real allie-2.2 metadata, all 6 locked models, <1M params, valid CIs, epoch-0."""
    info_path = require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    prior_name = str(info.get("metadata", {}).get("prior_name", ""))
    assert prior_name.startswith("allie-2.2"), f"Expected real allie-2.2 prior in final_info.json, got {prior_name!r}"

    models = info["models"]
    for name in MODEL_ORDER:
        assert name in models, f"Locked model {name!r} missing from final_info.json"
        m = models[name]
        assert int(m["num_params"]) < 1_000_000, f"Model {name} exceeds <1M param budget: {m['num_params']}"
        assert "val_metrics" in m and "test_metrics" in m
        cis = m["test_metrics"]["bootstrap_ci_95"]
        for metric_key in ("cross_entropy_nats", "top1_acc", "think_time_mae_sec", "cpl_gap"):
            lo, hi = cis[metric_key]
            assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi + 1e-9, (
                f"Invalid bootstrap CI for {name}.{metric_key}: [{lo}, {hi}]"
            )

    base_val = float(models["base_prior"]["val_metrics"]["cross_entropy_nats"])
    temp_val = float(models["temp_scaled_prior"]["val_metrics"]["cross_entropy_nats"])
    assert temp_val <= base_val + 1e-4, f"Epoch-0 baseline violated: temp_val={temp_val:.5f} > base_val={base_val:.5f}"


def test_quantitative_gate_full_beats_base_prior_nll_and_time(magnus_artifacts_dir: Path) -> None:
    """T1-F5-03: chessoul_full beats base_prior on full-vocab NLL & think-time MAE, rho > 0, GM top-1 floor."""
    info_path = require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    full = info["models"]["chessoul_full"]["test_metrics"]
    base = info["models"]["base_prior"]["test_metrics"]

    assert float(full["cross_entropy_nats"]) < float(base["cross_entropy_nats"]), (
        f"NLL gate failed: chessoul_full={full['cross_entropy_nats']:.4f} >= base={base['cross_entropy_nats']:.4f}"
    )
    assert float(full["think_time_mae_sec"]) < float(base["think_time_mae_sec"]), (
        f"Think-time MAE gate failed: full={full['think_time_mae_sec']:.4f}s >= base={base['think_time_mae_sec']:.4f}s"
    )
    assert float(full["think_time_spearman_rho"]) > 0.0, (
        f"Expected positive think-time Spearman rho, got {full['think_time_spearman_rho']}"
    )
    assert float(full["top1_acc"]) >= 0.35, f"GM top-1 accuracy below 0.35 floor: {full['top1_acc']:.4f}"
    assert float(full["top1_acc"]) >= float(base["top1_acc"]) - 0.02, (
        f"chessoul_full top-1 ({full['top1_acc']:.4f}) regressed >2pp below base_prior ({base['top1_acc']:.4f})"
    )


def test_quantitative_gate_ablations_clock_and_style_kl(magnus_artifacts_dir: Path) -> None:
    """T1-F5-04: chessoul_full beats no_kl on quiet KL, beats no_clock on time/TT-CPL, counterfactual shift > 0."""
    info_path = require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    full = info["models"]["chessoul_full"]["test_metrics"]
    no_kl = info["models"]["chessoul_no_kl"]["test_metrics"]
    no_clk = info["models"]["chessoul_no_clock"]["test_metrics"]

    assert float(full["quiet_kl_from_prior"]) < float(no_kl["quiet_kl_from_prior"]), (
        f"Style KL gate failed: full={full['quiet_kl_from_prior']:.5f} >= no_kl={no_kl['quiet_kl_from_prior']:.5f}"
    )
    beats_clock = (
        float(full["think_time_mae_sec"]) < float(no_clk["think_time_mae_sec"])
        or float(full["time_trouble_cpl_error"]) < float(no_clk["time_trouble_cpl_error"])
    )
    assert beats_clock, (
        f"Clock ablation win failed: full(mae={full['think_time_mae_sec']:.4f}, tt={full['time_trouble_cpl_error']:.3f}) "
        f"vs no_clock(mae={no_clk['think_time_mae_sec']:.4f}, tt={no_clk['time_trouble_cpl_error']:.3f})"
    )

    probe_full = info["counterfactual_clock_probe"]
    probe_noclk = info["counterfactual_clock_probe_no_clock"]
    assert float(probe_full["predicted_think_time_shift_sec"]) > 0.0, (
        f"Expected positive counterfactual think-time shift for full model: {probe_full}"
    )
    assert abs(float(probe_noclk["predicted_think_time_shift_sec"])) < 1e-5
    assert abs(float(probe_noclk["expected_cpl_shift"])) < 1e-5


def test_4_diagnostic_figures_valid_png_and_dimensions(magnus_artifacts_dir: Path) -> None:
    """T1-F5-05: All 4 real diagnostic PNGs exist (>10 KB, >=800x400 px, valid PNG headers)."""
    fig_dir = require_dir(magnus_artifacts_dir / "figures", feature="F5", milestone="M2")
    for fname in FIGURE_NAMES:
        fpath = require_artifact(fig_dir / fname, feature="F5", milestone="M2", min_bytes=10_000)
        assert_valid_png(fpath, min_bytes=10_000, min_width=800, min_height=400)


def test_checkpoint_weights_roundtrip_predictions_deterministic(
    magnus_checkpoint_path: Path, magnus_features_dir: Path
) -> None:
    """T1-F5-06: Reloaded trained weights produce bitwise-deterministic, finite, non-zero-init deltas."""
    rk = require_module("src.reranker", feature="F5", milestone="M1")
    ckpt_path = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=50_000)
    npz_path = require_artifact(magnus_features_dir / "magnus_carlsen_test.npz", feature="F4", milestone="M2")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = rk.RerankerConfig(**ckpt["config"])
    model = rk.StylePreservingTacticalReranker(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with np.load(npz_path, allow_pickle=False) as d:
        n = min(16, len(d["target_idx"]))
        cf = torch.from_numpy(d["cand_features"][:n]).float()
        xf = torch.from_numpy(d["context_features"][:n]).float()
        pl = torch.from_numpy(d["prior_logits"][:n]).float()
        tlse = torch.from_numpy(d["tail_logsumexp"][:n]).float()
        cm = torch.from_numpy(d["cand_mask"][:n]).float()
        pid = torch.from_numpy(d["player_id"][:n]).long()

    with torch.no_grad():
        out1 = model(cf, xf, pl, tlse, cm, pid)
        out2 = model(cf, xf, pl, tlse, cm, pid)

    for key in ("cand_probs", "delta", "gate", "time_mu", "time_log_sigma"):
        assert torch.all(torch.isfinite(out1[key])), f"Non-finite {key}"
        assert torch.equal(out1[key], out2[key]), f"Non-deterministic eval() output for {key}"

    assert float(out1["delta"].abs().max().item()) > 1e-4, (
        "Trained checkpoint delta is ~0 — weights appear untrained/zero-initialized!"
    )
