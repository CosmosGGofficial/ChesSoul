"""Tier 2 Boundary, Corner & Negative Tests — F5: Training, Eval & Checkpoint Bundle Edge Cases."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from tests.e2e.helpers.guards import assert_clock_reserve_safe, require_module
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier2, pytest.mark.f5]


def test_v1_legacy_checkpoint_backward_compatibility(tmp_path: Path) -> None:
    """T2-F5-01: Legacy v1.0 checkpoint (only config/state_dict/metadata) loads cleanly into ChesSoulEngine."""
    rk = require_module("src.reranker", feature="F5", milestone="M1")
    priors = require_module("src.priors", feature="F5", milestone="M1")
    eng_mod = require_module("src.engine", feature="F6", milestone="M3", hint="Implement src/engine.py in M3.")

    cfg = rk.RerankerConfig()
    model = rk.StylePreservingTacticalReranker(cfg)
    legacy_ckpt = tmp_path / "legacy_v1.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"source": "legacy_unit_test", "prior_name": "heuristic_prior"},
        },
        legacy_ckpt,
    )

    with eng_mod.ChesSoulEngine.from_checkpoint(
        legacy_ckpt,
        prior=priors.HeuristicPrior(),
        use_stockfish=False,
        device="cpu",
    ) as eng:
        dec = eng.analyze_position(moves_uci=[], base_sec=180.0, clock_before_sec=180.0, temperature=0.0)
        assert chess.Move.from_uci(dec.move_uci) in chess.Board().legal_moves


def test_experiment_full_mode_missing_npz_fails_loudly(repo_root: Path, venv_python: Path, tmp_path: Path) -> None:
    """T2-F5-02: `experiment.py --mode full` on empty --features-dir exits non-zero loudly."""
    empty_feat = tmp_path / "empty_features"
    empty_feat.mkdir()
    out_dir = tmp_path / "out"
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [
            str(venv_python),
            "experiment.py",
            "--mode",
            "full",
            "--features-dir",
            str(empty_feat),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "filenotfound" in combined or "missing" in combined or "not found" in combined


def test_evaluate_predictions_all_clockless_and_single_game_ci() -> None:
    """T2-F5-03: All-clockless single-game eval returns finite metrics & degenerate [m, m] CIs without crash."""
    mt = require_module("src.metrics", feature="F5", milestone="M1")
    bsz, k = 12, 8
    probs = np.full((bsz, k), 1.0 / k, dtype=np.float64)
    logp = np.log(probs)
    preds = {
        "cand_probs": probs,
        "cand_log_probs": logp,
        "base_probs": probs,
        "base_log_probs": logp,
        "log_z": np.zeros(bsz),
        "base_log_z": np.zeros(bsz),
        "time_mu": np.ones(bsz),
        "time_log_sigma": np.full(bsz, -0.5),
    }
    data = {
        "cand_mask": np.ones((bsz, k), dtype=np.float64),
        "cand_cpl": np.linspace(0.0, 50.0, k)[None, :].repeat(bsz, axis=0),
        "cand_move_classes": np.zeros((bsz, k), dtype=np.int64),
        "tail_logsumexp": np.full(bsz, -1e9),
        "sharpness": np.full(bsz, 0.25),
        "target_idx": np.zeros(bsz, dtype=np.int64),
        "target_outside_logp": np.full(bsz, -10.0),
        "target_cpl": np.zeros(bsz),
        "target_move_class": np.zeros(bsz, dtype=np.int64),
        "think_time_sec": np.zeros(bsz),
        "has_clock": np.zeros(bsz),  # 100% clockless
        "bucket_id": np.full(bsz, 4, dtype=np.int64),
        "game_id": np.zeros(bsz, dtype=np.int64),  # single game
    }
    res = mt.evaluate_predictions(preds, data, bootstrap_replicates=20, seed=42)
    assert math.isfinite(res["cross_entropy_nats"])
    assert math.isfinite(res["top1_acc"])
    for key in ("cross_entropy_nats", "top1_acc", "cpl_gap"):
        lo, hi = res["bootstrap_ci_95"][key]
        assert math.isfinite(lo) and math.isfinite(hi) and lo == pytest.approx(hi, abs=1e-9)


def test_counterfactual_probe_updates_clock_diff_norm_consistently() -> None:
    """T2-F5-04: run_counterfactual_clock_probe shifts clock_fraction (idx 2), log_clock (idx 3), AND clock_diff_norm (idx 5)."""
    mt = require_module("src.metrics", feature="F5", milestone="M1")
    rk = require_module("src.reranker", feature="F5", milestone="M1")
    syn = require_module("src.synthetic", feature="F5", milestone="M1")

    captured_ctx: list[np.ndarray] = []

    class _SpyReranker(rk.StylePreservingTacticalReranker):
        def forward(self, cand_features, context_features, prior_logits, tail_logsumexp, cand_mask, player_id=None):
            captured_ctx.append(context_features.detach().cpu().numpy().copy())
            return super().forward(cand_features, context_features, prior_logits, tail_logsumexp, cand_mask, player_id)

    spy = _SpyReranker(rk.RerankerConfig())
    spy.eval()
    data = syn.generate_synthetic_dataset(n_games=10, plies_per_game=8, seed=7)["test"]
    mt.run_counterfactual_clock_probe(
        spy,
        data,
        device="cpu",
        comfortable_frac=0.80,
        comfortable_sec=144.0,
        critical_frac=0.03,
        critical_sec=5.0,
    )
    assert len(captured_ctx) >= 2
    ctx_comf, ctx_crit = captured_ctx[0], captured_ctx[1]
    # clock_fraction (idx 2), log_clock_sec (idx 3), clock_diff_norm (idx 5) MUST all shift!
    assert float(np.mean(ctx_comf[:, 2])) > float(np.mean(ctx_crit[:, 2])) + 0.5
    assert float(np.mean(ctx_comf[:, 3])) > float(np.mean(ctx_crit[:, 3])) + 1.0
    assert float(np.mean(ctx_comf[:, 5])) > float(np.mean(ctx_crit[:, 5])) + 0.1, (
        "Counterfactual probe failed to update context_features[:, 5] (clock_diff_norm) consistently!"
    )


def test_simulate_turn_extreme_temperatures_zero_and_high() -> None:
    """T2-F5-05: temperature=0.0 is strictly greedy deterministic; temperature=1.5 stays legal with higher diversity."""
    rk = require_module("src.reranker", feature="F5", milestone="M1")
    model = rk.StylePreservingTacticalReranker(rk.RerankerConfig(dropout=0.0))
    model.eval()

    moves = [f"m{i}" for i in range(8)]
    cf = np.zeros((16, 10), dtype=np.float32)
    xf = np.zeros((12,), dtype=np.float32)
    xf[11] = 1.0
    cm = np.zeros((16,), dtype=np.float32)
    cm[:8] = 1.0
    pl = np.full((16,), -1e9, dtype=np.float32)
    pl[:8] = np.array([-0.5, -0.7, -1.2, -1.8, -2.2, -2.5, -3.0, -3.5], dtype=np.float32)

    greedy = [
        model.simulate_turn(
            cand_moves=moves, cand_features=cf, context_features=xf, prior_logits=pl,
            tail_logsumexp=-1e9, cand_mask=cm, clock_before_sec=120.0, temperature=0.0,
            rng=np.random.default_rng(i),
        )["move_uci"]
        for i in range(10)
    ]
    assert set(greedy) == {"m0"}, f"temperature=0.0 was not deterministic argmax: {greedy}"

    high_t = [
        model.simulate_turn(
            cand_moves=moves, cand_features=cf, context_features=xf, prior_logits=pl,
            tail_logsumexp=-1e9, cand_mask=cm, clock_before_sec=120.0, temperature=1.5,
            rng=np.random.default_rng(100 + i),
        )["move_uci"]
        for i in range(30)
    ]
    assert set(high_t).issubset(set(moves))
    assert len(set(high_t)) >= 3, f"Expected higher move diversity at temperature=1.5, got {set(high_t)}"


def test_simulate_turn_subsecond_clock_0_5s_zero_inc_never_flags() -> None:
    """T2-F5-06: simulate_turn at clock=0.5s, inc=0.0 across 50 seeds strictly obeys reserve guard & never flags."""
    rk = require_module("src.reranker", feature="F5", milestone="M1")
    model = rk.StylePreservingTacticalReranker(rk.RerankerConfig(dropout=0.0))
    model.eval()

    moves = ["e2e4", "d2d4", "g1f3", "c2c4"]
    cf = np.zeros((16, 10), dtype=np.float32)
    xf = np.zeros((12,), dtype=np.float32)
    xf[11] = 2.5  # high base think log (~11s) to stress-test reserve clamping!
    cm = np.zeros((16,), dtype=np.float32)
    cm[:4] = 1.0
    pl = np.full((16,), -1e9, dtype=np.float32)
    pl[:4] = np.array([-0.5, -1.0, -1.5, -2.0], dtype=np.float32)

    for seed in range(50):
        sim = model.simulate_turn(
            cand_moves=moves,
            cand_features=cf,
            context_features=xf,
            prior_logits=pl,
            tail_logsumexp=-1e9,
            cand_mask=cm,
            clock_before_sec=0.5,
            temperature=0.0,
            rng=np.random.default_rng(seed),
        )
        assert "median_think_sec" in sim, "M1 F2e requires `median_think_sec` from simulate_turn()"
        assert_clock_reserve_safe(sim["sampled_think_sec"], clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)
        assert_clock_reserve_safe(sim["median_think_sec"], clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)
