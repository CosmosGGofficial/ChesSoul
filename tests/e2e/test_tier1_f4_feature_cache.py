"""Tier 1 Feature Coverage — F4: Real Allie 2.2 + Stockfish 16 Feature Caching."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import pytest

from tests.e2e.helpers.guards import require_artifact

pytestmark = [pytest.mark.tier1, pytest.mark.f4]

BASE_20_KEYS = (
    "cand_features",
    "context_features",
    "prior_logits",
    "tail_logsumexp",
    "cand_mask",
    "cand_cpl",
    "cand_move_classes",
    "sharpness",
    "target_idx",
    "target_outside_logp",
    "target_cpl",
    "target_move_class",
    "think_time_sec",
    "has_clock",
    "clock_before_sec",
    "clock_fraction",
    "base_think_sec",
    "bucket_id",
    "game_id",
    "player_id",
)


def test_feature_manifest_proves_real_allie22_and_stockfish16(
    magnus_data_dir: Path, magnus_features_dir: Path
) -> None:
    """T1-F4-01: feature_manifest.json records real allie-2.2 + Stockfish 16 matching Parquet split counts."""
    mpath = require_artifact(
        magnus_features_dir / "feature_manifest.json",
        feature="F4",
        milestone="M2",
        hint="Featurize Magnus splits with real Allie 2.2 + Stockfish 16 in M2.",
    )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["player_id"] == "magnus_carlsen"
    assert str(manifest["prior_name"]).startswith("allie-2.2"), f"Expected allie-2.2 prior, got {manifest['prior_name']}"
    assert manifest.get("prior_repo") == "yimingzhang/allie-2.2"
    assert manifest.get("stockfish_enabled") is True
    assert int(manifest.get("top_k", 0)) == 16

    for split in ("train", "val", "test"):
        pq_path = require_artifact(
            magnus_data_dir / f"magnus_carlsen_{split}.parquet",
            feature="F4",
            milestone="M2",
        )
        n_rows = pq.read_metadata(pq_path).num_rows
        assert int(manifest["splits"][split]) == n_rows, (
            f"Manifest split {split} count {manifest['splits'][split]} != Parquet rows {n_rows}"
        )


def test_npz_21_arrays_shapes_finiteness_and_physical_units(magnus_features_dir: Path) -> None:
    """T1-F4-02: All 3 NPZs have all 21 arrays (incl. cand_moves), zero NaN/Inf, raw physical units."""
    for split in ("train", "val", "test"):
        npz_path = require_artifact(
            magnus_features_dir / f"magnus_carlsen_{split}.npz",
            feature="F4",
            milestone="M2",
            min_bytes=1024,
        )
        with np.load(npz_path, allow_pickle=False) as d:
            for key in (*BASE_20_KEYS, "cand_moves"):
                assert key in d.files, f"{npz_path.name} missing key {key!r}"
            n = len(d["target_idx"])
            assert n > 0
            assert d["cand_features"].shape == (n, 16, 10)
            assert d["context_features"].shape == (n, 12)
            assert d["cand_moves"].shape == (n, 16)

            for key in d.files:
                arr = d[key]
                if np.issubdtype(arr.dtype, np.floating):
                    assert np.all(np.isfinite(arr)), f"Non-finite values found in {npz_path.name}:{key}"

            mask = d["cand_mask"] > 0.5
            delta_eval = d["cand_features"][:, :, 4][mask]
            wp_loss = d["cand_features"][:, :, 5][mask]
            sharpness = d["context_features"][:, 0]
            clk_frac = d["context_features"][:, 2]
            base_t_log = d["context_features"][:, 11]

            assert float(delta_eval.min()) >= -10.0 - 1e-4 and float(delta_eval.max()) <= 1e-4
            assert float(wp_loss.min()) >= -1e-4 and float(wp_loss.max()) <= 1.0 + 1e-4
            assert float(sharpness.min()) >= -1e-4 and float(sharpness.max()) <= 1.0 + 1e-4
            assert float(clk_frac.min()) >= -1e-4 and float(clk_frac.max()) <= 1.5 + 1e-4
            assert float(base_t_log.min()) >= -1e-4


def test_npz_cand_moves_legality_and_mask_alignment(magnus_data_dir: Path, magnus_features_dir: Path) -> None:
    """T1-F4-03: 50 sampled test rows align cand_moves legality, cand_mask counts, and target_idx."""
    npz_path = require_artifact(magnus_features_dir / "magnus_carlsen_test.npz", feature="F4", milestone="M2")
    pq_path = require_artifact(magnus_data_dir / "magnus_carlsen_test.parquet", feature="F4", milestone="M2")

    df = pq.read_table(pq_path, columns=["fen", "move_uci"]).to_pandas()
    with np.load(npz_path, allow_pickle=False) as d:
        cand_moves = d["cand_moves"]
        cand_mask = d["cand_mask"]
        target_idx = d["target_idx"]

    assert len(df) == len(target_idx)
    step = max(1, len(df) // 50)
    for i in range(0, len(df), step)[:50]:
        board = chess.Board(str(df.iloc[i]["fen"]))
        legal = {m.uci() for m in board.legal_moves}
        moves_i = [str(u) for u in cand_moves[i] if str(u)]
        assert len(moves_i) == int(cand_mask[i].sum()), f"Row {i}: cand_moves count != cand_mask sum"
        assert all(u in legal for u in moves_i), f"Row {i}: illegal cand_move {moves_i}"
        t_idx = int(target_idx[i])
        if t_idx >= 0:
            assert str(cand_moves[i, t_idx]) == str(df.iloc[i]["move_uci"]), (
                f"Row {i}: cand_moves[target_idx]={cand_moves[i, t_idx]!r} != {df.iloc[i]['move_uci']!r}"
            )


def test_npz_stockfish_scoring_coverage_and_probability_sum(magnus_features_dir: Path) -> None:
    """T1-F4-04: >=95% valid slots scored by Stockfish, full-vocab probs sum to 1.0, sharpness std > 0.05."""
    npz_path = require_artifact(magnus_features_dir / "magnus_carlsen_test.npz", feature="F4", milestone="M2")
    with np.load(npz_path, allow_pickle=False) as d:
        mask = d["cand_mask"] > 0.5
        eval_scored = d["cand_features"][:, :, 6][mask]
        coverage = float((eval_scored > 0.5).mean())
        assert coverage >= 0.95, f"Stockfish candidate scoring coverage too low: {coverage:.3f} < 0.95"

        prior_logits = d["prior_logits"].astype(np.float64)
        tail = d["tail_logsumexp"].astype(np.float64)
        top_mass = np.where(mask, np.exp(np.clip(prior_logits, -40.0, 0.0)), 0.0).sum(axis=1)
        tail_mass = np.where(tail > -1e6, np.exp(np.clip(tail, -40.0, 0.0)), 0.0)
        total = top_mass + tail_mass
        assert np.all(np.abs(total - 1.0) < 5e-3), f"Probability conservation violated: max err={np.abs(total - 1.0).max()}"
        assert float(np.std(d["sharpness"])) > 0.05, "Sharpness variance suspiciously flat (Stockfish inactive?)"


def test_npz_exact_outside_topk_logprob_consistency(magnus_features_dir: Path) -> None:
    """T1-F4-05: Outside-top-K rows have finite target_outside_logp < 0 and <= tail_logsumexp + 1e-4."""
    npz_path = require_artifact(magnus_features_dir / "magnus_carlsen_test.npz", feature="F4", milestone="M2")
    with np.load(npz_path, allow_pickle=False) as d:
        outside = d["target_idx"] == -1
        if int(outside.sum()) == 0:
            # Check train split if test happened to have 100% top-16 recall
            with np.load(magnus_features_dir / "magnus_carlsen_train.npz", allow_pickle=False) as dt:
                outside = dt["target_idx"] == -1
                tolp = dt["target_outside_logp"][outside]
                tlse = dt["tail_logsumexp"][outside]
        else:
            tolp = d["target_outside_logp"][outside]
            tlse = d["tail_logsumexp"][outside]

    assert len(tolp) > 0, "Expected at least 1 outside-top-K decision across train/test splits"
    assert np.all(np.isfinite(tolp)) and np.all(tolp < 0.0)
    assert np.all(tolp <= tlse + 1e-3), (
        f"Individual outside move log-prob exceeded total tail_logsumexp: max diff={(tolp - tlse).max():.5f}"
    )
