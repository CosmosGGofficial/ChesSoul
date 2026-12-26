"""Tier 2 Boundary, Corner & Negative Tests — F2 (F2a-F2e) Core Fixes Edge Cases."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from tests.e2e.helpers.chess_fixtures import (
    CHESS960_PGN,
    CHESSCOM_SLOW_MOVE1_PGN,
    CORRESPONDENCE_PGN,
    CUSTOM_FEN_PGN,
    QUIET_ENDGAME_FEN,
    SELFPLAY_PGN,
    build_long_legal_game_uci,
)
from tests.e2e.helpers.guards import assert_valid_png, require_module
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier2, pytest.mark.f2]


def test_f2a_gitignore_does_not_ignore_source_or_e2e_tests(repo_root: Path) -> None:
    """T2-F2-01: .gitignore does not over-match source code or E2E test files."""
    for rel in ("src/reranker.py", "tests/e2e/conftest.py", "experiment.py"):
        proc = subprocess.run(
            ["git", "check-ignore", rel],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode != 0, f"Code/test file {rel!r} is erroneously ignored by .gitignore!"


def test_f2b_chesscom_slow_move1_never_marked_berserk(repo_root: Path) -> None:
    """T2-F2-02: Chess.com game spending >45% of clock on move 1 is NEVER falsely flagged as berserk."""
    pp = require_module("src.player_profile", feature="F2b", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2b", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    meta, rows = dp.parse_game_to_decision_rows(CHESSCOM_SLOW_MOVE1_PGN, source="chesscom", profile=profile)
    assert meta is not None and len(rows) >= 2
    assert all(r["is_berserk"] is False for r in rows), "Chess.com game falsely flagged as berserk!"
    assert rows[0]["effective_base_sec"] == pytest.approx(180.0)
    assert rows[0]["effective_inc_sec"] == pytest.approx(0.0)


def test_f2b_filters_chess960_correspondence_custom_fen_selfplay(repo_root: Path) -> None:
    """T2-F2-03: Chess960, correspondence, custom-FEN SetUp, and self-play PGNs are all filtered out."""
    pp = require_module("src.player_profile", feature="F2b", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2b", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    cases = [
        ("chess960", CHESS960_PGN, "lichess"),
        ("correspondence", CORRESPONDENCE_PGN, "lichess"),
        ("custom_fen", CUSTOM_FEN_PGN, "otb"),
        ("selfplay", SELFPLAY_PGN, "lichess"),
    ]
    for label, pgn, src in cases:
        meta, rows = dp.parse_game_to_decision_rows(pgn, source=src, profile=profile)
        assert meta is None and rows == [], f"Invalid PGN {label!r} was not filtered out!"


def test_f2c_custom_non_startpos_fen_rejected_or_fallback() -> None:
    """T2-F2-04: Non-startpos custom FEN raises AllieUnsupportedPositionError (ValueError) or legal fallback."""
    require_module("allie_fast", feature="F2c", milestone="M1")
    priors = require_module("src.priors", feature="F2c", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    board = chess.Board(QUIET_ENDGAME_FEN)
    legal = {m.uci() for m in board.legal_moves}

    try:
        out = prior.predict_topk(
            prefix_uci="",
            fen=QUIET_ENDGAME_FEN,
            white_elo=2800,
            black_elo=2800,
            time_control="180+0",
            clocks=[],
            top_k=16,
        )
    except ValueError:
        return  # Expected AllieUnsupportedPositionError (ValueError subclass)

    # If fallback_on_unsupported defaulted True, returned moves MUST be legal on the custom FEN (never startpos!)
    assert len(out.moves) > 0 and all(m in legal for m in out.moves), (
        f"Custom FEN returned illegal moves from wrong board: {out.moves}"
    )


def test_f2c_over_1014_plies_boundary_handled_safely() -> None:
    """T2-F2-05: Legal 1,016-ply prefix (>1014 limit) raises ValueError or safe fallback without Rust panic."""
    require_module("allie_fast", feature="F2c", milestone="M1")
    priors = require_module("src.priors", feature="F2c", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    moves_1016, fen_1016 = build_long_legal_game_uci(1016)
    legal = {m.uci() for m in chess.Board(fen_1016).legal_moves}

    try:
        out = prior.predict_topk(
            prefix_uci=" ".join(moves_1016),
            fen=fen_1016,
            white_elo=2800,
            black_elo=2800,
            time_control="180+0",
            clocks=None,
            top_k=16,
        )
    except ValueError:
        return

    assert len(out.moves) > 0 and all(m in legal for m in out.moves)


def test_f2d_no_stockfish_sets_eval_scored_zero_and_finite() -> None:
    """T2-F2-06: compute_position_features with cand_cp_scores=None zeroes eval_scored/sharpness & keeps cand_moves."""
    priors = require_module("src.priors", feature="F2d", milestone="M1")
    ft = require_module("src.features", feature="F2d", milestone="M1")

    board = chess.Board()
    prior_out = priors.HeuristicPrior().predict_topk(
        prefix_uci="", fen=board.fen(), white_elo=2800, black_elo=2800, time_control="180+0", clocks=[], top_k=16
    )
    row_meta = {
        "move_uci": "e2e4",
        "ply": 2,
        "has_clock": True,
        "clock_before_sec": 175.0,
        "opp_clock_sec": 178.0,
        "effective_base_sec": 180.0,
        "effective_inc_sec": 0.0,
        "think_time_sec": 5.0,
        "prev_think_time_sec": 2.0,
        "clock_fraction": 175.0 / 180.0,
        "time_pressure_bucket": "comfortable",
    }
    feat = ft.compute_position_features(board, prior_out, cand_cp_scores=None, row_meta=row_meta, top_k=16)
    assert "cand_moves" in feat, "M1 F2d requires compute_position_features to include `cand_moves`"
    assert np.all(feat["cand_features"][:, 6] == 0.0), "eval_scored must be 0.0 when Stockfish absent"
    assert float(feat["sharpness"]) == 0.0
    assert float(feat["context_features"][1]) == 0.0
    for k, arr in feat.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite value in {k}"


def test_f2e_temperature_scaler_tail_math_and_outside_topk_nll() -> None:
    """T2-F2-07: TemperatureScaler conserves full-vocab prob mass=1.0 and computes consistent outside-top-K NLL."""
    rk = require_module("src.reranker", feature="F2e", milestone="M1")
    mt = require_module("src.metrics", feature="F2e", milestone="M1")

    scaler = rk.TemperatureScaler()
    with torch.no_grad():
        scaler.log_temp.fill_(math.log(2.0))  # temp = 2.0
    scaler.eval()

    bsz, k = 6, 16
    g = torch.Generator().manual_seed(99)
    cf = torch.zeros(bsz, k, 10)
    xf = torch.zeros(bsz, 12)
    xf[:, 11] = 1.0
    cm = torch.ones(bsz, k)
    cm[:, -4:] = 0.0
    raw = torch.randn(bsz, k, generator=g) - 1.5
    raw = raw.masked_fill(cm <= 0.5, -1e9)
    # Normalize prior_logits + tail_logsumexp to exact log-probabilities
    tlse = torch.full((bsz,), -2.2)
    full_lse = torch.logaddexp(torch.logsumexp(raw, dim=-1), tlse)
    pl = (raw - full_lse.unsqueeze(-1)).masked_fill(cm <= 0.5, -1e9)
    tlse = tlse - full_lse

    out = scaler(cf, xf, pl, tlse, cm)
    top_mass = (out["cand_probs"] * cm).sum(dim=-1)
    # Tail probability should complement top_mass to 1.0 using either output's tail_log_probs or scaled/unscaled tail
    if "tail_log_probs" in out:
        tail_mass = torch.exp(out["tail_log_probs"])
    elif "tail_logsumexp" in out:
        tail_mass = torch.exp(out["tail_logsumexp"] - out["log_z"])
    else:
        tail_mass = torch.exp(tlse - out["log_z"])
    assert torch.allclose(top_mass + tail_mass, torch.ones_like(top_mass), atol=1e-4), (
        f"TemperatureScaler tail normalization broken: top+tail={(top_mass + tail_mass).tolist()}"
    )

    # Also verify evaluate_predictions handles outside-topK targets with temperature-scaled outputs cleanly
    preds = {k_name: v.detach().numpy() for k_name, v in out.items() if isinstance(v, torch.Tensor)}
    target_idx = np.array([0, 1, 2, -1, -1, 0], dtype=np.int64)
    target_outside = (tlse.numpy() - 1.0).astype(np.float32)
    data = {
        "cand_mask": cm.numpy(),
        "cand_cpl": np.zeros((bsz, k), dtype=np.float32),
        "cand_move_classes": np.zeros((bsz, k), dtype=np.int64),
        "tail_logsumexp": tlse.numpy(),
        "sharpness": np.full(bsz, 0.2, dtype=np.float32),
        "target_idx": target_idx,
        "target_outside_logp": target_outside,
        "target_cpl": np.zeros(bsz, dtype=np.float32),
        "target_move_class": np.zeros(bsz, dtype=np.int64),
        "think_time_sec": np.full(bsz, 2.0, dtype=np.float32),
        "has_clock": np.ones(bsz, dtype=np.float32),
        "bucket_id": np.zeros(bsz, dtype=np.int64),
        "game_id": np.arange(bsz, dtype=np.int64),
    }
    res = mt.evaluate_predictions(preds, data, bootstrap_replicates=10, seed=42)
    assert math.isfinite(res["cross_entropy_nats"]) and res["cross_entropy_nats"] > 0.0


def test_f2e_zero_human_blunder_ratio_and_empty_plot_curves(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T2-F2-08: Zero human blunders with >25% model blunders never reports ratio==1.0; plot.py handles empty curves."""
    mt = require_module("src.metrics", feature="F2e", milestone="M1")
    bsz, k = 10, 4
    cand_probs = np.zeros((bsz, k), dtype=np.float64)
    cand_probs[:, 0] = 0.5
    cand_probs[:, 1] = 0.5  # blunder move (250 cp) has 50% model prob!
    cand_log_probs = np.log(np.clip(cand_probs, 1e-12, 1.0))
    preds = {
        "cand_probs": cand_probs,
        "cand_log_probs": cand_log_probs,
        "base_probs": cand_probs,
        "base_log_probs": cand_log_probs,
        "log_z": np.zeros(bsz),
        "base_log_z": np.zeros(bsz),
        "time_mu": np.ones(bsz),
        "time_log_sigma": np.full(bsz, -0.5),
    }
    cand_cpl = np.zeros((bsz, k), dtype=np.float64)
    cand_cpl[:, 1] = 250.0
    data = {
        "cand_mask": np.ones((bsz, k), dtype=np.float64),
        "cand_cpl": cand_cpl,
        "cand_move_classes": np.zeros((bsz, k), dtype=np.int64),
        "tail_logsumexp": np.full(bsz, -1e9),
        "sharpness": np.full(bsz, 0.2),
        "target_idx": np.zeros(bsz, dtype=np.int64),
        "target_outside_logp": np.full(bsz, -10.0),
        "target_cpl": np.zeros(bsz),  # 0 human blunders!
        "target_move_class": np.zeros(bsz, dtype=np.int64),
        "think_time_sec": np.full(bsz, 2.0),
        "has_clock": np.ones(bsz),
        "bucket_id": np.zeros(bsz, dtype=np.int64),
        "game_id": np.arange(bsz, dtype=np.int64),
    }
    metrics = mt.evaluate_predictions(preds, data, bootstrap_replicates=10, seed=42)
    r100 = metrics["blunder_rate_ratio_100cp"]
    assert r100 is None or (not math.isfinite(float(r100))) or float(r100) > 10.0, (
        f"Zero human blunders with 50% model blunder rate falsely reported blunder_rate_ratio_100cp={r100!r}"
    )

    # Part (b): plot.py handles empty training_curves={} gracefully
    src_info = repo_root / "results" / "dry_run" / "final_info.json"
    if src_info.is_file():
        info_data = json.loads(src_info.read_text(encoding="utf-8"))
        info_data["training_curves"] = {}
        empty_info = tmp_path / "empty_curves_info.json"
        empty_info.write_text(json.dumps(info_data, indent=2), encoding="utf-8")
        fig_dir = tmp_path / "figs_empty"
        env, _ = make_tagged_env()
        proc = subprocess.run(
            [str(venv_python), "plot.py", "--info", str(empty_info), "--out-dir", str(fig_dir)],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"plot.py crashed on empty training_curves:\n{proc.stderr}"
        assert_valid_png(fig_dir / "training_curves.png", min_bytes=2_000, min_width=300, min_height=200)
