"""Tier 1 Feature Coverage — F2 (F2a-F2e): Git Hygiene & Core Pipeline/Prior/Feature/Model/Plot Fixes."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from tests.e2e.helpers.chess_fixtures import (
    CHESSCOM_ECOUR_NO_OPENING_PGN,
    LICHESS_BERSERK_PGN,
    RUY_LOPEZ_5_PLIES,
    build_fen_after_moves,
)
from tests.e2e.helpers.guards import (
    assert_clock_reserve_safe,
    assert_valid_png,
    require_artifact,
    require_module,
)
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier1, pytest.mark.f2]


def test_f2a_gitignore_ignores_agents_and_large_data(repo_root: Path) -> None:
    """T1-F2-01: .gitignore ignores .agents/, raw/processed data, and results artifacts."""
    for rel in (".agents/test.md", "data/raw/sample.pgn", "data/processed/sample.parquet", "results/run/out.npz"):
        proc = subprocess.run(
            ["git", "check-ignore", "-v", rel],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0, f"Path {rel!r} is NOT ignored by .gitignore (rc={proc.returncode})"


def test_f2b_player_agnostic_ingestion_and_ecourl_opening(tmp_path: Path) -> None:
    """T1-F2-02: Non-Magnus PlayerProfile parses Chess.com ECOUrl fallback opening and writes DECISION_SCHEMA."""
    pp = require_module("src.player_profile", feature="F2b", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2b", milestone="M1")

    profile = pp.PlayerProfile(
        player_id="hikaru_test",
        display_name="Hikaru Nakamura",
        chesscom_usernames=["Hikaru"],
    )
    meta, rows = dp.parse_game_to_decision_rows(CHESSCOM_ECOUR_NO_OPENING_PGN, source="chesscom", profile=profile)
    assert meta is not None and len(rows) >= 3
    assert all(r["player_id"] == "hikaru_test" for r in rows)
    opening_val = str(rows[0].get("opening") or "")
    assert "sicilian" in opening_val.lower() and "najdorf" in opening_val.lower(), (
        f"Expected ECOUrl slug fallback in `opening`, got {opening_val!r}"
    )
    # 1. e4 (2:59.5), 2. Nf3 (2:58.0) -> ply 2 think = 1.5s
    assert rows[0]["think_time_sec"] == pytest.approx(1.5, abs=0.05)

    manifest = dp.build_dataset_splits([(meta, rows)], profile, tmp_path)
    table = pq.read_table(manifest["files"]["all"])
    assert table.schema.equals(dp.DECISION_SCHEMA)


def test_f2b_clockless_otb_unknown_bucket_and_lichess_berserk(repo_root: Path) -> None:
    """T1-F2-03: Clockless OTB rows stay strictly 'unknown' (never 'comfortable'); Lichess berserk detected."""
    pp = require_module("src.player_profile", feature="F2b", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2b", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    otb_rows = []
    for pgn_text, tc_ov in dp.iter_otb_pgns(repo_root / "tests" / "fixtures" / "sample_otb.pgn"):
        meta, rows = dp.parse_game_to_decision_rows(pgn_text, source="otb", profile=profile, time_class_override=tc_ov)
        if meta is not None:
            otb_rows.extend(rows)
    assert len(otb_rows) > 0
    for r in otb_rows:
        assert r["has_clock"] is False
        assert r["clock_before_sec"] is None, f"Clockless OTB leaked clock_before_sec={r['clock_before_sec']}"
        assert r["clock_fraction"] is None, f"Clockless OTB leaked clock_fraction={r['clock_fraction']}"
        assert r["time_pressure_bucket"] == "unknown", (
            f"Clockless OTB leaked into bucket {r['time_pressure_bucket']!r} instead of 'unknown'"
        )

    b_meta, b_rows = dp.parse_game_to_decision_rows(LICHESS_BERSERK_PGN, source="lichess", profile=profile)
    assert b_meta is not None and len(b_rows) >= 2
    assert b_rows[0]["is_berserk"] is True
    assert b_rows[0]["effective_base_sec"] == pytest.approx(90.0)
    assert b_rows[0]["effective_inc_sec"] == pytest.approx(0.0)
    assert b_rows[0]["think_time_sec"] == pytest.approx(2.0)


def test_f2c_allie_tc_sanitizer_and_exact_tail_logprobs() -> None:
    """T1-F2-04: Allie22Prior sanitizes multi-stage OTB/simple/None TCs and returns exact all_move_logprobs."""
    require_module("allie_fast", feature="F2c", milestone="M1", hint="Install allie-fast via scripts/install_allie_cpu.sh")
    priors = require_module("src.priors", feature="F2c", milestone="M1")

    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)
    fen = build_fen_after_moves(RUY_LOPEZ_5_PLIES)
    prefix = " ".join(RUY_LOPEZ_5_PLIES)

    for tc in ("40/5400+30:1800+30", "180", "180+2", None):
        out = prior.predict_topk(
            prefix_uci=prefix,
            fen=fen,
            white_elo=2830,
            black_elo=2800,
            time_control=tc,
            clocks=[180.0, 180.0, 179.0, 178.0, 177.0] if tc is not None else None,
            top_k=10,
        )
        assert len(out.moves) == 10
        all_lp = getattr(out, "all_move_logprobs", None)
        assert isinstance(all_lp, dict) and len(all_lp) > 10, "Missing full all_move_logprobs dict"
        outside_mass = sum(math.exp(lp) for m, lp in all_lp.items() if m not in out.moves)
        expected_tail = math.log(max(outside_mass, 1e-30))
        assert abs(expected_tail - out.tail_logsumexp) < 1e-2, (
            f"Tail mismatch for TC={tc}: all_move_logprobs tail={expected_tail:.4f} vs {out.tail_logsumexp:.4f}"
        )


def test_f2d_parallel_featurization_cand_moves_and_manifest(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T1-F2-05: `python -m src.features` persists 21 NPZ arrays (including cand_moves) + feature_manifest.json."""
    pp = require_module("src.player_profile", feature="F2d", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2d", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    games = []
    for pgn_text, tc_ov in dp.iter_otb_pgns(repo_root / "tests" / "fixtures" / "sample_otb.pgn"):
        meta, rows = dp.parse_game_to_decision_rows(pgn_text, source="otb", profile=profile, time_class_override=tc_ov)
        if meta is not None:
            games.append((meta, rows))
    data_dir = tmp_path / "data"
    dp.build_dataset_splits(games, profile, data_dir)

    feat_dir = tmp_path / "features"
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [
            str(venv_python),
            "-m",
            "src.features",
            "--data-dir",
            str(data_dir),
            "--player-id",
            "magnus_carlsen",
            "--prior",
            "heuristic",
            "--depth",
            "6",
            "--time-limit",
            "0.02",
            "--threads",
            "1",
            "--max-rows",
            "12",
            "--out-dir",
            str(feat_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"src.features CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    manifest_path = require_artifact(
        feat_dir / "feature_manifest.json",
        feature="F2d",
        milestone="M1",
        hint="src/features.py must emit feature_manifest.json sidecar.",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["player_id"] == "magnus_carlsen"
    assert manifest["prior_name"] == "heuristic_prior"
    assert manifest["stockfish_enabled"] is True

    for split in ("train", "val", "test"):
        npz_path = feat_dir / f"magnus_carlsen_{split}.npz"
        assert npz_path.is_file(), f"Missing NPZ split {npz_path}"
        with np.load(npz_path, allow_pickle=False) as d:
            assert "cand_moves" in d.files, f"NPZ {npz_path} missing 21st array `cand_moves`"
            cand_moves = d["cand_moves"]
            cand_mask = d["cand_mask"]
            assert cand_moves.ndim == 2 and cand_moves.shape == cand_mask.shape
            assert cand_moves.dtype.kind == "U", f"cand_moves must be unicode string dtype, got {cand_moves.dtype}"
            pq_df = pq.read_table(data_dir / f"magnus_carlsen_{split}.parquet").to_pandas().iloc[: len(cand_moves)]
            assert manifest["splits"][split] == len(cand_moves)
            for i in range(len(cand_moves)):
                board = chess.Board(pq_df.iloc[i]["fen"])
                legal = {m.uci() for m in board.legal_moves}
                non_empty = [str(u) for u in cand_moves[i] if str(u)]
                assert len(non_empty) == int(cand_mask[i].sum())
                assert all(u in legal for u in non_empty), f"Illegal cand_move on row {i}: {non_empty}"


def test_f2e_reranker_invariants_and_simulate_turn_median() -> None:
    """T1-F2-06: Reranker zero-init/equivariance hold and simulate_turn returns median_think_sec + reserve guard."""
    rk = require_module("src.reranker", feature="F2e", milestone="M1")
    ft = require_module("src.features", feature="F2e", milestone="M1")

    model = rk.StylePreservingTacticalReranker(rk.RerankerConfig(dropout=0.0))
    model.eval()
    g = torch.Generator().manual_seed(11)
    cf = torch.randn(2, 16, ft.CAND_FEAT_DIM, generator=g)
    xf = torch.randn(2, ft.CTX_FEAT_DIM, generator=g)
    xf[:, 11] = torch.tensor([1.2, 0.8])
    cm = torch.ones(2, 16)
    cm[:, -4:] = 0.0
    pl = torch.randn(2, 16, generator=g).masked_fill(cm <= 0.5, -1e9)
    tlse = torch.tensor([-2.5, -3.0])

    out = model(cf, xf, pl, tlse, cm, torch.ones(2, dtype=torch.long))
    assert torch.allclose(out["cand_probs"], out["base_probs"], atol=1e-5)
    top_mass = (out["cand_probs"] * cm).sum(dim=-1)
    tail_mass = torch.exp(tlse - out["log_z"])
    assert torch.allclose(top_mass + tail_mass, torch.ones_like(top_mass), atol=1e-5)

    sim = model.simulate_turn(
        cand_moves=[f"m{i}" for i in range(12)],
        cand_features=cf[0].numpy(),
        context_features=xf[0].numpy(),
        prior_logits=pl[0].numpy(),
        tail_logsumexp=float(tlse[0].item()),
        cand_mask=cm[0].numpy(),
        cand_cpl=np.linspace(0.0, 150.0, 16),
        clock_before_sec=60.0,
        player_id=1,
        temperature=0.0,
        rng=np.random.default_rng(7),
    )
    assert "median_think_sec" in sim, "M1 F2e requires simulate_turn() to return `median_think_sec`"
    assert_clock_reserve_safe(sim["median_think_sec"], clock_before_sec=60.0, inc_sec=0.0, reserve_sec=0.3)
    assert_clock_reserve_safe(sim["sampled_think_sec"], clock_before_sec=60.0, inc_sec=0.0, reserve_sec=0.3)
    expected_med = min(math.expm1(sim["time_mu"]), 60.0 - 0.3, 60.0 * 0.45)
    assert sim["median_think_sec"] == pytest.approx(max(0.05, expected_med), rel=0.05)


def test_f2e_experiment_epoch0_threads_and_v2_checkpoint(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T1-F2-07: experiment.py supports --torch-threads, epoch-0 baseline, and v2.0 checkpoint schema."""
    out_dir = tmp_path / "exp_dry"
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [
            str(venv_python),
            "experiment.py",
            "--mode",
            "dry-run",
            "--n-games",
            "60",
            "--plies-per-game",
            "16",
            "--epochs",
            "6",
            "--bootstrap-replicates",
            "20",
            "--torch-threads",
            "1",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"experiment.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    info = json.loads((out_dir / "final_info.json").read_text(encoding="utf-8"))
    base_val = info["models"]["base_prior"]["val_metrics"]["cross_entropy_nats"]
    temp_val = info["models"]["temp_scaled_prior"]["val_metrics"]["cross_entropy_nats"]
    assert temp_val <= base_val + 1e-4, f"Epoch-0 baseline failed: temp_val={temp_val:.5f} > base_val={base_val:.5f}"

    ckpt = torch.load(out_dir / "chessoul_best.pt", map_location="cpu", weights_only=False)
    assert ckpt.get("schema_version") == "2.0", f"Expected checkpoint v2.0, got {ckpt.get('schema_version')!r}"
    for key in ("config", "state_dict", "metadata", "player_profile", "prior_config", "stockfish_config", "feature_stats", "eval_summary"):
        assert key in ckpt, f"Checkpoint v2.0 missing required key {key!r}"


def test_f2e_plot_generates_4_valid_pngs_from_final_info(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T1-F2-08: plot.py generates all 4 diagnostic PNGs (>5 KB, valid header) from final_info.json."""
    # Generate a quick dry-run final_info.json or use baseline results/dry_run/final_info.json
    src_info = repo_root / "results" / "dry_run" / "final_info.json"
    if not src_info.is_file():
        env, _ = make_tagged_env()
        subprocess.run(
            [
                str(venv_python),
                "experiment.py",
                "--mode",
                "dry-run",
                "--n-games",
                "40",
                "--plies-per-game",
                "14",
                "--epochs",
                "4",
                "--bootstrap-replicates",
                "10",
                "--out-dir",
                str(tmp_path / "exp"),
            ],
            cwd=str(repo_root),
            env=env,
            check=True,
            timeout=90,
        )
        src_info = tmp_path / "exp" / "final_info.json"

    fig_dir = tmp_path / "figures"
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [str(venv_python), "plot.py", "--info", str(src_info), "--out-dir", str(fig_dir)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"plot.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    for fname in (
        "model_comparison.png",
        "time_trouble_calibration.png",
        "think_time_pacing.png",
        "training_curves.png",
    ):
        assert_valid_png(fig_dir / fname, min_bytes=5_000, min_width=400, min_height=250)
