"""Tier 2 Boundary, Corner & Negative Tests — F4: Feature Caching Edge & Error Paths."""

from __future__ import annotations

import subprocess
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.e2e.helpers.chess_fixtures import (
    CASTLING_FEN,
    EN_PASSANT_FEN,
    FORCED_SINGLE_MOVE_FEN,
    PROMOTION_FEN,
)
from tests.e2e.helpers.guards import require_module
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier2, pytest.mark.f4]


def test_featurize_empty_parquet_raises_value_error(tmp_path: Path) -> None:
    """T2-F4-01: featurize_parquet raises ValueError cleanly on an empty DECISION_SCHEMA Parquet."""
    dp = require_module("src.dataset_prep", feature="F4", milestone="M1")
    ft = require_module("src.features", feature="F4", milestone="M1")
    priors = require_module("src.priors", feature="F4", milestone="M1")

    empty_pq = tmp_path / "empty.parquet"
    empty_tbl = pa.Table.from_pylist([], schema=dp.DECISION_SCHEMA)
    pq.write_table(empty_tbl, empty_pq)

    with pytest.raises(ValueError):
        ft.featurize_parquet(empty_pq, priors.HeuristicPrior(), annotator=None)


def test_featurize_single_legal_move_forced_position() -> None:
    """T2-F4-02: Position with exactly 1 legal move sets cand_mask.sum()==1, tail<=-1e8, sharpness==0, finite."""
    ft = require_module("src.features", feature="F4", milestone="M1")
    priors = require_module("src.priors", feature="F4", milestone="M1")

    board = chess.Board(FORCED_SINGLE_MOVE_FEN)
    assert board.legal_moves.count() == 1
    unique_uci = next(iter(board.legal_moves)).uci()

    prior_out = priors.HeuristicPrior().predict_topk(
        prefix_uci="", fen=FORCED_SINGLE_MOVE_FEN, white_elo=2800, black_elo=2800, time_control="180+0", clocks=[], top_k=16
    )
    row_meta = {
        "move_uci": unique_uci,
        "ply": 40,
        "has_clock": True,
        "clock_before_sec": 30.0,
        "opp_clock_sec": 30.0,
        "effective_base_sec": 180.0,
        "effective_inc_sec": 0.0,
        "think_time_sec": 0.4,
        "prev_think_time_sec": 1.0,
        "clock_fraction": 30.0 / 180.0,
        "time_pressure_bucket": "pressured",
    }
    feat = ft.compute_position_features(board, prior_out, cand_cp_scores={unique_uci: 0.0}, row_meta=row_meta, top_k=16)
    assert float(feat["cand_mask"].sum()) == 1.0
    assert float(feat["tail_logsumexp"]) <= -1e8
    assert float(feat["sharpness"]) == 0.0
    assert "cand_moves" in feat, "M1 F2d requires `cand_moves` in position feature dict"
    assert str(feat["cand_moves"][0]) == unique_uci
    assert all(str(u) == "" for u in feat["cand_moves"][1:])
    for k, arr in feat.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), f"Non-finite in {k}"


def test_featurize_promotion_and_en_passant_and_castling_ucis() -> None:
    """T2-F4-03: 5-char promotions (e7e8q), en passant captures, and castling UCIs preserved without truncation."""
    ft = require_module("src.features", feature="F4", milestone="M1")
    priors = require_module("src.priors", feature="F4", milestone="M1")
    hp = priors.HeuristicPrior()

    cases = [
        (PROMOTION_FEN, "e7e8q"),
        (EN_PASSANT_FEN, "e5f6"),
        (CASTLING_FEN, "e1g1"),
    ]
    for fen, expected_uci in cases:
        board = chess.Board(fen)
        mv = chess.Move.from_uci(expected_uci)
        assert mv in board.legal_moves
        prior_out = hp.predict_topk(
            prefix_uci="", fen=fen, white_elo=2800, black_elo=2800, time_control="180+0", clocks=[], top_k=16
        )
        # Ensure expected move is included in prior_out for feature inspection
        if expected_uci not in prior_out.moves:
            all_moves = [expected_uci] + prior_out.moves[:15]
            probs = np.full(len(all_moves), 1.0 / len(all_moves), dtype=np.float32)
            logits = np.log(probs).astype(np.float32)
            prior_out = priors.PriorOutput(
                moves=all_moves,
                logits=logits,
                probs=probs,
                tail_logsumexp=-1e9,
                wdl=(0.5, 0.3, 0.2),
                think_time_sec=2.0,
                policy_entropy=1.0,
                top1_top2_margin=0.05,
            )
        row_meta = {
            "move_uci": expected_uci,
            "ply": 12,
            "has_clock": True,
            "clock_before_sec": 120.0,
            "opp_clock_sec": 120.0,
            "effective_base_sec": 180.0,
            "effective_inc_sec": 0.0,
            "think_time_sec": 2.0,
            "prev_think_time_sec": 1.0,
            "clock_fraction": 120.0 / 180.0,
            "time_pressure_bucket": "comfortable",
        }
        feat = ft.compute_position_features(board, prior_out, cand_cp_scores=None, row_meta=row_meta, top_k=16)
        assert "cand_moves" in feat, "M1 F2d requires `cand_moves` array"
        moves_list = [str(u) for u in feat["cand_moves"] if str(u)]
        assert expected_uci in moves_list, f"Special UCI {expected_uci!r} lost/truncated in {moves_list}"
        idx = moves_list.index(expected_uci)
        assert bool(feat["cand_features"][idx, 8] > 0.5) == board.is_capture(mv)
        assert bool(feat["cand_features"][idx, 9] > 0.5) == board.gives_check(mv)
        assert int(feat["cand_move_classes"][idx]) == ft.move_class_id(board, mv)


def test_featurize_clockless_and_zero_clock_extremes() -> None:
    """T2-F4-04: Clockless OTB row -> has_clock==0, bucket==4; 0.5s critical row -> exact clock_fraction & diff."""
    ft = require_module("src.features", feature="F4", milestone="M1")
    priors = require_module("src.priors", feature="F4", milestone="M1")
    board = chess.Board()
    prior_out = priors.HeuristicPrior().predict_topk(
        prefix_uci="", fen=board.fen(), white_elo=2800, black_elo=2800, time_control="180+0", clocks=[], top_k=16
    )

    row_clockless = {
        "move_uci": "e2e4",
        "ply": 10,
        "has_clock": False,
        "clock_before_sec": None,
        "opp_clock_sec": None,
        "effective_base_sec": 5400.0,
        "effective_inc_sec": 30.0,
        "think_time_sec": None,
        "prev_think_time_sec": None,
        "clock_fraction": None,
        "time_pressure_bucket": "unknown",
    }
    f_cl = ft.compute_position_features(board, prior_out, None, row_clockless, top_k=16)
    assert float(f_cl["has_clock"]) == 0.0
    assert int(f_cl["bucket_id"]) == 4
    assert np.all(np.isfinite(f_cl["context_features"]))

    row_crit = {
        "move_uci": "e2e4",
        "ply": 50,
        "has_clock": True,
        "clock_before_sec": 0.5,
        "opp_clock_sec": 180.0,
        "effective_base_sec": 180.0,
        "effective_inc_sec": 0.0,
        "think_time_sec": 0.2,
        "prev_think_time_sec": 0.3,
        "clock_fraction": 0.5 / 180.0,
        "time_pressure_bucket": "critical",
    }
    f_cr = ft.compute_position_features(board, prior_out, None, row_crit, top_k=16)
    assert float(f_cr["has_clock"]) == 1.0
    assert int(f_cr["bucket_id"]) == 3
    assert float(f_cr["context_features"][2]) == pytest.approx(0.5 / 180.0, rel=1e-3)
    assert float(f_cr["context_features"][5]) == pytest.approx(-179.5 / 180.0, rel=2e-2)
    assert float(f_cr["context_features"][6]) == pytest.approx(0.0, abs=1e-5)


def test_featurize_cli_missing_data_dir_or_bad_prior_exits_nonzero(repo_root: Path, venv_python: Path) -> None:
    """T2-F4-05: `python -m src.features` rejects invalid --prior and missing --data-dir with non-zero exit."""
    env, _ = make_tagged_env()
    bad_prior = subprocess.run(
        [str(venv_python), "-m", "src.features", "--data-dir", "/nonexistent/chessoul_dir", "--prior", "bogus"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert bad_prior.returncode != 0
    assert bad_prior.stderr.strip() != ""
