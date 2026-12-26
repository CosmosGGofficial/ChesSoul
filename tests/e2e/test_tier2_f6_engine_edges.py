"""Tier 2 Boundary, Corner & Negative Tests — F6: ChesSoulEngine Boundary & Error Paths."""

from __future__ import annotations

import math

import chess
import numpy as np
import pytest

from tests.e2e.helpers.chess_fixtures import (
    BACK_RANK_MATE_IN_1_FEN,
    FOOLS_MATE_FEN,
    RUY_LOPEZ_12_PLIES,
    STALEMATE_FEN,
    build_long_legal_game_uci,
)
from tests.e2e.helpers.guards import assert_clock_reserve_safe

pytestmark = [pytest.mark.tier2, pytest.mark.f6, pytest.mark.live_model]


def test_engine_extreme_clock_0_5s_and_0_1s_reserve_guard(live_magnus_engine) -> None:
    """T2-F6-01: Extreme 0.5s and 0.1s clocks with 0 inc stay positive, finite, and respect reserve guard."""
    d_half = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        inc_sec=0.0,
        clock_before_sec=0.5,
        opp_clock_sec=60.0,
        reserve_sec=0.3,
        temperature=0.0,
        rng=np.random.default_rng(1),
    )
    assert_clock_reserve_safe(d_half.sampled_think_sec, clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)
    assert_clock_reserve_safe(d_half.median_think_sec, clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)

    d_tenth = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        inc_sec=0.0,
        clock_before_sec=0.1,
        opp_clock_sec=60.0,
        reserve_sec=0.3,
        temperature=0.0,
        rng=np.random.default_rng(2),
    )
    assert math.isfinite(d_tenth.sampled_think_sec) and 0.0 <= d_tenth.sampled_think_sec <= 0.05 + 1e-3
    assert math.isfinite(d_tenth.median_think_sec) and 0.0 <= d_tenth.median_think_sec <= 0.05 + 1e-3


def test_engine_custom_non_startpos_fen_graceful_heuristic_fallback(live_magnus_engine) -> None:
    """T2-F6-02: Non-startpos custom FEN succeeds via fallback prior tag and plays legal move (e1e8 mate)."""
    dec = live_magnus_engine.analyze_position(
        moves_uci=[],
        fen=BACK_RANK_MATE_IN_1_FEN,
        base_sec=180.0,
        clock_before_sec=60.0,
        temperature=0.0,
    )
    board = chess.Board(BACK_RANK_MATE_IN_1_FEN)
    assert chess.Move.from_uci(dec.move_uci) in board.legal_moves
    assert "fallback" in str(dec.prior_used).lower() or "heuristic" in str(dec.prior_used).lower(), (
        f"Expected fallback/heuristic tag in prior_used for custom FEN, got {dec.prior_used!r}"
    )


def test_engine_terminal_checkmate_and_stalemate_handling(live_magnus_engine) -> None:
    """T2-F6-03: Checkmate & stalemate boards raise ValueError cleanly (or return None sentinel) without crash."""
    for label, fen in (("checkmate", FOOLS_MATE_FEN), ("stalemate", STALEMATE_FEN)):
        try:
            dec = live_magnus_engine.analyze_position(
                moves_uci=[],
                fen=fen,
                base_sec=180.0,
                clock_before_sec=60.0,
                temperature=0.0,
            )
        except ValueError:
            continue
        assert dec.move_uci is None, f"Terminal {label} board unexpectedly returned move {dec.move_uci!r}"

    # Verify engine remains completely healthy after terminal calls
    ok = live_magnus_engine.analyze_position(moves_uci=[], base_sec=180.0, clock_before_sec=180.0, temperature=0.0)
    assert chess.Move.from_uci(ok.move_uci) in chess.Board().legal_moves


def test_engine_ply0_ply1_and_long_over_1014_ply_fallback(live_magnus_engine) -> None:
    """T2-F6-04: Plies 0-1 use ~0.8s base pace; >1,014-ply legal game falls back cleanly without OverflowError."""
    for prefix in ([], ["e2e4"]):
        dec = live_magnus_engine.analyze_position(
            moves_uci=prefix,
            base_sec=180.0,
            clock_before_sec=180.0,
            temperature=0.0,
        )
        assert float(dec.base_think_sec) == pytest.approx(0.8, abs=0.25)

    moves_1016, fen_1016 = build_long_legal_game_uci(1016)
    dec_long = live_magnus_engine.analyze_position(
        moves_uci=moves_1016,
        fen=fen_1016,
        base_sec=180.0,
        clock_before_sec=60.0,
        temperature=0.0,
    )
    board_long = chess.Board(fen_1016)
    assert chess.Move.from_uci(dec_long.move_uci) in board_long.legal_moves
    assert "fallback" in str(dec_long.prior_used).lower() or "heuristic" in str(dec_long.prior_used).lower()


def test_engine_clockless_otb_and_berserk_and_negative_temp(live_magnus_engine) -> None:
    """T2-F6-05: Clockless OTB -> unknown bucket; berserk critical clock clamped; negative/high temp handled."""
    d_otb = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=5400.0,
        inc_sec=30.0,
        clock_before_sec=None,
        opp_clock_sec=None,
        temperature=0.0,
    )
    assert d_otb.time_pressure_bucket == "unknown"
    assert math.isfinite(d_otb.median_think_sec) and d_otb.median_think_sec > 0.0

    d_ber = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=90.0,
        inc_sec=0.0,
        clock_before_sec=4.0,
        opp_clock_sec=90.0,
        reserve_sec=0.3,
        temperature=1.5,
        rng=np.random.default_rng(7),
    )
    assert d_ber.time_pressure_bucket == "critical"
    assert_clock_reserve_safe(d_ber.sampled_think_sec, clock_before_sec=4.0, inc_sec=0.0, reserve_sec=0.3)

    # Negative temperature must either clamp to greedy (0.0) or raise ValueError cleanly
    try:
        d_neg = live_magnus_engine.analyze_position(
            moves_uci=RUY_LOPEZ_12_PLIES,
            base_sec=180.0,
            clock_before_sec=120.0,
            temperature=-0.5,
        )
        assert d_neg.move_uci in {c.move_uci for c in d_neg.candidates}
    except ValueError:
        pass


def test_engine_illegal_move_in_prefix_or_empty_allowed_moves(live_magnus_engine) -> None:
    """T2-F6-06: Illegal move in moves_uci or disjoint allowed_moves raises ValueError and leaves engine usable."""
    with pytest.raises(ValueError):
        live_magnus_engine.analyze_position(
            moves_uci=["e2e5"],  # illegal first move
            base_sec=180.0,
            clock_before_sec=180.0,
        )

    with pytest.raises(ValueError):
        live_magnus_engine.analyze_position(
            moves_uci=[],
            base_sec=180.0,
            clock_before_sec=180.0,
            allowed_moves=["a1h8"],  # no legal overlap
        )

    # Engine stays healthy afterward
    ok = live_magnus_engine.analyze_position(moves_uci=[], base_sec=180.0, clock_before_sec=180.0, temperature=0.0)
    assert chess.Move.from_uci(ok.move_uci) in chess.Board().legal_moves
