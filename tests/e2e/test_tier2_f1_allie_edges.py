"""Tier 2 Boundary, Corner & Negative Tests — F1: Allie 2.2 CPU Edge & Error Paths."""

from __future__ import annotations

import math
import time

import chess
import pytest

from tests.e2e.helpers.chess_fixtures import (
    FOOLS_MATE_FEN,
    FOOLS_MATE_MOVES,
    RUY_LOPEZ_12_PLIES,
    build_fen_after_moves,
)
from tests.e2e.helpers.guards import require_module

pytestmark = [pytest.mark.tier2, pytest.mark.f1]


def test_allie_invalid_search_budget_rejected() -> None:
    """T2-F1-01: Invalid search budgets (10, -1) are rejected immediately with ValueError."""
    require_module("allie_fast", feature="F1", milestone="M1", hint="Build rust/allie-fast in M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")

    for bad_search in (10, -1, 17):
        with pytest.raises(ValueError):
            priors.Allie22Prior(search=bad_search, threads=1, spin=0.0)


def test_allie_clocks_length_mismatch_handled_or_rejected() -> None:
    """T2-F1-02: Trailing clock mismatch (len(clocks) > len(moves)) slices cleanly or raises ValueError."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    prefix = ["e2e4", "e7e5"]
    fen = build_fen_after_moves(prefix)
    board = chess.Board(fen)
    legal = {m.uci() for m in board.legal_moves}

    try:
        out = prior.predict_topk(
            prefix_uci=" ".join(prefix),
            fen=fen,
            white_elo=2800,
            black_elo=2800,
            time_control="180+0",
            clocks=[180.0, 180.0, 179.0],
            top_k=16,
        )
    except ValueError:
        return  # Explicit deterministic rejection is valid

    assert len(out.moves) > 0 and all(m in legal for m in out.moves)


def test_allie_ply0_and_ply1_boundary_behavior() -> None:
    """T2-F1-03: Ply 0 (startpos) and ply 1 return full-vocab normalized legal distributions & finite think time."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    for prefix, clocks in (([], []), (["e2e4"], [180.0])):
        fen = build_fen_after_moves(prefix)
        board = chess.Board(fen)
        legal = {m.uci() for m in board.legal_moves}
        out = prior.predict_topk(
            prefix_uci=" ".join(prefix),
            fen=fen,
            white_elo=2850,
            black_elo=2800,
            time_control="180+0",
            clocks=clocks,
            top_k=16,
        )
        assert len(out.moves) == min(16, len(legal))
        assert all(m in legal for m in out.moves)
        mass = float(out.probs.sum()) + (math.exp(out.tail_logsumexp) if out.tail_logsumexp > -1e6 else 0.0)
        assert abs(mass - 1.0) < 1e-3
        if out.think_time_sec is not None:
            assert math.isfinite(out.think_time_sec) and out.think_time_sec >= 0.0


def test_allie_extreme_elos_and_clockless_no_stall() -> None:
    """T2-F1-04: Extreme Elos (800 vs 3400) with all-None clocks avoid slow _clocks() stall (<500 ms warm)."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    # Warm up once
    fen = build_fen_after_moves(RUY_LOPEZ_12_PLIES)
    prefix = " ".join(RUY_LOPEZ_12_PLIES)
    prior.predict_topk(
        prefix_uci=prefix,
        fen=fen,
        white_elo=2500,
        black_elo=2500,
        time_control="180+0",
        clocks=[180.0] * len(RUY_LOPEZ_12_PLIES),
        top_k=16,
    )

    t0 = time.perf_counter()
    out = prior.predict_topk(
        prefix_uci=prefix,
        fen=fen,
        white_elo=800,
        black_elo=3400,
        time_control="180+0",
        clocks=[None] * len(RUY_LOPEZ_12_PLIES),
        top_k=16,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, (
        f"Clockless Allie call stalled ({elapsed_ms:.1f} ms >= 500 ms) — likely autoregressive _clocks() bug!"
    )
    assert len(out.moves) > 0 and abs(sum(out.wdl) - 1.0) < 1e-2


def test_allie_terminal_checkmate_position_raises_cleanly() -> None:
    """T2-F1-05: Fool's Mate terminal checkmate (0 legal moves) raises ValueError cleanly without Rust panic."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    with pytest.raises(ValueError):
        prior.predict_topk(
            prefix_uci=" ".join(FOOLS_MATE_MOVES),
            fen=FOOLS_MATE_FEN,
            white_elo=2500,
            black_elo=2500,
            time_control="180+0",
            clocks=[180.0, 180.0, 179.0, 178.0],
            top_k=16,
        )
