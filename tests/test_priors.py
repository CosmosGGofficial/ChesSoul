"""Unit tests for frozen priors including sanitize_time_control and Allie22Prior CPU invariants."""

from __future__ import annotations

import math

import chess
import pytest

from src.priors import (
    Allie22Prior,
    AllieUnsupportedPositionError,
    HeuristicPrior,
    sanitize_time_control,
)


def test_sanitize_time_control() -> None:
    assert sanitize_time_control(None) is None
    assert sanitize_time_control("-") is None
    assert sanitize_time_control("?") is None
    assert sanitize_time_control("180") == (180, 0)
    assert sanitize_time_control("180+2") == (180, 2)
    assert sanitize_time_control("40/5400+30:1800+30") == (5400, 30)
    assert sanitize_time_control("1/86400") is None
    assert sanitize_time_control((300, 3)) == (300, 3)


def test_heuristic_prior_exact_all_move_logprobs() -> None:
    board = chess.Board()
    out = HeuristicPrior().predict_topk(
        prefix_uci="",
        fen=board.fen(),
        white_elo=2800,
        black_elo=2800,
        time_control="180+0",
        clocks=[],
        top_k=10,
    )
    assert out.all_move_logprobs is not None
    assert len(out.all_move_logprobs) == board.legal_moves.count()
    outside = sum(math.exp(lp) for m, lp in out.all_move_logprobs.items() if m not in out.moves)
    assert abs(math.log(outside) - out.tail_logsumexp) < 1e-5


def test_allie22_prior_validation_and_fallback() -> None:
    with pytest.raises(ValueError):
        Allie22Prior(search=10, threads=1, spin=0.0)

    prior = Allie22Prior(search=0, threads=1, spin=0.0, fallback_on_unsupported=False)
    custom_fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
    with pytest.raises(AllieUnsupportedPositionError):
        prior.predict_topk(
            prefix_uci="",
            fen=custom_fen,
            white_elo=2800,
            black_elo=2800,
            time_control="180+0",
            clocks=[],
            top_k=10,
        )

    fb = Allie22Prior(search=0, threads=1, spin=0.0, fallback_on_unsupported=True)
    out = fb.predict_topk(
        prefix_uci="",
        fen=custom_fen,
        white_elo=2800,
        black_elo=2800,
        time_control="180+0",
        clocks=[],
        top_k=10,
    )
    legal = {m.uci() for m in chess.Board(custom_fen).legal_moves}
    assert len(out.moves) > 0 and all(m in legal for m in out.moves)
