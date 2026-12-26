"""Unit tests for the unified ChesSoulEngine runtime wrapper."""

from __future__ import annotations

import threading
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from src.engine import ChesSoulEngine, TurnDecision
from src.priors import HeuristicPrior
from src.reranker import RerankerConfig, StylePreservingTacticalReranker


def _save_tiny_checkpoint(path: Path) -> Path:
    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    model = StylePreservingTacticalReranker(cfg)
    ckpt = {
        "schema_version": "2.0",
        "config": cfg.to_dict(),
        "state_dict": model.state_dict(),
        "metadata": {"model_name": "chessoul_full"},
        "player_profile": {"player_id": "magnus_carlsen", "default_elo": 3200},
        "prior_config": {"backend": "heuristic", "repo": "heuristic"},
        "stockfish_config": {"enabled": False, "depth": 8, "time_limit": 0.02},
        "feature_stats": {},
        "eval_summary": {},
    }
    torch.save(ckpt, path)
    return path


def _make_engine(tmp_path: Path) -> ChesSoulEngine:
    ckpt = _save_tiny_checkpoint(tmp_path / "tiny_ckpt.pt")
    return ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name="heuristic",
        use_stockfish=False,
        device="cpu",
    )


def test_engine_startpos_opening_and_json_contract(tmp_path: Path) -> None:
    with _make_engine(tmp_path) as eng:
        dec = eng.analyze_position(
            moves_uci=[],
            base_sec=180.0,
            clock_before_sec=180.0,
            temperature=0.0,
            rng=np.random.default_rng(7),
        )
        assert isinstance(dec, TurnDecision)
        assert chess.Move.from_uci(dec.move_uci) in chess.Board().legal_moves
        assert dec.base_think_sec == pytest.approx(0.8, abs=1e-6)
        assert len(dec.candidates) >= 5
        probs = [c.reranked_prob for c in dec.candidates]
        assert probs == sorted(probs, reverse=True)
        payload = dec.to_dict()
        assert payload["move_uci"] == dec.move_uci
        assert len(payload["wdl"]) == 3
        assert sum(payload["wdl"]) == pytest.approx(1.0, abs=1e-3)


def test_engine_reserve_guard_and_allowed_moves(tmp_path: Path) -> None:
    with _make_engine(tmp_path) as eng:
        dec = eng.analyze_position(
            moves_uci=["e2e4", "e7e5"],
            base_sec=180.0,
            inc_sec=0.0,
            clock_before_sec=0.5,
            reserve_sec=0.3,
            temperature=0.0,
            rng=np.random.default_rng(0),
        )
        assert 0.0 <= dec.sampled_think_sec <= 0.2 + 1e-6

        restricted = eng.analyze_position(
            moves_uci=[],
            base_sec=180.0,
            clock_before_sec=120.0,
            allowed_moves=["h2h3"],
            temperature=0.0,
        )
        assert restricted.move_uci == "h2h3"

        with pytest.raises(ValueError, match="no overlap"):
            eng.analyze_position(moves_uci=[], allowed_moves=["e2e5"])


def test_engine_terminal_position_raises_value_error(tmp_path: Path) -> None:
    fools_mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    with _make_engine(tmp_path) as eng:
        with pytest.raises(ValueError, match="Terminal position"):
            eng.analyze_position(fen=fools_mate)


def test_engine_counterfactual_sweep_and_thread_safety(tmp_path: Path) -> None:
    with _make_engine(tmp_path) as eng:
        sweep = eng.counterfactual_clock_sweep(
            moves_uci=["e2e4", "c7c5"],
            base_sec=180.0,
            clock_values=(180.0, 4.0),
            temperature=0.0,
        )
        assert len(sweep) == 2
        assert sweep[0]["time_pressure_bucket"] == "comfortable"
        assert sweep[1]["time_pressure_bucket"] == "critical"

        errors: list[Exception] = []
        results: list[str] = []
        lock = threading.Lock()

        def worker(seed: int) -> None:
            try:
                d = eng.analyze_position(
                    moves_uci=["e2e4", "e7e5"],
                    base_sec=180.0,
                    clock_before_sec=90.0,
                    temperature=0.6,
                    rng=np.random.default_rng(seed),
                )
                with lock:
                    results.append(d.move_uci)
            except Exception as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        assert not errors
        assert len(results) == 4


def test_engine_custom_fen_and_closed_guard(tmp_path: Path) -> None:
    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    model = StylePreservingTacticalReranker(cfg)
    eng = ChesSoulEngine(model=model, prior=HeuristicPrior(), annotator=None, top_k=16)
    endgame_fen = "8/5pk1/6p1/8/3K4/8/5PPP/8 w - - 0 40"
    dec = eng.analyze_position(fen=endgame_fen, base_sec=180.0, clock_before_sec=60.0, temperature=0.0)
    assert chess.Move.from_uci(dec.move_uci) in chess.Board(endgame_fen).legal_moves
    eng.close()
    with pytest.raises(RuntimeError, match="closed"):
        eng.analyze_position(fen=endgame_fen)


def test_engine_stockfish_score_cache_deduplicates_calls() -> None:
    class _CountingAnnotator:
        def __init__(self) -> None:
            self.calls = 0

        def score_candidates(self, board: chess.Board, moves: list[str]) -> dict[str, float]:
            self.calls += 1
            return {m: -float(i) for i, m in enumerate(moves)}

        def close(self) -> None:
            pass

    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    ann = _CountingAnnotator()
    with ChesSoulEngine(model=StylePreservingTacticalReranker(cfg), prior=HeuristicPrior(), annotator=ann, top_k=16) as eng:
        d1 = eng.analyze_position(moves_uci=["e2e4", "e7e5"], base_sec=180.0, clock_before_sec=120.0, temperature=0.8, rng=np.random.default_rng(7))
        d2 = eng.analyze_position(moves_uci=["e2e4", "e7e5"], base_sec=180.0, clock_before_sec=120.0, temperature=0.8, rng=np.random.default_rng(7))
        assert ann.calls == 1
        assert d1.move_uci == d2.move_uci
        assert d1.sampled_think_sec == pytest.approx(d2.sampled_think_sec, abs=1e-9)
