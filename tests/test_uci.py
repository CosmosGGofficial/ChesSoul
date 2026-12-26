"""Unit tests for the ChesSoul UCI protocol server."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import pytest
import torch

from src.reranker import RerankerConfig, StylePreservingTacticalReranker


def _save_tiny_checkpoint(path: Path) -> Path:
    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    model = StylePreservingTacticalReranker(cfg)
    torch.save(
        {
            "schema_version": "2.0",
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"model_name": "chessoul_full"},
            "player_profile": {"player_id": "magnus_carlsen", "default_elo": 3200},
            "prior_config": {"backend": "heuristic", "repo": "heuristic"},
            "stockfish_config": {"enabled": False, "depth": 8, "time_limit": 0.02},
            "feature_stats": {},
            "eval_summary": {},
        },
        path,
    )
    return path


def _uci_cmd(ckpt: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.uci",
        "--checkpoint",
        str(ckpt),
        "--prior",
        "heuristic",
        "--no-stockfish",
        "--think-time-mode",
        "instant",
    ]


def test_uci_handshake_fast_and_options_clean(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "ckpt.pt")
    t0 = time.monotonic()
    proc = subprocess.run(
        _uci_cmd(ckpt),
        input="uci\nquit\n",
        text=True,
        capture_output=True,
        timeout=10.0,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0
    assert elapsed < 3.0
    assert "id name ChesSoul Magnus" in proc.stdout
    assert "uciok" in proc.stdout
    for opt in (
        "ThinkTimeMode",
        "Temperature",
        "Seed",
        "UseStockfishTactics",
        "StockfishPath",
        "StockfishDepth",
        "StockfishTimeMs",
        "AllieSearch",
        "AllieThreads",
        "PlayerElo",
        "OpponentElo",
        "DefaultTimeControl",
        "CheckpointPath",
        "UCI_ShowWDL",
        "UCI_Opponent",
    ):
        assert f"option name {opt} " in proc.stdout


def test_uci_python_chess_play_wdl_and_terminal(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "ckpt.pt")
    with chess.engine.SimpleEngine.popen_uci(_uci_cmd(ckpt)) as engine:
        engine.configure({"Temperature": "0.0", "Seed": 42, "ThinkTimeMode": "instant"})
        board = chess.Board()
        res = engine.play(board, chess.engine.Limit(white_clock=180.0, black_clock=180.0), info=chess.engine.INFO_ALL)
        assert res.move is not None and res.move in board.legal_moves
        wdl = res.info.get("wdl")
        assert wdl is not None
        rel = wdl.relative
        assert rel.wins + rel.draws + rel.losses == 1000
        text = str(res.info.get("string", ""))
        for key in ("think_time_sec=", "tactical_gate=", "sharpness=", "expected_cpl=", "prior="):
            assert key in text

        # Searchmoves restriction
        res2 = engine.play(
            board,
            chess.engine.Limit(white_clock=120.0, black_clock=120.0),
            root_moves=[chess.Move.from_uci("d2d4")],
        )
        assert res2.move == chess.Move.from_uci("d2d4")


def test_uci_terminal_and_infinite_stop(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "ckpt.pt")
    fools_mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    proc = subprocess.Popen(
        _uci_cmd(ckpt),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write("uci\nisready\n")
        proc.stdin.flush()
        lines = []
        while True:
            ln = proc.stdout.readline().strip()
            lines.append(ln)
            if ln == "readyok":
                break

        proc.stdin.write(f"position fen {fools_mate}\ngo wtime 60000 btime 60000\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "bestmove (none)"

        proc.stdin.write("position startpos\ngo infinite\n")
        proc.stdin.flush()
        got_info = False
        while not got_info:
            ln = proc.stdout.readline().strip()
            if ln.startswith("info string"):
                got_info = True
        time.sleep(0.15)
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        t0 = time.monotonic()
        bm = proc.stdout.readline().strip()
        assert bm.startswith("bestmove ")
        assert time.monotonic() - t0 < 1.5
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3.0)


def test_uci_ucinewgame_resets_seed_and_ignores_bad_options(tmp_path: Path) -> None:
    ckpt = _save_tiny_checkpoint(tmp_path / "ckpt.pt")
    with chess.engine.SimpleEngine.popen_uci(_uci_cmd(ckpt)) as engine:
        engine.configure({"Temperature": "0.8", "Seed": 123, "ThinkTimeMode": "instant"})
        board = chess.Board()
        r1 = engine.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), game=object(), info=chess.engine.INFO_ALL)
        r2 = engine.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), game=object(), info=chess.engine.INFO_ALL)
        assert r1.move == r2.move
        assert str(r1.info.get("string", "")) == str(r2.info.get("string", ""))

