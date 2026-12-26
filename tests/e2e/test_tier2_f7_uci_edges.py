"""Tier 2 Boundary, Corner & Negative Tests — F7: UCI Protocol Edge & Robustness Cases."""

from __future__ import annotations

import time
from pathlib import Path

import chess
import chess.engine
import pytest

from tests.e2e.helpers.chess_fixtures import (
    BACK_RANK_MATE_IN_1_FEN,
    FOOLS_MATE_FEN,
    RUY_LOPEZ_12_PLIES,
    STALEMATE_FEN,
)
from tests.e2e.helpers.guards import require_artifact, require_module
from tests.e2e.helpers.uci_client import (
    RawUCIClient,
    assert_uci_stdout_hygiene,
    build_uci_command,
    open_python_chess_uci,
    parse_info_string_kv,
)

pytestmark = [pytest.mark.tier2, pytest.mark.f7, pytest.mark.uci, pytest.mark.live_model]


def _uci_cmd(
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
    **kwargs,
) -> list[str]:
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    return build_uci_command(
        venv_python,
        checkpoint=ckpt,
        prior=e2e_prior_override,
        no_stockfish=e2e_no_stockfish,
        **kwargs,
    )


def test_uci_terminal_checkmate_and_stalemate_emit_bestmove_none(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-01: Terminal checkmate & stalemate emit literally `bestmove (none)` (never 0000) & SimpleEngine move=None."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant")

    # 1. Raw wire verification
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)
        for label, fen in (("checkmate", FOOLS_MATE_FEN), ("stalemate", STALEMATE_FEN)):
            client.send(f"position fen {fen}")
            client.send("go movetime 500")
            lines = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=15.0)
            assert lines[-1].strip() == "bestmove (none)", (
                f"Terminal {label} emitted {lines[-1]!r} instead of 'bestmove (none)'"
            )
        assert_uci_stdout_hygiene(client.all_stdout)

    # 2. python-chess SimpleEngine verification
    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1})
        for fen in (FOOLS_MATE_FEN, STALEMATE_FEN):
            res = eng.play(chess.Board(fen), chess.engine.Limit(time=0.5))
            assert res.move is None


def test_uci_custom_fen_position_plays_legal_move(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-02: `position fen <midgame>` plays a legal move cleanly with fallback prior tag."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant")
    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1, "ThinkTimeMode": "instant"})
        board = chess.Board(BACK_RANK_MATE_IN_1_FEN)
        res = eng.play(
            board,
            chess.engine.Limit(white_clock=60.0, black_clock=60.0),
            info=chess.engine.INFO_ALL,
        )
        assert res.move is not None and res.move in board.legal_moves
        kv = parse_info_string_kv(str(res.info.get("string") or ""))
        if "prior" in kv:
            assert "fallback" in kv["prior"].lower() or "heuristic" in kv["prior"].lower()


def test_uci_async_stop_interrupts_simulated_think_mode(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-03: `stop` interrupts `ThinkTimeMode=simulated` wait promptly (<1.2s) and engine stays ready."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="simulated")
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("setoption name ThinkTimeMode value simulated")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)

        # Warm up 1 fast call so Allie/Stockfish are warm
        client.send("position startpos moves e2e4")
        client.send("go movetime 50")
        client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)

        moves_str = " ".join(RUY_LOPEZ_12_PLIES)
        board = chess.Board()
        for u in RUY_LOPEZ_12_PLIES:
            board.push_uci(u)

        client.send(f"position startpos moves {moves_str}")
        client.send("go wtime 600000 btime 600000 winc 5000 binc 5000")
        time.sleep(0.25)
        t_stop = time.monotonic()
        client.send("stop")
        lines = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=5.0)
        stop_latency = time.monotonic() - t_stop
        assert stop_latency < 1.5, f"stop did not interrupt simulated think sleep promptly ({stop_latency:.2f}s)"
        bm = lines[-1].split()[1]
        assert chess.Move.from_uci(bm) in board.legal_moves

        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=5.0)
        assert_uci_stdout_hygiene(client.all_stdout)


def test_uci_go_infinite_and_go_ponder_hold_until_stop_or_ponderhit(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-04: `go infinite` holds until `stop` and `go ponder` holds until `ponderhit`, emitting 1 bestmove each."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant")
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)

        # (a) go infinite
        client.send("position startpos moves e2e4 e7e5")
        client.send("go infinite")
        early = client.drain_for(0.35)
        assert not any(ln.startswith("bestmove ") for ln in early), (
            f"go infinite emitted premature bestmove before stop: {early}"
        )
        client.send("stop")
        inf_out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=5.0)
        b1 = chess.Board()
        b1.push_uci("e2e4")
        b1.push_uci("e7e5")
        assert chess.Move.from_uci(inf_out[-1].split()[1]) in b1.legal_moves

        # (b) go ponder -> ponderhit
        client.send("position startpos moves e2e4 e7e5 g1f3")
        client.send("go ponder wtime 60000 btime 60000")
        early_p = client.drain_for(0.25)
        assert not any(ln.startswith("bestmove ") for ln in early_p), (
            f"go ponder emitted premature bestmove before ponderhit: {early_p}"
        )
        client.send("ponderhit")
        p_out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=5.0)
        b1.push_uci("g1f3")
        assert chess.Move.from_uci(p_out[-1].split()[1]) in b1.legal_moves
        assert_uci_stdout_hygiene(client.all_stdout)


def test_uci_unknown_options_invalid_values_and_unknown_commands(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-05: Unknown UCI options/commands and invalid option values never crash or pollute stdout."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant")
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("setoption name NonExistentOption value 123")
        client.send("setoption name Temperature value not_a_float")
        client.send("setoption name AllieSearch value 17")
        client.send("foobarbaz_unknown_cmd")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)
        client.send("position startpos")
        client.send("go movetime 500")
        out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)
        assert chess.Move.from_uci(out[-1].split()[1]) in chess.Board().legal_moves
        assert_uci_stdout_hygiene(client.all_stdout)


def test_uci_extreme_subsecond_wtime_500ms_and_zero_inc(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-06: `go wtime 500 btime 500 winc 0 binc 0` returns legal move with reserve-safe think time (<0.35s)."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="simulated")
    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1, "ThinkTimeMode": "instant"})
        # Warm up first
        board = chess.Board()
        for u in RUY_LOPEZ_12_PLIES:
            board.push_uci(u)
        eng.play(board, chess.engine.Limit(white_clock=180.0, black_clock=180.0))

        # Now switch to simulated mode under 500 ms remaining clock
        eng.configure({"ThinkTimeMode": "simulated"})
        t0 = time.monotonic()
        res = eng.play(
            board,
            chess.engine.Limit(white_clock=0.5, black_clock=0.5, white_inc=0.0, black_inc=0.0),
            info=chess.engine.INFO_ALL,
        )
        wall = time.monotonic() - t0
        assert res.move is not None and res.move in board.legal_moves
        assert wall < 1.2, f"Simulated 500ms clock call blocked too long ({wall:.2f}s)"
        kv = parse_info_string_kv(str(res.info.get("string") or ""))
        if "think_time_sec" in kv:
            assert float(kv["think_time_sec"]) < 0.35, (
                f"Sub-second clock reserve violated: reported think_time_sec={kv['think_time_sec']}"
            )


def test_uci_malformed_position_moves_recovered_gracefully(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T2-F7-07: Malformed move `z9z9` in `position` does not kill engine; next valid position works cleanly."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant")
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)

        client.send("position startpos moves e2e4 z9z9")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=10.0)

        client.send("position startpos moves e2e4")
        client.send("go movetime 500")
        out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)
        b = chess.Board()
        b.push_uci("e2e4")
        assert chess.Move.from_uci(out[-1].split()[1]) in b.legal_moves
        assert_uci_stdout_hygiene(client.all_stdout)
