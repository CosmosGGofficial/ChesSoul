"""Tier 1 Feature Coverage — F7: Authoritative python-chess Compliant UCI Engine (src/uci.py)."""

from __future__ import annotations

import time
from pathlib import Path

import chess
import chess.engine
import pytest

from tests.e2e.helpers.chess_fixtures import RUY_LOPEZ_12_PLIES
from tests.e2e.helpers.guards import require_artifact, require_module
from tests.e2e.helpers.proc_hygiene import scan_stockfish_procs
from tests.e2e.helpers.uci_client import (
    MANAGED_UCI_OPTIONS,
    REQUIRED_UCI_OPTIONS,
    RawUCIClient,
    assert_uci_stdout_hygiene,
    build_uci_command,
    open_python_chess_uci,
    parse_info_string_kv,
)

pytestmark = [pytest.mark.tier1, pytest.mark.f7, pytest.mark.uci, pytest.mark.live_model]


def _uci_cmd(
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
    **kwargs,
) -> list[str]:
    require_module("src.uci", feature="F7", milestone="M3", hint="Implement src/uci.py UCI engine CLI.")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    return build_uci_command(
        venv_python,
        checkpoint=ckpt,
        prior=e2e_prior_override,
        no_stockfish=e2e_no_stockfish,
        **kwargs,
    )


def test_uci_fast_handshake_and_stdout_hygiene(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-01: `uci` -> `uciok` is fast (lazy init, 0 Stockfish before isready) with strict stdout hygiene."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish)
    with RawUCIClient(cmd, cwd=repo_root) as client:
        t0 = time.monotonic()
        client.send("uci")
        lines = client.read_until(lambda ln: ln.strip() == "uciok", timeout=5.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # Cold Python startup + stdlib parse is fast; lazy init avoids loading torch/Allie before isready.
        assert elapsed_ms < 2500.0, f"uci handshake too slow ({elapsed_ms:.0f} ms) — heavy load before isready?"
        assert_uci_stdout_hygiene(lines)
        assert any(ln.startswith("id name ") and "ChesSoul" in ln for ln in lines), f"Missing id name: {lines}"
        assert any(ln.startswith("id author ") and "ChesSoul" in ln for ln in lines), f"Missing id author: {lines}"
        # Lazy load check: 0 Stockfish processes spawned before isready
        pre_sf = scan_stockfish_procs(run_id=client.run_id, pgrp=client.pid)
        assert not pre_sf, f"Stockfish eagerly spawned before isready: {pre_sf}"

        rc = client.quit_and_wait(timeout=5.0, check_leaks=True)
        assert rc == 0, f"UCI exited non-zero on clean quit: rc={rc}"


def test_uci_all_15_required_options_declared_and_valid(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-02: SimpleEngine.popen_uci parses all 15 required options with valid UCI types and no managed clash."""
    cmd = _uci_cmd(venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish)
    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        opts = eng.options
        missing = [name for name in REQUIRED_UCI_OPTIONS if name not in opts]
        assert not missing, f"Missing required UCI options: {missing}. Declared: {sorted(opts.keys())}"

        # No python-chess managed option spuriously declared
        managed_clashes = [k for k in opts if k.lower() in MANAGED_UCI_OPTIONS]
        assert not managed_clashes, f"UCI engine spuriously advertises managed option(s): {managed_clashes}"

        assert opts["ThinkTimeMode"].type == "combo"
        assert set(opts["ThinkTimeMode"].var or ()) >= {"instant", "simulated"}
        assert opts["Temperature"].type == "string", (
            f"Temperature must be `type string` (UCI spin is int-only), got {opts['Temperature'].type!r}"
        )


def test_uci_isready_and_instant_play_via_python_chess(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-03: 4-ply instant play via SimpleEngine returns legal moves, score, WDL (sum=1000), pv, info string."""
    cmd = _uci_cmd(
        venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant"
    )
    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure(
            {
                "ThinkTimeMode": "instant",
                "Temperature": "0.0",
                "Seed": 42,
                "UCI_ShowWDL": True,
                "AllieThreads": 1,
            }
        )
        eng.ping()

        board = chess.Board()
        game_obj = object()
        for ply in range(4):
            res = eng.play(
                board,
                chess.engine.Limit(white_clock=180.0, black_clock=180.0, white_inc=0.0, black_inc=0.0),
                game=game_obj,
                info=chess.engine.INFO_ALL,
            )
            assert res.move is not None and res.move in board.legal_moves, f"Ply {ply}: illegal/None move {res.move}"
            assert "score" in res.info, f"Ply {ply}: missing score in info: {res.info}"
            assert "pv" in res.info and len(res.info["pv"]) >= 1, f"Ply {ply}: missing pv in info"
            assert "wdl" in res.info, f"Ply {ply}: missing wdl in info"
            wdl = res.info["wdl"].pov(board.turn)
            assert wdl.wins + wdl.draws + wdl.losses == 1000, f"WDL does not sum to 1000: {wdl}"
            info_str = str(res.info.get("string") or "")
            kv = parse_info_string_kv(info_str)
            for req_k in ("think_time_sec", "tactical_gate", "sharpness", "expected_cpl", "prior"):
                assert req_k in kv, f"Ply {ply}: info string missing '{req_k}=': {info_str!r}"
            board.push(res.move)


def test_uci_setoption_temperature_seed_reproducibility(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-04: Identical Seed + Temperature=0.7 is reproducible; toggling UseStockfishTactics=false works."""
    cmd = _uci_cmd(
        venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant"
    )
    board = chess.Board()
    for u in RUY_LOPEZ_12_PLIES:
        board.push_uci(u)

    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"ThinkTimeMode": "instant", "Temperature": "0.7", "Seed": 77, "AllieThreads": 1})
        r1 = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), game=object(), info=chess.engine.INFO_ALL)
        eng.configure({"Seed": 77})
        r2 = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), game=object(), info=chess.engine.INFO_ALL)
        assert r1.move is not None and r1.move == r2.move, f"Non-deterministic seeded moves: {r1.move} != {r2.move}"
        kv1 = parse_info_string_kv(str(r1.info.get("string") or ""))
        kv2 = parse_info_string_kv(str(r2.info.get("string") or ""))
        if "think_time_sec" in kv1 and "think_time_sec" in kv2:
            assert float(kv1["think_time_sec"]) == pytest.approx(float(kv2["think_time_sec"]), abs=1e-3)

        eng.configure({"UseStockfishTactics": False})
        r3 = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), game=object(), info=chess.engine.INFO_ALL)
        assert r3.move is not None and r3.move in board.legal_moves


def test_uci_searchmoves_restriction(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-05: `go ... searchmoves a2a3 h2h3` strictly restricts bestmove to the allowed subset."""
    cmd = _uci_cmd(
        venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant"
    )
    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)
        client.send("position startpos")
        client.send("go movetime 1000 searchmoves a2a3 h2h3")
        out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)
        assert_uci_stdout_hygiene(client.all_stdout)
        best_line = out[-1].split()
        assert len(best_line) >= 2 and best_line[1] in {"a2a3", "h2h3"}, (
            f"searchmoves ignored! Got {out[-1]!r}"
        )


def test_uci_quit_exits_zero_with_zero_orphan_stockfish(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T1-F7-06: Clean quit exits 0 within 3s and leaves 0 orphan Stockfish children."""
    cmd = _uci_cmd(
        venv_python, magnus_checkpoint_path, e2e_prior_override, e2e_no_stockfish, think_time_mode="instant"
    )
    client = RawUCIClient(cmd, cwd=repo_root)
    client.send("uci")
    client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
    client.send("isready")
    client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)
    client.send("position startpos moves e2e4 e7e5")
    client.send("go wtime 180000 btime 180000")
    client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)

    t0 = time.monotonic()
    rc = client.quit_and_wait(timeout=3.0, check_leaks=True)
    elapsed = time.monotonic() - t0
    assert rc == 0, f"Expected exit code 0 on quit, got {rc}"
    assert elapsed < 3.5, f"quit took too long: {elapsed:.2f}s"
