"""Authoritative UCI chess engine interface for ChesSoul (Magnus Carlsen PoC).

Designed for strict python-chess (`SimpleEngine.popen_uci`), Nibbler, CuteChess,
Arena, and En Croissant compatibility:
- Fast `<200 ms` `uci` -> `uciok` handshake (heavy model/Stockfish init deferred to `isready`).
- Strict stdout hygiene: ONLY valid UCI tokens on stdout, flushed per line; all logs/warnings
  on stderr; HuggingFace progress bars disabled.
- Interruptible background search thread supporting `stop`, `ponderhit`, `go infinite`,
  `go ponder`, `searchmoves`, and simulated authentic Magnus think-time delays.
"""

from __future__ import annotations

import os

# Disable HF progress bars before any downstream import can touch stdout/stderr.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import re
import sys
import threading
import time
from typing import Any

import chess
import numpy as np

# Ensure local stderr logging helper never pollutes stdout.
def _log(msg: str) -> None:
    print(f"[chessoul-uci] {msg}", file=sys.stderr, flush=True)


def _emit(line: str) -> None:
    print(line, file=sys.stdout, flush=True)


def _parse_tc(tc_str: str) -> tuple[float, float]:
    raw = (tc_str or "180+0").strip()
    if "+" in raw:
        b_s, i_s = raw.split("+", 1)
    else:
        b_s, i_s = raw, "0"
    try:
        return max(1.0, float(b_s)), max(0.0, float(i_s))
    except ValueError:
        return 180.0, 0.0


def _parse_uci_elo(value: str) -> int | None:
    """Extract numeric rating from UCI_Opponent string (e.g. 'GM 2850 Magnus')."""
    tokens = (value or "").split()
    for tok in tokens:
        if tok.isdigit():
            val = int(tok)
            if 400 <= val <= 4000:
                return val
    return None


class ChesSoulUCIServer:
    """Stateful UCI protocol loop with lazy engine initialization and interruptible search."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.options: dict[str, Any] = {
            "ThinkTimeMode": str(args.think_time_mode),
            "Temperature": str(args.temperature),
            "Seed": int(args.seed),
            "UseStockfishTactics": not bool(args.no_stockfish),
            "StockfishPath": str(args.stockfish or ""),
            "StockfishDepth": int(args.stockfish_depth),
            "StockfishTimeMs": int(args.stockfish_time_ms),
            "AllieSearch": int(args.allie_search),
            "AllieThreads": int(args.allie_threads),
            "PlayerElo": int(args.player_elo),
            "OpponentElo": int(args.opponent_elo),
            "DefaultTimeControl": str(args.default_tc),
            "CheckpointPath": str(args.checkpoint),
            "UCI_ShowWDL": True,
            "UCI_Opponent": "",
        }
        self._prior_override = str(args.prior)
        self._engine: Any | None = None
        self._engine_dirty = True
        self._engine_lock = threading.Lock()

        # Current position state.
        self._start_fen: str | None = None
        self._moves_uci: list[str] = []
        self._position_valid = True
        self._prev_think_sec: float | None = None
        self._rng = np.random.default_rng(int(self.options["Seed"]))

        # Background go worker synchronization.
        self._search_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ponder_release = threading.Event()
        self._search_lock = threading.Lock()

    def _emit_uci_id_and_options(self) -> None:
        _emit("id name ChesSoul Magnus 0.1")
        _emit("id author ChesSoul")
        _emit("option name ThinkTimeMode type combo default instant var instant var simulated")
        _emit(f"option name Temperature type string default {self.options['Temperature']}")
        _emit(f"option name Seed type spin default {self.options['Seed']} min 0 max 2147483647")
        _emit(
            f"option name UseStockfishTactics type check default "
            f"{'true' if self.options['UseStockfishTactics'] else 'false'}"
        )
        _emit(f"option name StockfishPath type string default {self.options['StockfishPath']}")
        _emit(f"option name StockfishDepth type spin default {self.options['StockfishDepth']} min 1 max 24")
        _emit(f"option name StockfishTimeMs type spin default {self.options['StockfishTimeMs']} min 10 max 5000")
        _emit(f"option name AllieSearch type spin default {self.options['AllieSearch']} min 0 max 256")
        _emit(f"option name AllieThreads type spin default {self.options['AllieThreads']} min 1 max 16")
        _emit(f"option name PlayerElo type spin default {self.options['PlayerElo']} min 400 max 4000")
        _emit(f"option name OpponentElo type spin default {self.options['OpponentElo']} min 400 max 4000")
        _emit(f"option name DefaultTimeControl type string default {self.options['DefaultTimeControl']}")
        _emit(f"option name CheckpointPath type string default {self.options['CheckpointPath']}")
        _emit(f"option name UCI_ShowWDL type check default {'true' if self.options['UCI_ShowWDL'] else 'false'}")
        _emit("option name UCI_Opponent type string default none")
        _emit("uciok")

    def _ensure_engine(self) -> Any:
        with self._engine_lock:
            if self._engine is not None and not self._engine_dirty:
                return self._engine
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception:
                    pass
                self._engine = None

            # Lazy import keeps `uci` -> `uciok` well under 200 ms.
            from src.engine import ChesSoulEngine

            sf_path = str(self.options["StockfishPath"]).strip() or None
            search_val = int(self.options["AllieSearch"])
            self._engine = ChesSoulEngine.from_checkpoint(
                self.options["CheckpointPath"],
                prior_name=self._prior_override,
                stockfish_path=sf_path,
                stockfish_depth=int(self.options["StockfishDepth"]),
                stockfish_time_limit=float(self.options["StockfishTimeMs"]) / 1000.0,
                stockfish_threads=1,
                use_stockfish=bool(self.options["UseStockfishTactics"]),
                allie_threads=int(self.options["AllieThreads"]),
                allie_search=search_val,
                player_elo=int(self.options["PlayerElo"]),
                default_opp_elo=int(self.options["OpponentElo"]),
                device="cpu",
            )
            self._engine_dirty = False
            return self._engine

    def _stop_active_search(self) -> None:
        with self._search_lock:
            self._stop_event.set()
            self._ponder_release.set()
            th = self._search_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        with self._search_lock:
            self._search_thread = None

    def _handle_setoption(self, line: str) -> None:
        m = re.match(r"^setoption\s+name\s+(.+?)(?:\s+value\s+(.*))?$", line, flags=re.IGNORECASE)
        if not m:
            return
        name_raw = m.group(1).strip()
        val_raw = (m.group(2) or "").strip()

        # Case-insensitive lookup against declared options.
        key = next((k for k in self.options if k.lower() == name_raw.lower()), None)
        if key is None:
            _log(f"Ignoring unknown option: {name_raw}")
            return

        if key == "ThinkTimeMode":
            if val_raw.lower() in {"instant", "simulated"}:
                self.options[key] = val_raw.lower()
        elif key == "Temperature":
            try:
                t = float(val_raw)
                if 0.0 <= t <= 3.0:
                    self.options[key] = str(t)
            except ValueError:
                _log(f"Ignoring invalid Temperature: {val_raw}")
        elif key == "Seed":
            try:
                seed = int(val_raw)
                self.options[key] = seed
                self._rng = np.random.default_rng(seed)
                self._prev_think_sec = None
            except ValueError:
                _log(f"Ignoring invalid Seed: {val_raw}")
        elif key in {"UseStockfishTactics", "UCI_ShowWDL"}:
            bval = val_raw.lower() in {"true", "1", "yes", "on"}
            if key == "UseStockfishTactics" and self.options[key] != bval:
                self._engine_dirty = True
            self.options[key] = bval
        elif key == "AllieSearch":
            try:
                s = int(val_raw)
                from src.priors import VALID_ALLIE_SEARCH_SIZES

                if s in VALID_ALLIE_SEARCH_SIZES:
                    if self.options[key] != s:
                        self._engine_dirty = True
                    self.options[key] = s
                else:
                    _log(f"Ignoring unsupported AllieSearch: {s}")
            except ValueError:
                _log(f"Ignoring invalid AllieSearch: {val_raw}")
        elif key in {"StockfishDepth", "StockfishTimeMs", "AllieThreads", "PlayerElo", "OpponentElo"}:
            try:
                ival = int(val_raw)
                if self.options[key] != ival:
                    self.options[key] = ival
                    if key != "OpponentElo":
                        self._engine_dirty = True
            except ValueError:
                _log(f"Ignoring invalid int option {key}={val_raw}")
        elif key in {"StockfishPath", "CheckpointPath"}:
            if self.options[key] != val_raw:
                self.options[key] = val_raw
                self._engine_dirty = True
        elif key == "DefaultTimeControl":
            self.options[key] = val_raw
        elif key == "UCI_Opponent":
            self.options[key] = val_raw
            parsed_elo = _parse_uci_elo(val_raw)
            if parsed_elo is not None:
                self.options["OpponentElo"] = parsed_elo

    def _handle_position(self, line: str) -> None:
        tokens = line.split()
        if len(tokens) < 2:
            return
        idx = 1
        start_fen: str | None = None
        if tokens[idx] == "startpos":
            start_fen = None
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_parts: list[str] = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            start_fen = " ".join(fen_parts)
        else:
            _log(f"Unsupported position command: {line}")
            self._position_valid = False
            return

        moves: list[str] = []
        if idx < len(tokens) and tokens[idx] == "moves":
            moves = tokens[idx + 1 :]

        try:
            board = chess.Board() if start_fen is None else chess.Board(start_fen)
            for u in moves:
                mv = chess.Move.from_uci(u)
                if mv not in board.legal_moves:
                    raise ValueError(f"Illegal move {u}")
                board.push(mv)
        except ValueError as exc:
            _log(f"Invalid position/moves ignored: {exc}")
            self._position_valid = False
            return

        prev_len = len(self._moves_uci)
        is_strict_extension = (
            start_fen == self._start_fen
            and len(moves) > prev_len
            and moves[:prev_len] == self._moves_uci
        )
        if not is_strict_extension:
            self._prev_think_sec = None
        self._start_fen = start_fen
        self._moves_uci = moves
        self._position_valid = True

    def _parse_go_params(self, line: str) -> dict[str, Any]:
        tokens = line.split()[1:]
        params: dict[str, Any] = {
            "wtime": None,
            "btime": None,
            "winc": None,
            "binc": None,
            "movetime": None,
            "infinite": False,
            "ponder": False,
            "searchmoves": None,
        }
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in {"wtime", "btime", "winc", "binc", "movetime", "depth", "nodes", "movestogo", "mate"}:
                if i + 1 < len(tokens):
                    try:
                        if tok in params:
                            params[tok] = float(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                    continue
            elif tok == "infinite":
                params["infinite"] = True
            elif tok == "ponder":
                params["ponder"] = True
            elif tok == "searchmoves":
                sm: list[str] = []
                i += 1
                while i < len(tokens) and tokens[i] not in {
                    "wtime", "btime", "winc", "binc", "movetime", "depth", "nodes", "infinite", "ponder", "movestogo", "mate"
                }:
                    sm.append(tokens[i])
                    i += 1
                params["searchmoves"] = sm
                continue
            i += 1
        return params

    def _run_go_worker(self, params: dict[str, Any], start_fen: str | None, moves_uci: list[str]) -> None:
        t_start = time.monotonic()
        try:
            if not self._position_valid:
                _emit("bestmove (none)")
                return

            board = chess.Board() if start_fen is None else chess.Board(start_fen)
            for u in moves_uci:
                board.push_uci(u)
            if board.legal_moves.count() == 0:
                _emit("bestmove (none)")
                return

            engine = self._ensure_engine()
            default_base, default_inc = _parse_tc(str(self.options["DefaultTimeControl"]))
            if board.turn == chess.WHITE:
                my_ms, opp_ms = params["wtime"], params["btime"]
                my_inc_ms = params["winc"]
            else:
                my_ms, opp_ms = params["btime"], params["wtime"]
                my_inc_ms = params["binc"]

            clock_before: float | None = (my_ms / 1000.0) if my_ms is not None else default_base
            opp_clock: float | None = (opp_ms / 1000.0) if opp_ms is not None else clock_before
            inc_sec = (my_inc_ms / 1000.0) if my_inc_ms is not None else default_inc
            eff_base = max(default_base, float(clock_before or default_base))
            temp = float(self.options["Temperature"])

            # Pass explicit startpos or custom fen correctly.
            if start_fen is None:
                w_elo = int(self.options["PlayerElo"]) if board.turn == chess.WHITE else int(self.options["OpponentElo"])
                b_elo = int(self.options["OpponentElo"]) if board.turn == chess.WHITE else int(self.options["PlayerElo"])
                dec = engine.analyze_position(
                    moves_uci=moves_uci,
                    fen=None,
                    white_elo=w_elo,
                    black_elo=b_elo,
                    base_sec=eff_base,
                    inc_sec=inc_sec,
                    clock_before_sec=clock_before,
                    opp_clock_sec=opp_clock,
                    prev_think_sec=self._prev_think_sec,
                    temperature=temp,
                    reserve_sec=0.3,
                    allowed_moves=params["searchmoves"],
                    rng=self._rng,
                )
            else:
                dec = engine.analyze_position(
                    moves_uci=moves_uci,
                    fen=start_fen,
                    base_sec=eff_base,
                    inc_sec=inc_sec,
                    clock_before_sec=clock_before,
                    opp_clock_sec=opp_clock,
                    prev_think_sec=self._prev_think_sec,
                    temperature=temp,
                    reserve_sec=0.3,
                    allowed_moves=params["searchmoves"],
                    rng=self._rng,
                )

            # Convert WDL -> approximate GUI centipawn score and integer permille WDL (sum == 1000).
            w, d, l = dec.wdl
            w_i = int(round(w * 1000.0))
            d_i = int(round(d * 1000.0))
            l_i = 1000 - w_i - d_i
            if l_i < 0:
                d_i = max(0, d_i + l_i)
                l_i = 0
                w_i = 1000 - d_i
            exp_score = max(1e-4, min(1.0 - 1e-4, w + 0.5 * d))
            cp = int(round(max(-9999.0, min(9999.0, -400.0 * np.log10(1.0 / exp_score - 1.0)))))

            elapsed_ms = int(round((time.monotonic() - t_start) * 1000.0))
            wdl_part = f" wdl {w_i} {d_i} {l_i}" if self.options["UCI_ShowWDL"] else ""
            _emit(f"info depth 1 seldepth 1 multipv 1 score cp {cp}{wdl_part} nodes 16 time {elapsed_ms} pv {dec.move_uci}")
            _emit(
                f"info string think_time_sec={dec.sampled_think_sec:.3f} "
                f"median_think_sec={dec.median_think_sec:.3f} "
                f"tactical_gate={dec.tactical_gate:.3f} "
                f"sharpness={dec.sharpness:.3f} "
                f"expected_cpl={dec.expected_cpl:.2f} "
                f"prior_top1={dec.prior_top1_uci} "
                f"override={str(dec.is_tactical_override).lower()} "
                f"prior={dec.prior_used}"
            )

            # Hold for `go infinite` until `stop`, and `go ponder` until `ponderhit` or `stop`.
            if params["infinite"]:
                self._stop_event.wait()
            elif params["ponder"]:
                self._ponder_release.wait()

            # Authentic Magnus think-time wait in simulated mode (interruptible by `stop`).
            if (
                not self._stop_event.is_set()
                and self.options["ThinkTimeMode"] == "simulated"
                and not params["infinite"]
            ):
                target_wait = float(dec.sampled_think_sec)
                if params["movetime"] is not None:
                    target_wait = min(target_wait, max(0.0, params["movetime"] / 1000.0 - 0.05))
                already_spent = time.monotonic() - t_start
                remaining = max(0.0, target_wait - already_spent)
                if remaining > 0.0:
                    self._stop_event.wait(timeout=remaining)

            self._prev_think_sec = float(dec.sampled_think_sec)
            _emit(f"bestmove {dec.move_uci}")
        except Exception as exc:
            _log(f"Error during go: {exc}")
            _emit("bestmove (none)")

    def _handle_go(self, line: str) -> None:
        self._stop_active_search()
        params = self._parse_go_params(line)
        self._stop_event.clear()
        self._ponder_release.clear()
        th = threading.Thread(
            target=self._run_go_worker,
            args=(params, self._start_fen, list(self._moves_uci)),
            daemon=True,
        )
        with self._search_lock:
            self._search_thread = th
        th.start()

    def serve(self) -> int:
        try:
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                cmd = line.split()[0].lower()
                if cmd == "uci":
                    self._emit_uci_id_and_options()
                elif cmd == "isready":
                    self._ensure_engine()
                    _emit("readyok")
                elif cmd == "setoption":
                    self._handle_setoption(line)
                elif cmd == "ucinewgame":
                    self._stop_active_search()
                    self._start_fen = None
                    self._moves_uci = []
                    self._position_valid = True
                    self._prev_think_sec = None
                    self._rng = np.random.default_rng(int(self.options["Seed"]))
                elif cmd == "position":
                    self._stop_active_search()
                    self._handle_position(line)
                elif cmd == "go":
                    self._handle_go(line)
                elif cmd == "stop":
                    self._stop_active_search()
                elif cmd == "ponderhit":
                    self._ponder_release.set()
                elif cmd == "quit":
                    self._stop_active_search()
                    break
                else:
                    _log(f"Ignoring unknown command: {line}")
        finally:
            self._stop_active_search()
            with self._engine_lock:
                if self._engine is not None:
                    self._engine.close()
                    self._engine = None
        return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ChesSoul UCI Chess Engine")
    p.add_argument("--checkpoint", type=str, default="artifacts/magnus_carlsen_v1/chessoul_best.pt")
    p.add_argument("--prior", choices=["auto", "allie22", "heuristic"], default="auto")
    p.add_argument("--no-stockfish", action="store_true")
    p.add_argument("--stockfish", type=str, default="")
    p.add_argument("--stockfish-depth", type=int, default=10)
    p.add_argument("--stockfish-time-ms", type=int, default=60)
    p.add_argument("--allie-search", type=int, default=0)
    p.add_argument("--allie-threads", type=int, default=2)
    p.add_argument("--player-elo", type=int, default=3200)
    p.add_argument("--opponent-elo", type=int, default=3000)
    p.add_argument("--default-tc", type=str, default="180+0")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--think-time-mode", choices=["instant", "simulated"], default="instant")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return ChesSoulUCIServer(args).serve()


if __name__ == "__main__":
    raise SystemExit(main())
