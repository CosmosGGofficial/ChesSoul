"""Zero-CDN local Web UI and REST API server for playing ChesSoul (Magnus Carlsen PoC).

Run:
    python -m src.web_app --checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt \
        --eval-dir artifacts/magnus_carlsen_v1 --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
import io
import json
import math
import signal
import sys
import threading
import urllib.parse
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np

from src.engine import ChesSoulEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_STATIC_FILES: dict[str, tuple[str, str]] = {
    "style.css": ("style.css", "text/css; charset=utf-8"),
    "pieces.js": ("pieces.js", "application/javascript; charset=utf-8"),
    "app.js": ("app.js", "application/javascript; charset=utf-8"),
}
ALLOWED_FIGURES: frozenset[str] = frozenset(
    {
        "model_comparison.png",
        "time_trouble_calibration.png",
        "think_time_pacing.png",
        "training_curves.png",
    }
)
MAX_SESSIONS = 200
MAX_BODY_BYTES = 1 * 1024 * 1024


def _format_pgn_clock(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    hrs = int(sec // 3600)
    rem = sec - hrs * 3600
    mins = int(rem // 60)
    s = rem - mins * 60
    return f"{hrs}:{mins:02d}:{s:04.1f}"


def _contains_traversal(raw_path: str) -> bool:
    lower = raw_path.lower()
    return (
        ".." in raw_path
        or "%2e" in lower
        or "%2f" in lower
        or "%5c" in lower
        or "\\" in raw_path
        or "\x00" in raw_path
    )


def _termination_reason(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_seventyfive_moves():
        return "seventyfive_moves"
    if board.is_fivefold_repetition():
        return "fivefold_repetition"
    if board.can_claim_threefold_repetition():
        return "threefold_repetition"
    return "game_over"


@dataclass
class GameSnapshot:
    fen: str
    moves_uci: list[str]
    move_log: list[dict[str, Any]]
    clock_white: float
    clock_black: float
    clock_history: list[float]
    magnus_prev_think: float | None
    last_magnus_turn: dict[str, Any] | None
    game_over: bool
    result: str
    termination: str


@dataclass
class GameSession:
    game_id: str
    human_color: str
    base_sec: float
    inc_sec: float
    temperature: float
    player_elo: int
    opponent_elo: int
    seed: int
    board: chess.Board = field(default_factory=chess.Board)
    moves_uci: list[str] = field(default_factory=list)
    move_log: list[dict[str, Any]] = field(default_factory=list)
    clock_white: float = 180.0
    clock_black: float = 180.0
    clock_history: list[float] = field(default_factory=list)
    magnus_prev_think: float | None = None
    last_magnus_turn: dict[str, Any] | None = None
    game_over: bool = False
    result: str = "*"
    termination: str = ""
    snapshots: list[GameSnapshot] = field(default_factory=list)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def push_snapshot(self) -> None:
        self.snapshots.append(
            GameSnapshot(
                fen=self.board.fen(),
                moves_uci=list(self.moves_uci),
                move_log=[dict(item) for item in self.move_log],
                clock_white=float(self.clock_white),
                clock_black=float(self.clock_black),
                clock_history=list(self.clock_history),
                magnus_prev_think=self.magnus_prev_think,
                last_magnus_turn=self.last_magnus_turn,
                game_over=bool(self.game_over),
                result=self.result,
                termination=self.termination,
            )
        )

    def restore_snapshot(self) -> bool:
        if not self.snapshots:
            return False
        snap = self.snapshots.pop()
        self.board = chess.Board(snap.fen)
        self.moves_uci = list(snap.moves_uci)
        self.move_log = [dict(item) for item in snap.move_log]
        self.clock_white = float(snap.clock_white)
        self.clock_black = float(snap.clock_black)
        self.clock_history = list(snap.clock_history)
        self.magnus_prev_think = snap.magnus_prev_think
        self.last_magnus_turn = snap.last_magnus_turn
        self.game_over = bool(snap.game_over)
        self.result = snap.result
        self.termination = snap.termination
        return True

    def state_dict(self) -> dict[str, Any]:
        last_move = self.moves_uci[-1] if self.moves_uci else None
        legal_moves = [m.uci() for m in self.board.legal_moves] if not self.game_over else []
        check_sq = None
        if self.board.is_check():
            ksq = self.board.king(self.board.turn)
            if ksq is not None:
                check_sq = chess.square_name(ksq)
        return {
            "game_id": self.game_id,
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": self.human_color,
            "magnus_color": "black" if self.human_color == "white" else "white",
            "base_sec": float(self.base_sec),
            "inc_sec": float(self.inc_sec),
            "temperature": float(self.temperature),
            "moves_uci": list(self.moves_uci),
            "move_log": [dict(item) for item in self.move_log],
            "last_move": last_move,
            "legal_moves": legal_moves,
            "in_check": self.board.is_check(),
            "check_square": check_sq,
            "clocks": {
                "white": round(max(0.0, float(self.clock_white)), 2),
                "black": round(max(0.0, float(self.clock_black)), 2),
            },
            "game_over": bool(self.game_over),
            "is_game_over": bool(self.game_over),
            "result": self.result,
            "termination": self.termination,
            "ply": self.board.ply(),
            "can_undo": len(self.snapshots) > 0,
        }

    def export_pgn(self) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "ChesSoul vs Human"
        game.headers["Site"] = "Local Studio"
        game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
        if self.human_color == "white":
            game.headers["White"] = "Human"
            game.headers["Black"] = "Magnus Carlsen (ChesSoul)"
        else:
            game.headers["White"] = "Magnus Carlsen (ChesSoul)"
            game.headers["Black"] = "Human"
        game.headers["Result"] = self.result
        game.headers["TimeControl"] = f"{int(round(self.base_sec))}+{int(round(self.inc_sec))}"
        if self.termination:
            game.headers["Termination"] = self.termination

        node: chess.pgn.GameNode = game
        board = chess.Board()
        for idx, uci in enumerate(self.moves_uci):
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                break
            node = node.add_variation(mv)
            if idx < len(self.clock_history):
                node.comment = f"[%clk {_format_pgn_clock(self.clock_history[idx])}]"
            board.push(mv)

        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        return game.accept(exporter)


class ChesSoulAppState:
    """Shared state across HTTP handler threads."""

    def __init__(
        self,
        *,
        engine: ChesSoulEngine,
        eval_dir: Path | None,
        checkpoint_path: str,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        self.engine = engine
        self.eval_dir = Path(eval_dir) if eval_dir is not None else None
        self.checkpoint_path = checkpoint_path
        self.static_dir = Path(static_dir)
        self._sessions: OrderedDict[str, GameSession] = OrderedDict()
        self._sessions_lock = threading.Lock()

    def create_session(self, payload: dict[str, Any]) -> tuple[GameSession, dict[str, Any] | None]:
        human_color = str(payload.get("human_color") or "white").strip().lower()
        if human_color not in {"white", "black"}:
            raise ValueError("human_color must be 'white' or 'black'")
        base_sec = float(payload.get("base_sec", 180.0))
        inc_sec = float(payload.get("inc_sec", 0.0))
        temperature = float(payload.get("temperature", 0.6))
        opponent_elo = int(payload.get("opponent_elo", 2600))
        player_elo = int(payload.get("player_elo", self.engine.default_player_elo))
        seed = int(payload.get("seed", 42))
        if not (math.isfinite(base_sec) and base_sec >= 1.0):
            raise ValueError("base_sec must be >= 1.0")
        if not (math.isfinite(inc_sec) and inc_sec >= 0.0):
            raise ValueError("inc_sec must be >= 0.0")
        if not (math.isfinite(temperature) and 0.0 <= temperature <= 3.0):
            raise ValueError("temperature must be between 0.0 and 3.0")

        gid = uuid.uuid4().hex[:16]
        session = GameSession(
            game_id=gid,
            human_color=human_color,
            base_sec=base_sec,
            inc_sec=inc_sec,
            temperature=temperature,
            player_elo=player_elo,
            opponent_elo=opponent_elo,
            seed=seed,
            clock_white=base_sec,
            clock_black=base_sec,
            rng=np.random.default_rng(seed),
        )

        magnus_turn_dict: dict[str, Any] | None = None
        if human_color == "black":
            magnus_turn_dict = self._apply_magnus_move(session)

        with self._sessions_lock:
            self._sessions[gid] = session
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)

        return session, magnus_turn_dict

    def get_session(self, game_id: str) -> GameSession | None:
        with self._sessions_lock:
            sess = self._sessions.get(game_id)
            if sess is not None:
                self._sessions.move_to_end(game_id)
            return sess

    def _apply_magnus_move(self, session: GameSession) -> dict[str, Any]:
        magnus_is_white = session.board.turn == chess.WHITE
        clk_before = session.clock_white if magnus_is_white else session.clock_black
        opp_clk = session.clock_black if magnus_is_white else session.clock_white
        w_elo = session.player_elo if magnus_is_white else session.opponent_elo
        b_elo = session.opponent_elo if magnus_is_white else session.player_elo

        clks_after: list[float | None] = [float(c) for c in session.clock_history]
        dec = self.engine.analyze_position(
            moves_uci=session.moves_uci,
            white_elo=w_elo,
            black_elo=b_elo,
            base_sec=session.base_sec,
            inc_sec=session.inc_sec,
            clocks_after_moves=clks_after if clks_after else None,
            clock_before_sec=max(0.05, clk_before),
            opp_clock_sec=max(0.05, opp_clk),
            prev_think_sec=session.magnus_prev_think,
            temperature=session.temperature,
            reserve_sec=0.3,
            rng=session.rng,
        )

        mv = chess.Move.from_uci(dec.move_uci)
        san = session.board.san(mv)
        think_sec = max(0.0, float(dec.sampled_think_sec))
        new_clk = max(0.0, clk_before - think_sec + session.inc_sec)
        if magnus_is_white:
            session.clock_white = new_clk
        else:
            session.clock_black = new_clk
        session.board.push(mv)
        session.moves_uci.append(dec.move_uci)
        session.clock_history.append(new_clk)
        session.magnus_prev_think = think_sec
        dec_dict = dec.to_dict()
        session.last_magnus_turn = dec_dict
        session.move_log.append(
            {
                "ply": session.board.ply(),
                "player": "magnus",
                "color": "white" if magnus_is_white else "black",
                "uci": dec.move_uci,
                "san": san,
                "think_sec": round(think_sec, 2),
                "clock_after": round(new_clk, 2),
                "tactical_gate": round(dec.tactical_gate, 3),
                "is_override": bool(dec.is_tactical_override),
            }
        )
        if session.board.is_game_over():
            session.game_over = True
            session.result = session.board.result()
            session.termination = _termination_reason(session.board)
        return dec_dict

    def load_eval_summary(self) -> dict[str, Any]:
        if self.eval_dir is None or not self.eval_dir.is_dir():
            return {"available": False, "eval_available": False, "models": {}, "primary_summary": {}, "figures": []}
        info_path = self.eval_dir / "final_info.json"
        if not info_path.is_file():
            return {"available": False, "eval_available": False, "models": {}, "primary_summary": {}, "figures": []}
        try:
            data = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            return {"available": False, "eval_available": False, "models": {}, "primary_summary": {}, "figures": []}

        fig_dir = self.eval_dir / "figures"
        figures = []
        if fig_dir.is_dir():
            for fname in sorted(ALLOWED_FIGURES):
                if (fig_dir / fname).is_file():
                    figures.append(fname)

        split_sizes = data.get("split_sizes") or {}
        ds_info = data.get("dataset_info") or ({"num_test": split_sizes.get("test")} if split_sizes.get("test") is not None else {})
        out: dict[str, Any] = {
            "available": True,
            "eval_available": True,
            "models": data.get("models") or {},
            "primary_summary": data.get("primary_summary") or {},
            "metadata": data.get("metadata") or {},
            "split_sizes": split_sizes,
            "dataset_info": ds_info,
            "counterfactual_probe": data.get("counterfactual_probe") or {},
            "figures": figures,
        }
        for manifest_name, key in (
            ("dataset_manifest.json", "dataset_manifest"),
            ("feature_manifest.json", "feature_manifest"),
        ):
            mp = self.eval_dir / manifest_name
            if mp.is_file():
                try:
                    out[key] = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return out

    def figure_path(self, filename: str) -> Path | None:
        if filename not in ALLOWED_FIGURES or self.eval_dir is None:
            return None
        fig_dir = (self.eval_dir / "figures").resolve()
        candidate = (fig_dir / filename).resolve()
        if candidate.parent != fig_dir or not candidate.is_file():
            return None
        return candidate


def _make_handler(app: ChesSoulAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[chessoul-web] {self.address_string()} - {format % args}\n")

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, allow_nan=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body size out of bounds")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Malformed JSON payload") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            raw_path = self.path.split("?", 1)[0]
            if _contains_traversal(raw_path):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path"})
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
                return

            if path == "/" or path == "/index.html":
                idx = app.static_dir / "index.html"
                if not idx.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                    return
                self._send_bytes(HTTPStatus.OK, idx.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                entry = ALLOWED_STATIC_FILES.get(rel)
                if entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found"})
                    return
                fname, ctype = entry
                fpath = (app.static_dir / fname).resolve()
                if fpath.parent != app.static_dir.resolve() or not fpath.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset missing"})
                    return
                self._send_bytes(HTTPStatus.OK, fpath.read_bytes(), ctype)
                return

            if path == "/api/health":
                ev = app.load_eval_summary()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "prior": app.engine.prior.name,
                        "checkpoint": app.checkpoint_path,
                        "eval_available": bool(ev.get("available")),
                    },
                )
                return

            if path == "/api/eval/summary":
                self._send_json(HTTPStatus.OK, app.load_eval_summary())
                return

            if path.startswith("/api/eval/figures/"):
                fname = path[len("/api/eval/figures/") :]
                if "/" in fname or "\\" in fname or fname not in ALLOWED_FIGURES:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure not found"})
                    return
                fp = app.figure_path(fname)
                if fp is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure file missing"})
                    return
                self._send_bytes(HTTPStatus.OK, fp.read_bytes(), "image/png")
                return

            if path == "/api/game/pgn":
                qs = urllib.parse.parse_qs(parsed.query)
                gid = (qs.get("game_id") or [""])[0].strip()
                sess = app.get_session(gid)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game not found"})
                    return
                with sess.lock:
                    pgn = sess.export_pgn()
                self._send_bytes(HTTPStatus.OK, pgn.encode("utf-8"), "text/plain; charset=utf-8")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            raw_path = self.path.split("?", 1)[0]
            if _contains_traversal(raw_path):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path"})
                return
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            path = urllib.parse.urlparse(self.path).path

            if path == "/api/game/new":
                try:
                    sess, magnus_turn = app.create_session(payload)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                with sess.lock:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "game_id": sess.game_id,
                            "state": sess.state_dict(),
                            "magnus_turn": magnus_turn,
                        },
                    )
                return

            if path == "/api/game/move":
                gid = str(payload.get("game_id") or "").strip()
                sess = app.get_session(gid)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game not found"})
                    return
                move_uci = str(payload.get("move_uci") or "").strip().lower()
                try:
                    human_think = float(payload.get("human_think_sec", 0.0))
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid human_think_sec"})
                    return
                if not math.isfinite(human_think) or human_think < 0.0:
                    human_think = 0.0

                with sess.lock:
                    if sess.game_over:
                        self._send_json(HTTPStatus.CONFLICT, {"error": "Game is already over"})
                        return
                    expected_turn = chess.WHITE if sess.human_color == "white" else chess.BLACK
                    if sess.board.turn != expected_turn:
                        self._send_json(HTTPStatus.CONFLICT, {"error": "Not human's turn"})
                        return
                    try:
                        mv = chess.Move.from_uci(move_uci)
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid UCI move: {move_uci!r}"})
                        return
                    if mv not in sess.board.legal_moves:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Illegal move: {move_uci!r}"})
                        return

                    sess.push_snapshot()
                    san = sess.board.san(mv)
                    is_white = sess.board.turn == chess.WHITE
                    prev_clk = sess.clock_white if is_white else sess.clock_black
                    new_clk = max(0.0, prev_clk - human_think + sess.inc_sec)
                    if is_white:
                        sess.clock_white = new_clk
                    else:
                        sess.clock_black = new_clk
                    sess.board.push(mv)
                    sess.moves_uci.append(move_uci)
                    sess.clock_history.append(new_clk)
                    sess.move_log.append(
                        {
                            "ply": sess.board.ply(),
                            "player": "human",
                            "color": "white" if is_white else "black",
                            "uci": move_uci,
                            "san": san,
                            "think_sec": round(human_think, 2),
                            "clock_after": round(new_clk, 2),
                        }
                    )
                    if sess.board.is_game_over():
                        sess.game_over = True
                        sess.result = sess.board.result()
                        sess.termination = _termination_reason(sess.board)

                    state_after_human = sess.state_dict()
                    magnus_turn_dict: dict[str, Any] | None = None
                    if not sess.game_over:
                        try:
                            magnus_turn_dict = app._apply_magnus_move(sess)
                        except Exception as exc:
                            # Roll back human turn if engine fails unexpectedly.
                            sess.restore_snapshot()
                            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                            return
                    state_after_magnus = sess.state_dict()

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "game_id": gid,
                        "state_after_human": state_after_human,
                        "magnus_turn": magnus_turn_dict,
                        "state_after_magnus": state_after_magnus,
                    },
                )
                return

            if path == "/api/game/undo":
                gid = str(payload.get("game_id") or "").strip()
                sess = app.get_session(gid)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game not found"})
                    return
                with sess.lock:
                    undone = sess.restore_snapshot()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "game_id": gid,
                            "undone": undone,
                            "state": sess.state_dict(),
                            "last_magnus_turn": sess.last_magnus_turn,
                        },
                    )
                return

            if path == "/api/game/resign":
                gid = str(payload.get("game_id") or "").strip()
                sess = app.get_session(gid)
                if sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game not found"})
                    return
                with sess.lock:
                    if not sess.game_over:
                        sess.game_over = True
                        sess.result = "0-1" if sess.human_color == "white" else "1-0"
                        sess.termination = "resignation"
                    self._send_json(HTTPStatus.OK, {"game_id": gid, "state": sess.state_dict()})
                return

            if path == "/api/analyze/counterfactual":
                gid = str(payload.get("game_id") or "").strip()
                sess = app.get_session(gid) if gid else None
                if gid and sess is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Game not found"})
                    return
                try:
                    clk_override = float(payload.get("clock_override_sec", 60.0))
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid clock_override_sec"})
                    return
                if not math.isfinite(clk_override) or clk_override < 0.0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "clock_override_sec must be >= 0"})
                    return

                if sess is not None:
                    with sess.lock:
                        moves_uci = list(sess.moves_uci)
                        base_sec = float(payload.get("base_sec", sess.base_sec))
                        inc_sec = float(payload.get("inc_sec", sess.inc_sec))
                        temp = float(payload.get("temperature", 0.0))
                        opp_clk = float(sess.clock_black if sess.board.turn == chess.WHITE else sess.clock_white)
                        fen = None
                        if sess.board.is_game_over():
                            self._send_json(HTTPStatus.CONFLICT, {"error": "Position is terminal"})
                            return
                else:
                    fen = payload.get("fen")
                    moves_uci = list(payload.get("moves_uci") or [])
                    base_sec = float(payload.get("base_sec", 180.0))
                    inc_sec = float(payload.get("inc_sec", 0.0))
                    temp = float(payload.get("temperature", 0.0))
                    opp_clk = max(1.0, base_sec * 0.5)

                if not math.isfinite(base_sec) or base_sec < 1.0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "base_sec must be >= 1.0"})
                    return
                try:
                    dec = app.engine.analyze_position(
                        moves_uci=moves_uci,
                        fen=fen,
                        base_sec=base_sec,
                        inc_sec=max(0.0, inc_sec),
                        clock_before_sec=max(0.05, clk_override),
                        opp_clock_sec=max(0.05, opp_clk),
                        temperature=max(0.0, temp),
                        reserve_sec=0.3,
                        rng=np.random.default_rng(42),
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "game_id": gid or None,
                        "clock_override_sec": clk_override,
                        "decision": dec.to_dict(),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return Handler


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ChesSoul Zero-CDN Local Web UI Server")
    p.add_argument("--checkpoint", type=str, default="artifacts/magnus_carlsen_v1/chessoul_best.pt")
    p.add_argument("--eval-dir", type=str, default="artifacts/magnus_carlsen_v1")
    p.add_argument("--prior", choices=["auto", "allie22", "heuristic"], default="auto")
    p.add_argument("--no-stockfish", action="store_true")
    p.add_argument("--stockfish", type=str, default="")
    p.add_argument("--stockfish-depth", type=int, default=10)
    p.add_argument("--stockfish-time-ms", type=int, default=60)
    p.add_argument("--allie-search", type=int, default=0)
    p.add_argument("--allie-threads", type=int, default=2)
    p.add_argument("--player-elo", type=int, default=3200)
    p.add_argument("--opponent-elo", type=int, default=2600)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    engine = ChesSoulEngine.from_checkpoint(
        args.checkpoint,
        prior_name=args.prior,
        stockfish_path=args.stockfish or None,
        stockfish_depth=args.stockfish_depth,
        stockfish_time_limit=float(args.stockfish_time_ms) / 1000.0,
        stockfish_threads=1,
        use_stockfish=not args.no_stockfish,
        allie_threads=args.allie_threads,
        allie_search=args.allie_search,
        player_elo=args.player_elo,
        default_opp_elo=args.opponent_elo,
        device="cpu",
    )
    app = ChesSoulAppState(
        engine=engine,
        eval_dir=Path(args.eval_dir) if args.eval_dir else None,
        checkpoint_path=str(args.checkpoint),
    )
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(app))

    def _shutdown_handler(signum: int, frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    sys.stderr.write(f"[chessoul-web] Listening on http://{args.host}:{args.port} (prior={engine.prior.name})\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
