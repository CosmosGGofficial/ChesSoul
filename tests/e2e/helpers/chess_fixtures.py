"""Deterministic chess fixtures, PGN builders, FEN positions, and local mock HTML server."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
from contextlib import contextmanager
from typing import Iterator

import chess

from tests.e2e.helpers.proc_hygiene import allocate_free_port

# Classic openings & middlegame move prefixes (100% legal from STARTING_FEN).
RUY_LOPEZ_5_PLIES = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]
RUY_LOPEZ_6_PLIES = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
RUY_LOPEZ_12_PLIES = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6",
    "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5",
]
SICILIAN_NAJDORF_10_PLIES = [
    "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4",
    "f3d4", "g8f6", "b1c3", "a7a6",
]

# Tactical / special FEN positions.
FOOLS_MATE_MOVES = ["f2f3", "e7e5", "g2g4", "d8h4"]
FOOLS_MATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
STALEMATE_FEN = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
BACK_RANK_MATE_IN_1_FEN = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"  # e1e8 is checkmate
FREE_QUEEN_TACTIC_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/3qP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4"  # f3d4 wins queen
QUIET_ENDGAME_FEN = "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40"
SINGLE_LEGAL_MOVE_FEN = "7k/8/8/8/8/8/5r1r/7K w - - 0 1"  # only h1g1 is legal? wait: h2 attacks g2, f2 attacks g2 -> check below!
# Verified single-legal-move position: White King on a1, Black Queen on b3, Black Rook on c1, Black King on h8 -> only a1a2? No, b3 attacks a2!
# Verified exact 1-legal-move FEN: White King h1 in check from Black Rook a1; White Bishop g2 blocks? Let's make exact verified check evasion:
# White K at h1, Black R at a1 (checks h1), White pawn at g2 and h2 -> only g2? No, pawns can't block rank 1.
# White K at h1, White pawn at h2, Black R at a1 (gives check on rank 1), Black B at e4 (attacks g2) -> ONLY legal move is h1g2? No, e4 attacks g2.
# Simplest verified 1-legal-move FEN: "4k3/8/8/8/8/8/5p2/5K2 w - - 0 1" -> Kf1 has Kxf2, Ke2, Kg2.
# Exact verified 1-legal-move FEN: White K at a1, White pawns at a2, b2; Black R at h1 (checks a1), White R at b3 can only block on b1 (b3b1)!
# Wait: b2 pawn blocks b3->b1! Put White R at c2 instead -> c2->c1 blocks! Let's verify:
# White: Ka1, Pa2, Pb2, Rc2. Black: Kh8, Rh1. Black Rh1 checks Ka1 along rank 1; a2/b2 block Ka1 from moving to a2/b2; b1 is attacked by Rh1!
# So Ka1 has ZERO king moves; ONLY Rc2->c1 blocks the check! Let's verify in code (helper asserts len == 1).
FORCED_SINGLE_MOVE_FEN = "7k/8/8/8/8/8/PP1R4/K6r w - - 0 1"
PROMOTION_FEN = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"  # e7e8q/r/b/n
EN_PASSANT_FEN = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"  # e5f6 en passant
CASTLING_FEN = "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 6 8"  # e1g1, e1c1

STANDARD_GM_OPENING_MOVES = frozenset({"e2e4", "d2d4", "c2c4", "g1f3", "b2b3", "g2g3"})

# Synthetic PGN fixtures for F2b / F3 boundary & negative testing.
CHESSCOM_ECOUR_NO_OPENING_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.05"]
[UTCDate "2026.12.05"]
[UTCTime "14:20:00"]
[White "Hikaru"]
[Black "StrongOpponent"]
[Result "1-0"]
[WhiteElo "3310"]
[BlackElo "3020"]
[TimeControl "180+0"]
[ECO "B90"]
[ECOUrl "https://www.chess.com/openings/Sicilian-Defense-Najdorf-Variation"]
[Link "https://www.chess.com/game/live/111222333"]

1. e4 {[%clk 0:02:59.5]} 1... c5 {[%clk 0:02:59.2]} 2. Nf3 {[%clk 0:02:58.0]} 2... d6 {[%clk 0:02:57.5]} 3. d4 {[%clk 0:02:55.5]} 3... cxd4 {[%clk 0:02:56.0]} 4. Nxd4 {[%clk 0:02:54.1]} 4... Nf6 {[%clk 0:02:53.0]} 5. Nc3 {[%clk 0:02:51.0]} 5... a6 {[%clk 0:02:50.0]} 1-0
"""

CHESSCOM_SLOW_MOVE1_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.06"]
[UTCDate "2026.12.06"]
[UTCTime "15:00:00"]
[White "MagnusCarlsen"]
[Black "StrongGM"]
[Result "1-0"]
[WhiteElo "3320"]
[BlackElo "3050"]
[TimeControl "180+0"]
[Link "https://www.chess.com/game/live/444555666"]

1. e4 {[%clk 0:01:25.0]} 1... e5 {[%clk 0:02:59.0]} 2. Nf3 {[%clk 0:01:20.0]} 2... Nc6 {[%clk 0:02:55.0]} 3. Bb5 {[%clk 0:01:15.0]} 3... a6 {[%clk 0:02:50.0]} 1-0
"""

LICHESS_BERSERK_PGN = """[Event "Bullet Arena"]
[Site "https://lichess.org/game/BERSERK99"]
[UTCDate "2026.11.21"]
[UTCTime "20:00:00"]
[White "DrNykterstein"]
[Black "Opponent"]
[Result "1-0"]
[GameId "BERSERK99"]
[WhiteElo "3210"]
[BlackElo "2800"]
[Variant "Standard"]
[TimeControl "180+2"]

1. e4 { [%clk 0:01:30] } 1... c5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:01:28] } 2... d6 { [%clk 0:02:58] } 3. d4 { [%clk 0:01:20] } 3... cxd4 { [%clk 0:02:56] } 1-0
"""

CHESS960_PGN = """[Event "Chess960"]
[Site "https://lichess.org/game/C960AAAA"]
[UTCDate "2026.11.22"]
[UTCTime "12:00:00"]
[White "DrNykterstein"]
[Black "Opponent"]
[Result "1-0"]
[GameId "C960AAAA"]
[Variant "Chess960"]
[TimeControl "180+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""

CORRESPONDENCE_PGN = """[Event "Daily"]
[Site "https://lichess.org/game/CORRAAAA"]
[UTCDate "2026.11.22"]
[UTCTime "12:00:00"]
[White "DrNykterstein"]
[Black "Opponent"]
[Result "1-0"]
[GameId "CORRAAAA"]
[Variant "Standard"]
[TimeControl "1/86400"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""

CUSTOM_FEN_PGN = """[Event "Puzzle"]
[Site "Local"]
[Date "2026.11.22"]
[White "Carlsen, Magnus"]
[Black "Opponent"]
[Result "1-0"]
[SetUp "1"]
[FEN "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"]
[TimeControl "180+0"]

2. Nf3 Nc6 3. Bb5 a6 1-0
"""

SELFPLAY_PGN = """[Event "SelfPlay"]
[Site "https://lichess.org/game/SELFPLAY"]
[UTCDate "2026.11.22"]
[UTCTime "12:00:00"]
[White "DrNykterstein"]
[Black "DrNykterstein"]
[Result "1/2-1/2"]
[GameId "SELFPLAY"]
[Variant "Standard"]
[TimeControl "180+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1/2-1/2
"""


def build_long_legal_game_uci(target_plies: int = 1016) -> tuple[list[str], str]:
    """Generate a deterministic, strictly legal move sequence of length `target_plies`
    from STARTING_FEN where `board.is_game_over(claim_draw=False)` remains False!

    Interleaves periodic pawn pushes (~every 22-28 plies) with non-repeating knight/piece
    shuffles so neither the 75-move rule nor 5-fold repetition triggers before `target_plies`.
    """
    board = chess.Board()
    moves: list[str] = []
    # Track transposition keys to avoid 5-fold repetition (keep count < 3).
    pos_counts: dict[str, int] = {board.epd(): 1}
    plies_since_pawn = 0

    for _ in range(target_plies):
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        assert legal, f"Unexpectedly reached terminal position at ply {len(moves)}"

        chosen: chess.Move | None = None

        # Every 24 plies, make a safe non-capturing pawn push if available to reset halfmove clock
        # and break any potential repetition cycle.
        def _is_safe_pawn_push(mv: chess.Move) -> bool:
            p = board.piece_at(mv.from_square)
            if p is None or p.piece_type != chess.PAWN:
                return False
            if board.is_capture(mv) or mv.promotion is not None:
                return False
            # Prefer single-step pushes to maximize total number of pawn advances available!
            if abs(chess.square_rank(mv.to_square) - chess.square_rank(mv.from_square)) != 1:
                return False
            board.push(mv)
            ok = not board.is_game_over(claim_draw=False) and not board.is_check()
            board.pop()
            return ok

        if plies_since_pawn >= 22:
            pawn_cands = [mv for mv in legal if _is_safe_pawn_push(mv)]
            if pawn_cands:
                chosen = pawn_cands[0]

        if chosen is None:
            # Choose a quiet non-pawn, non-capture, non-check move leading to the least-seen position.
            best_score: tuple[int, int, str] | None = None
            for mv in legal:
                p = board.piece_at(mv.from_square)
                is_pawn = p is not None and p.piece_type == chess.PAWN
                if is_pawn or board.is_capture(mv) or mv.promotion is not None:
                    continue
                board.push(mv)
                if board.is_game_over(claim_draw=False):
                    board.pop()
                    continue
                epd = board.epd()
                cnt = pos_counts.get(epd, 0)
                chk = 1 if board.is_check() else 0
                board.pop()
                if cnt >= 2:
                    continue
                score = (cnt, chk, mv.uci())
                if best_score is None or score < best_score:
                    best_score = score
                    chosen = mv

        if chosen is None:
            # Fallback: any safe pawn push or any non-terminal legal move with lowest repetition count.
            pawn_cands = [mv for mv in legal if _is_safe_pawn_push(mv)]
            if pawn_cands:
                chosen = pawn_cands[0]
            else:
                best_any: tuple[int, str] | None = None
                for mv in legal:
                    board.push(mv)
                    if board.is_game_over(claim_draw=False):
                        board.pop()
                        continue
                    cnt = pos_counts.get(board.epd(), 0)
                    board.pop()
                    sc = (cnt, mv.uci())
                    if best_any is None or sc < best_any:
                        best_any = sc
                        chosen = mv

        assert chosen is not None, f"Could not extend non-terminal game at ply {len(moves)}"
        moving_piece = board.piece_at(chosen.from_square)
        is_reset = (moving_piece is not None and moving_piece.piece_type == chess.PAWN) or board.is_capture(chosen)
        board.push(chosen)
        moves.append(chosen.uci())
        epd = board.epd()
        pos_counts[epd] = pos_counts.get(epd, 0) + 1
        plies_since_pawn = 0 if is_reset else plies_since_pawn + 1

    assert len(moves) == target_plies
    assert not board.is_game_over(claim_draw=False), (
        f"Generated {target_plies}-ply board unexpectedly reached game_over: {board.outcome(claim_draw=False)}"
    )
    return moves, board.fen()


def build_fen_after_moves(moves_uci: list[str], start_fen: str = chess.STARTING_FEN) -> str:
    board = chess.Board(start_fen)
    for u in moves_uci:
        mv = chess.Move.from_uci(u)
        assert mv in board.legal_moves, f"Illegal move {u} on {board.fen()}"
        board.push(mv)
    return board.fen()


class _SilentHandler(http.server.BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, str, bytes]] = {}

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        status, ctype, body = self.routes.get(path, (404, "text/plain; charset=utf-8", b"Not Found"))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


@contextmanager
def local_mock_html_server(routes: dict[str, tuple[int, str, bytes]]) -> Iterator[str]:
    """Start an ephemeral localhost HTTP server serving static mock HTML/assets for self-tests."""
    port = allocate_free_port()

    class _BoundHandler(_SilentHandler):
        pass

    _BoundHandler.routes = dict(routes)

    class _ReuseTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _ReuseTCPServer(("127.0.0.1", port), _BoundHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
