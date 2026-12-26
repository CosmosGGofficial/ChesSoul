"""Frozen base policy prior interfaces for ChesSoul.

Supported backends:
- ``Allie22Prior``: wraps ``yimingzhang/allie-2.2`` (and ``Allie 2.2S`` via ``search>0``),
  using the native Rust ``allie-fast`` int8 CPU engine by default when ``search == 0``.
- ``Maia3Prior``: wraps ``CSSLab/maia3`` (clock-blind ablation baseline).
- ``HeuristicPrior``: zero-dependency deterministic chess-aware prior for CPU smoke tests
  and unsupported custom-FEN / >1014-ply fallbacks.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess
import numpy as np

VALID_ALLIE_SEARCH_SIZES: tuple[int, ...] = (0, 16, 24, 32, 48, 64, 96, 128, 192, 256)
MAX_ALLIE_PLIES = 1014
_STAGE_TC_RE = re.compile(r"^(?:(\d+)/)?(\d+(?:\.\d+)?)(?:\+(\d+(?:\.\d+)?))?$")


class AllieUnsupportedPositionError(ValueError):
    """Raised when a position cannot be encoded by Allie 2.2 (custom FEN, mismatch, >1014 plies)."""


def sanitize_time_control(
    tc: str | tuple[float | int, float | int] | list[float | int] | None,
) -> tuple[int, int] | None:
    """Convert PGN/API time controls to ``(base_sec, inc_sec)`` integer pairs or ``None``."""
    if tc is None:
        return None
    if isinstance(tc, (tuple, list)):
        if len(tc) != 2:
            raise ValueError(f"Expected (base, inc) pair, got {tc!r}")
        base, inc = float(tc[0]), float(tc[1])
        if base <= 0:
            return None
        return max(1, int(round(base))), max(0, int(round(inc)))

    raw = str(tc).strip()
    if not raw or raw in {"-", "?"}:
        return None
    first_stage = raw.split(":", 1)[0].strip()
    match = _STAGE_TC_RE.match(first_stage)
    if not match:
        return None
    moves_str, base_str, inc_str = match.groups()
    base = float(base_str)
    inc = float(inc_str) if inc_str is not None else 0.0
    if moves_str is not None and int(moves_str) == 1 and base >= 3600.0:
        return None
    if base <= 0:
        return None
    return max(1, int(round(base))), max(0, int(round(inc)))


@dataclass
class PriorOutput:
    """Top-K candidate moves plus exact tail log-mass over remaining legal moves."""

    moves: list[str]
    logits: np.ndarray  # shape [M], M <= top_k (log-probabilities over all legal moves)
    probs: np.ndarray  # shape [M], normalized probabilities over all legal moves
    tail_logsumexp: float  # log sum_{a not in moves} exp(logit_a)
    wdl: tuple[float, float, float]
    think_time_sec: float | None
    policy_entropy: float
    top1_top2_margin: float
    all_move_logprobs: dict[str, float] | None = None


def _finalize_prior_output(
    move_probs: dict[str, float],
    *,
    top_k: int,
    wdl: tuple[float, float, float] = (0.33, 0.34, 0.33),
    think_time_sec: float | None = None,
) -> PriorOutput:
    """Normalize legal-move probabilities and split into top-K + exact tail log-mass."""
    if not move_probs:
        raise ValueError("move_probs must be non-empty")

    items = sorted(move_probs.items(), key=lambda kv: (-kv[1], kv[0]))
    probs_all = np.array([max(float(p), 1e-12) for _, p in items], dtype=np.float64)
    probs_all /= probs_all.sum()
    logp_all = np.log(probs_all)

    entropy = float(-np.sum(probs_all * logp_all))
    margin = float(probs_all[0] - (probs_all[1] if len(probs_all) > 1 else 0.0))

    keep = min(int(top_k), len(items))
    top_moves = [m for m, _ in items[:keep]]
    top_probs = probs_all[:keep].astype(np.float32)
    top_logits = logp_all[:keep].astype(np.float32)

    all_move_logprobs = {m: float(lp) for (m, _), lp in zip(items, logp_all)}

    if keep < len(items):
        tail_mass = float(np.sum(probs_all[keep:]))
        tail_lse = float(math.log(max(tail_mass, 1e-30)))
    else:
        tail_lse = -1e9

    # Normalize WDL defensively.
    w_arr = np.clip(np.array(wdl, dtype=np.float64), 0.0, 1.0)
    w_sum = float(w_arr.sum())
    if w_sum > 0:
        w_arr /= w_sum
    else:
        w_arr = np.array([0.33, 0.34, 0.33], dtype=np.float64)

    return PriorOutput(
        moves=top_moves,
        logits=top_logits,
        probs=top_probs,
        tail_logsumexp=tail_lse,
        wdl=(float(w_arr[0]), float(w_arr[1]), float(w_arr[2])),
        think_time_sec=None if think_time_sec is None else float(think_time_sec),
        policy_entropy=entropy,
        top1_top2_margin=margin,
        all_move_logprobs=all_move_logprobs,
    )


class FrozenPrior(ABC):
    """Abstract base class for frozen human-policy priors."""

    name: str = "abstract_prior"

    @abstractmethod
    def predict_topk(
        self,
        *,
        prefix_uci: str,
        fen: str,
        white_elo: int | None,
        black_elo: int | None,
        time_control: str | tuple[int, int] | None,
        clocks: Sequence[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        """Return top-K legal moves, full-vocab log-probabilities, WDL, and think time."""


class Allie22Prior(FrozenPrior):
    """Frozen Allie 2.2 (or Allie 2.2S when search > 0) adapter via y0mingzhang/allie."""

    def __init__(
        self,
        repo_or_path: str = "yimingzhang/allie-2.2",
        *,
        search: int = 0,
        threads: int = 1,
        spin: float = 0.0,
        backend: str = "rust",
        fallback_on_unsupported: bool = False,
        **load_options,
    ) -> None:
        search_int = int(search)
        if search_int not in VALID_ALLIE_SEARCH_SIZES:
            raise ValueError(
                f"Invalid Allie search budget {search_int}; expected one of {VALID_ALLIE_SEARCH_SIZES}"
            )
        try:
            from allie.lichess.api import Allie  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Allie22Prior requires the optional `allie` package from "
                "https://github.com/y0mingzhang/allie (run `bash scripts/install_allie_cpu.sh`)."
            ) from exc

        self.name = f"allie-2.2s({search_int})" if search_int > 0 else "allie-2.2"
        self.repo_or_path = repo_or_path
        self.search = search_int
        self.threads = int(threads)
        self.spin = float(spin)
        self.backend = backend
        self.fallback_on_unsupported = bool(fallback_on_unsupported)
        self._fallback_prior = HeuristicPrior()

        if search_int == 0 and backend == "rust":
            try:
                import allie_fast  # type: ignore[import-not-found]
                from allie.lichess.engine import Engine as AllieEngine  # type: ignore[import-not-found]
                from allie.lichess.engine import resolve  # type: ignore[import-not-found]

                model_dir = Path(resolve(repo_or_path))
                model_file = model_dir / "model.safetensors"
                if not model_file.is_file():
                    raise FileNotFoundError(f"Missing Allie weights file: {model_file}")
                net = allie_fast.Engine(
                    str(model_file),
                    look=None,
                    threads=self.threads,
                    spin=self.spin,
                )
                self.engine = Allie(AllieEngine(net, constants=None))
                self._backend_used = "rust"
                return
            except Exception as exc:
                if backend == "rust" and not load_options.get("allow_pytorch_fallback", True):
                    raise
                self._backend_used = f"auto({exc.__class__.__name__})"

        self.engine = Allie.from_pretrained(repo_or_path, threads=self.threads, **load_options)
        if not hasattr(self, "_backend_used"):
            self._backend_used = backend

    def _validate_position(self, moves: list[str], fen: str) -> chess.Board:
        if len(moves) > MAX_ALLIE_PLIES:
            raise AllieUnsupportedPositionError(
                f"Position has {len(moves)} plies, exceeding Allie 2.2 limit ({MAX_ALLIE_PLIES})"
            )
        board = chess.Board()
        for u in moves:
            try:
                mv = chess.Move.from_uci(u)
            except ValueError as exc:
                raise AllieUnsupportedPositionError(f"Invalid UCI move in prefix: {u!r}") from exc
            if mv not in board.legal_moves:
                raise AllieUnsupportedPositionError(f"Illegal move {u!r} in prefix replay")
            board.push(mv)

        target = chess.Board(fen)
        board_ep = board.ep_square if board.has_legal_en_passant() else None
        target_ep = target.ep_square if target.has_legal_en_passant() else None
        if (
            board.board_fen() != target.board_fen()
            or board.turn != target.turn
            or board.castling_rights != target.castling_rights
            or board_ep != target_ep
        ):
            raise AllieUnsupportedPositionError(
                f"prefix_uci ({len(moves)} moves) does not replay from startpos to target FEN {fen!r}"
            )
        if target.legal_moves.count() == 0:
            raise ValueError(f"Terminal position has no legal moves: {fen}")
        return target

    def predict_topk(
        self,
        *,
        prefix_uci: str,
        fen: str,
        white_elo: int | None,
        black_elo: int | None,
        time_control: str | tuple[int, int] | None,
        clocks: Sequence[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        moves = [m for m in (prefix_uci or "").split() if m]
        try:
            self._validate_position(moves, fen)
        except AllieUnsupportedPositionError:
            if self.fallback_on_unsupported:
                return self._fallback_prior.predict_topk(
                    prefix_uci=prefix_uci,
                    fen=fen,
                    white_elo=white_elo,
                    black_elo=black_elo,
                    time_control=time_control,
                    clocks=clocks,
                    top_k=top_k,
                )
            raise

        w_elo = int(max(400, min(4000, white_elo if white_elo is not None else 2500)))
        b_elo = int(max(400, min(4000, black_elo if black_elo is not None else 2500)))
        tc_pair = sanitize_time_control(time_control)

        # Normalize clocks length cleanly and avoid Allie's slow autoregressive _clocks()
        # loop when every clock entry is None (e.g. clockless OTB games).
        norm_clocks: list[float | None] | None = None
        if clocks is not None:
            clk_list = list(clocks)
            if len(clk_list) > len(moves):
                clk_list = clk_list[: len(moves)]
            elif len(clk_list) < len(moves):
                clk_list = clk_list + [None] * (len(moves) - len(clk_list))
            norm_clocks = [None if c is None else float(max(0.0, c)) for c in clk_list]

        all_clocks_missing = bool(moves) and (norm_clocks is None or all(c is None for c in norm_clocks))
        if all_clocks_missing:
            # Passing time_control=None skips autoregressive clock imputation (~10x faster).
            tc_arg = None
            clocks_arg = [None] * len(moves)
        else:
            tc_arg = tc_pair
            clocks_arg = norm_clocks if norm_clocks is not None else [None] * len(moves)

        out = self.engine.analyze(
            moves=moves,
            white_elo=w_elo,
            black_elo=b_elo,
            time_control=tc_arg,
            clocks=clocks_arg,
            search=self.search,
        )
        return _finalize_prior_output(
            out["moves"],
            top_k=top_k,
            wdl=tuple(out["wdl"]),
            think_time_sec=out.get("think_time"),
        )


class Maia3Prior(FrozenPrior):
    """Optional adapter for CSSLab/maia3 (clock-blind ablation baseline)."""

    def __init__(self, model_alias: str = "maia3-79m", device: str = "cpu") -> None:
        try:
            from maia3 import uci as maia3_uci  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Maia3Prior requires the optional `maia3` package from "
                "https://github.com/CSSLab/maia3."
            ) from exc
        self.name = model_alias
        self._maia3_uci = maia3_uci
        self.model_alias = model_alias
        self.device = device
        raise NotImplementedError(
            "Maia3Prior runtime wiring is reserved for Colab/GPU evaluations once "
            "CSSLab/maia3 weights are installed. Use Allie22Prior or HeuristicPrior locally."
        )

    def predict_topk(
        self,
        *,
        prefix_uci: str,
        fen: str,
        white_elo: int | None,
        black_elo: int | None,
        time_control: str | tuple[int, int] | None,
        clocks: Sequence[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        raise NotImplementedError


class HeuristicPrior(FrozenPrior):
    """Fast, deterministic, zero-dependency chess prior for CPU smoke tests and fallbacks."""

    name = "heuristic_prior"
    _PIECE_VALUES = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.1,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }
    _CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}
    _EXT_CENTER = {
        chess.C3, chess.D3, chess.E3, chess.F3,
        chess.C4, chess.F4, chess.C5, chess.F5,
        chess.C6, chess.D6, chess.E6, chess.F6,
    }

    def predict_topk(
        self,
        *,
        prefix_uci: str,
        fen: str,
        white_elo: int | None,
        black_elo: int | None,
        time_control: str | tuple[int, int] | None,
        clocks: Sequence[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        board = chess.Board(fen)
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError(f"Position has no legal moves: {fen}")

        scores: list[float] = []
        ucis: list[str] = []
        for mv in legal:
            s = 0.0
            if board.is_castling(mv):
                s += 1.2
            if mv.promotion is not None:
                s += 2.5 if mv.promotion == chess.QUEEN else 0.3
            if board.is_capture(mv):
                attacker = board.piece_at(mv.from_square)
                victim = board.piece_at(mv.to_square)
                a_val = self._PIECE_VALUES[attacker.piece_type] if attacker else 1.0
                v_val = self._PIECE_VALUES[victim.piece_type] if victim else 1.0
                s += 0.6 + 0.25 * (v_val - 0.5 * a_val)
            if board.gives_check(mv):
                s += 0.45
            if mv.to_square in self._CENTER:
                s += 0.45
            elif mv.to_square in self._EXT_CENTER:
                s += 0.22
            if board.is_attacked_by(not board.turn, mv.to_square):
                piece = board.piece_at(mv.from_square)
                p_val = self._PIECE_VALUES[piece.piece_type] if piece else 1.0
                s -= 0.12 * p_val
            s += 1e-3 * ((mv.from_square * 7 + mv.to_square * 13) % 17) / 17.0
            scores.append(s)
            ucis.append(mv.uci())

        arr = np.array(scores, dtype=np.float64)
        arr -= arr.max()
        probs = np.exp(arr)
        probs /= probs.sum()
        move_probs = {u: float(p) for u, p in zip(ucis, probs)}

        mat = 0.0
        for _, piece in board.piece_map().items():
            val = self._PIECE_VALUES[piece.piece_type]
            mat += val if piece.color == board.turn else -val
        w = 1.0 / (1.0 + math.exp(-0.35 * (mat + 0.2)))
        l = 1.0 / (1.0 + math.exp(0.35 * (mat - 0.2)))
        d = max(0.05, 1.0 - max(w, l) * 0.85)
        total = w + d + l
        wdl = (w / total, d / total, l / total)

        last_clk = None
        if clocks:
            for c in reversed(clocks):
                if c is not None:
                    last_clk = float(c)
                    break
        think_proxy = float(np.clip(0.04 * last_clk, 0.2, 45.0)) if last_clk is not None else 3.0

        return _finalize_prior_output(
            move_probs,
            top_k=top_k,
            wdl=wdl,
            think_time_sec=think_proxy,
        )
