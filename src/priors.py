"""Frozen base policy prior interfaces for ChesSoul.

Supported backends:
- ``Allie22Prior``: wraps ``yimingzhang/allie-2.2`` (and ``Allie 2.2S`` via ``search>0``).
- ``Maia3Prior``: wraps ``CSSLab/maia3`` (clock-blind ablation baseline).
- ``HeuristicPrior``: zero-dependency deterministic chess-aware prior for CPU smoke tests.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import chess
import numpy as np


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

    if keep < len(items):
        tail_mass = float(np.sum(probs_all[keep:]))
        tail_lse = float(math.log(max(tail_mass, 1e-30)))
    else:
        tail_lse = -1e9

    return PriorOutput(
        moves=top_moves,
        logits=top_logits,
        probs=top_probs,
        tail_logsumexp=tail_lse,
        wdl=(float(wdl[0]), float(wdl[1]), float(wdl[2])),
        think_time_sec=None if think_time_sec is None else float(think_time_sec),
        policy_entropy=entropy,
        top1_top2_margin=margin,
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
        time_control: str | None,
        clocks: list[float | None] | None,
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
        **load_options,
    ) -> None:
        try:
            from allie.lichess.api import Allie  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Allie22Prior requires the optional `allie` package from "
                "https://github.com/y0mingzhang/allie (see notebooks/chessoul_colab.ipynb "
                "for installation instructions)."
            ) from exc

        self.name = f"allie-2.2s({search})" if search > 0 else "allie-2.2"
        self.search = int(search)
        self.engine = Allie.from_pretrained(repo_or_path, **load_options)

    def predict_topk(
        self,
        *,
        prefix_uci: str,
        fen: str,
        white_elo: int | None,
        black_elo: int | None,
        time_control: str | None,
        clocks: list[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        moves = [m for m in prefix_uci.split() if m]
        w_elo = int(white_elo) if white_elo is not None else 2500
        b_elo = int(black_elo) if black_elo is not None else 2500
        tc = time_control if time_control and time_control not in {"-", "?"} else None
        out = self.engine.analyze(
            moves=moves,
            white_elo=w_elo,
            black_elo=b_elo,
            time_control=tc,
            clocks=clocks,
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
        time_control: str | None,
        clocks: list[float | None] | None,
        top_k: int = 16,
    ) -> PriorOutput:
        raise NotImplementedError


class HeuristicPrior(FrozenPrior):
    """Fast, deterministic, zero-dependency chess prior for CPU smoke tests."""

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
        time_control: str | None,
        clocks: list[float | None] | None,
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
            # Deterministic small tie-breaker so ranking is stable.
            s += 1e-3 * ((mv.from_square * 7 + mv.to_square * 13) % 17) / 17.0
            scores.append(s)
            ucis.append(mv.uci())

        arr = np.array(scores, dtype=np.float64)
        arr -= arr.max()
        probs = np.exp(arr)
        probs /= probs.sum()
        move_probs = {u: float(p) for u, p in zip(ucis, probs)}

        # Rough material WDL proxy.
        mat = 0.0
        for sq, piece in board.piece_map().items():
            val = self._PIECE_VALUES[piece.piece_type]
            mat += val if piece.color == board.turn else -val
        w = 1.0 / (1.0 + math.exp(-0.35 * (mat + 0.2)))
        l = 1.0 / (1.0 + math.exp(0.35 * (mat - 0.2)))
        d = max(0.05, 1.0 - max(w, l) * 0.85)
        total = w + d + l
        wdl = (w / total, d / total, l / total)

        # Simple clock-scaled baseline think-time proxy.
        last_clk = None
        if clocks:
            for c in reversed(clocks):
                if c is not None:
                    last_clk = float(c)
                    break
        if last_clk is not None:
            think_proxy = float(np.clip(0.04 * last_clk, 0.2, 45.0))
        else:
            think_proxy = 3.0

        return _finalize_prior_output(
            move_probs,
            top_k=top_k,
            wdl=wdl,
            think_time_sec=think_proxy,
        )
