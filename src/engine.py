"""Unified thread-safe ChesSoul runtime engine wrapping frozen prior + Stockfish + reranker."""

from __future__ import annotations

import atexit
import math
import threading
import time
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np
import torch

from src.dataset_prep import time_pressure_bucket
from src.features import StockfishAnnotator, compute_position_features, find_stockfish_binary
from src.priors import (
    Allie22Prior,
    AllieUnsupportedPositionError,
    FrozenPrior,
    HeuristicPrior,
)
from src.reranker import RerankerConfig, StylePreservingTacticalReranker


def _finite_float(val: float | None, default: float = 0.0) -> float:
    if val is None:
        return default
    f = float(val)
    return f if math.isfinite(f) else default


@dataclass
class CandidateInfo:
    """Telemetry for a single top-K candidate move."""

    move_uci: str
    move_san: str
    prior_prob: float
    reranked_prob: float
    logit_delta: float
    cp_loss: float
    win_prob_loss: float
    is_capture: bool
    is_check: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnDecision:
    """Complete move, pacing, and X-Ray telemetry returned for one engine turn."""

    move_uci: str
    move_san: str
    candidates: list[CandidateInfo]
    wdl: tuple[float, float, float]
    tactical_gate: float
    sharpness: float
    policy_entropy: float
    time_pressure_bucket: str
    base_think_sec: float
    median_think_sec: float
    expected_think_sec: float
    sampled_think_sec: float
    time_mu: float
    time_sigma: float
    expected_cpl: float
    prior_top1_uci: str
    is_tactical_override: bool
    prior_used: str
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "move_uci": self.move_uci,
            "move_san": self.move_san,
            "candidates": [c.to_dict() for c in self.candidates],
            "wdl": [_finite_float(w) for w in self.wdl],
            "tactical_gate": _finite_float(self.tactical_gate),
            "sharpness": _finite_float(self.sharpness),
            "policy_entropy": _finite_float(self.policy_entropy),
            "time_pressure_bucket": self.time_pressure_bucket,
            "base_think_sec": _finite_float(self.base_think_sec),
            "median_think_sec": _finite_float(self.median_think_sec),
            "expected_think_sec": _finite_float(self.expected_think_sec),
            "sampled_think_sec": _finite_float(self.sampled_think_sec),
            "time_mu": _finite_float(self.time_mu),
            "time_sigma": _finite_float(self.time_sigma),
            "expected_cpl": _finite_float(self.expected_cpl),
            "prior_top1_uci": self.prior_top1_uci,
            "is_tactical_override": bool(self.is_tactical_override),
            "prior_used": self.prior_used,
            "latency_ms": _finite_float(self.latency_ms),
        }


_LIVE_ENGINES: weakref.WeakSet["ChesSoulEngine"] = weakref.WeakSet()


@atexit.register
def _cleanup_all_engines() -> None:
    for eng in list(_LIVE_ENGINES):
        try:
            eng.close()
        except Exception:
            pass


class ChesSoulEngine:
    """Thread-safe runtime engine emulating a trained player's moves and clock pacing."""

    def __init__(
        self,
        *,
        model: StylePreservingTacticalReranker,
        prior: FrozenPrior,
        annotator: StockfishAnnotator | None = None,
        checkpoint_meta: dict[str, Any] | None = None,
        player_id: int = 1,
        default_player_elo: int = 3200,
        default_opp_elo: int = 3000,
        top_k: int = 16,
        device: str = "cpu",
    ) -> None:
        self._lock = threading.RLock()
        self.model = model
        self.model.eval()
        self.prior = prior
        self._fallback_prior = HeuristicPrior()
        self.annotator = annotator
        self.checkpoint_meta = checkpoint_meta or {}
        self.player_id = int(player_id)
        self.default_player_elo = int(default_player_elo)
        self.default_opp_elo = int(default_opp_elo)
        self.top_k = int(top_k)
        self.device = torch.device(device)
        self._closed = False
        self._sf_cache: dict[tuple[str, tuple[str, ...]], dict[str, float]] = {}
        _LIVE_ENGINES.add(self)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        prior: FrozenPrior | None = None,
        prior_name: str = "auto",
        stockfish_path: str | None = None,
        stockfish_depth: int | None = None,
        stockfish_time_limit: float | None = None,
        stockfish_threads: int = 1,
        use_stockfish: bool = True,
        allie_threads: int = 2,
        allie_search: int = 0,
        player_elo: int | None = None,
        default_opp_elo: int = 3000,
        device: str = "cpu",
    ) -> "ChesSoulEngine":
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        rcfg = RerankerConfig(**ckpt["config"])
        model = StylePreservingTacticalReranker(rcfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        prior_cfg = ckpt.get("prior_config") or {}
        sf_cfg = ckpt.get("stockfish_config") or {}
        prof_cfg = ckpt.get("player_profile") or {}

        resolved_prior: FrozenPrior
        if prior is not None:
            resolved_prior = prior
        else:
            pname = (prior_name or "auto").lower()
            if pname == "auto":
                backend = str(prior_cfg.get("backend", "allie22")).lower()
                pname = "allie22" if "allie" in backend else "heuristic"
            if pname in {"allie", "allie22", "allie-2.2"}:
                repo = str(prior_cfg.get("repo") or "yimingzhang/allie-2.2")
                resolved_prior = Allie22Prior(
                    repo,
                    search=int(allie_search),
                    threads=int(allie_threads),
                    spin=0.0,
                    backend="rust",
                    fallback_on_unsupported=False,
                )
            elif pname in {"heuristic", "heuristic_prior"}:
                resolved_prior = HeuristicPrior()
            else:
                raise ValueError(f"Unsupported prior_name={prior_name!r}; expected auto, allie22, or heuristic")

        annotator: StockfishAnnotator | None = None
        if use_stockfish:
            sf_bin = find_stockfish_binary(stockfish_path)
            if sf_bin:
                depth = int(stockfish_depth if stockfish_depth is not None else (sf_cfg.get("depth") or 10))
                tlim = float(
                    stockfish_time_limit
                    if stockfish_time_limit is not None
                    else (sf_cfg.get("time_limit") or 0.06)
                )
                annotator = StockfishAnnotator(
                    stockfish_path=sf_bin,
                    depth=depth,
                    time_limit=tlim,
                    threads=int(stockfish_threads),
                )

        default_elo = int(player_elo if player_elo is not None else (prof_cfg.get("default_elo") or 3200))
        return cls(
            model=model,
            prior=resolved_prior,
            annotator=annotator,
            checkpoint_meta=ckpt,
            player_id=1,
            default_player_elo=default_elo,
            default_opp_elo=int(default_opp_elo),
            top_k=int(rcfg.top_k),
            device=device,
        )

    def _resolve_board(self, moves_uci: Sequence[str], fen: str | None) -> tuple[chess.Board, list[str], bool]:
        """Replay moves_uci from startpos or fen and flag whether the board is startpos-rooted."""
        clean_moves = [str(m).strip() for m in (moves_uci or []) if str(m).strip()]
        if fen is None:
            board = chess.Board()
            is_startpos_rooted = True
        else:
            board = chess.Board(fen)
            # Check if fen is already the starting position or reached via clean_moves.
            is_startpos_rooted = board.fen() == chess.STARTING_FEN

        if fen is not None and clean_moves:
            # Determine if clean_moves are from startpos ending at fen OR applied on top of fen.
            try:
                replay = chess.Board()
                for u in clean_moves:
                    mv = chess.Move.from_uci(u)
                    if mv not in replay.legal_moves:
                        raise ValueError("not startpos prefix")
                    replay.push(mv)
                r_ep = replay.ep_square if replay.has_legal_en_passant() else None
                f_ep = board.ep_square if board.has_legal_en_passant() else None
                if (
                    replay.board_fen() == board.board_fen()
                    and replay.turn == board.turn
                    and replay.castling_rights == board.castling_rights
                    and r_ep == f_ep
                ):
                    return replay, clean_moves, True
            except ValueError:
                pass
            # Otherwise treat clean_moves as moves played starting from `fen`.
            is_startpos_rooted = board.fen() == chess.STARTING_FEN
            for u in clean_moves:
                try:
                    mv = chess.Move.from_uci(u)
                except ValueError as exc:
                    raise ValueError(f"Invalid UCI move: {u!r}") from exc
                if mv not in board.legal_moves:
                    raise ValueError(f"Illegal move {u!r} for FEN {board.fen()!r}")
                board.push(mv)
            return board, clean_moves, is_startpos_rooted

        for u in clean_moves:
            try:
                mv = chess.Move.from_uci(u)
            except ValueError as exc:
                raise ValueError(f"Invalid UCI move: {u!r}") from exc
            if mv not in board.legal_moves:
                raise ValueError(f"Illegal move {u!r} for FEN {board.fen()!r}")
            board.push(mv)
        return board, clean_moves, is_startpos_rooted

    def analyze_position(
        self,
        *,
        moves_uci: Sequence[str] = (),
        fen: str | None = None,
        white_elo: int | None = None,
        black_elo: int | None = None,
        base_sec: float = 180.0,
        inc_sec: float = 0.0,
        clocks_after_moves: Sequence[float | None] | None = None,
        clock_before_sec: float | None = None,
        opp_clock_sec: float | None = None,
        prev_think_sec: float | None = None,
        temperature: float = 0.6,
        reserve_sec: float = 0.3,
        allowed_moves: Sequence[str] | None = None,
        rng: np.random.Generator | None = None,
    ) -> TurnDecision:
        """Analyze one position and return a complete TurnDecision (move + pacing + X-Ray)."""
        t0 = time.perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError("ChesSoulEngine has been closed")

            board, clean_moves, is_startpos_rooted = self._resolve_board(moves_uci, fen)
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                raise ValueError(f"Terminal position has no legal moves: {board.fen()}")
            legal_set = {m.uci() for m in legal_moves}

            allowed_filtered: list[str] | None = None
            if allowed_moves is not None:
                allowed_filtered = [m for m in allowed_moves if m in legal_set]
                if not allowed_filtered:
                    raise ValueError(f"allowed_moves {list(allowed_moves)!r} has no overlap with legal moves")

            # Assign ratings from the mover's perspective when omitted.
            if white_elo is None and black_elo is None:
                if board.turn == chess.WHITE:
                    w_elo, b_elo = self.default_player_elo, self.default_opp_elo
                else:
                    w_elo, b_elo = self.default_opp_elo, self.default_player_elo
            else:
                w_elo = int(white_elo if white_elo is not None else self.default_player_elo)
                b_elo = int(black_elo if black_elo is not None else self.default_opp_elo)

            # Build clock history aligned with clean_moves.
            eff_base = max(1.0, float(base_sec))
            eff_inc = max(0.0, float(inc_sec))
            has_live_clock = clock_before_sec is not None
            if clocks_after_moves is not None:
                clks_hist: list[float | None] | None = list(clocks_after_moves)
            elif has_live_clock and clean_moves:
                # Provide plausible trailing clock slots so Allie sees exact current clocks.
                clks_hist = [None] * len(clean_moves)
                if len(clks_hist) >= 1:
                    clks_hist[-1] = float(opp_clock_sec if opp_clock_sec is not None else clock_before_sec)
                if len(clks_hist) >= 2:
                    clks_hist[-2] = float(clock_before_sec)
            else:
                clks_hist = None

            tc_str: str | None = f"{int(round(eff_base))}+{int(round(eff_inc))}" if has_live_clock else None
            prior_used = self.prior.name
            try:
                if not is_startpos_rooted and isinstance(self.prior, Allie22Prior):
                    raise AllieUnsupportedPositionError("Non-startpos custom FEN requires heuristic fallback")
                prior_out = self.prior.predict_topk(
                    prefix_uci=" ".join(clean_moves),
                    fen=board.fen(),
                    white_elo=w_elo,
                    black_elo=b_elo,
                    time_control=tc_str,
                    clocks=clks_hist,
                    top_k=self.top_k,
                )
            except (AllieUnsupportedPositionError, ValueError) as exc:
                if not board.legal_moves.count():
                    raise
                if isinstance(exc, AllieUnsupportedPositionError):
                    prior_out = self._fallback_prior.predict_topk(
                        prefix_uci=" ".join(clean_moves),
                        fen=board.fen(),
                        white_elo=w_elo,
                        black_elo=b_elo,
                        time_control=tc_str,
                        clocks=clks_hist,
                        top_k=self.top_k,
                    )
                    prior_used = "heuristic_fallback"
                else:
                    raise

            # If allowed_moves omits top-K candidates, ensure legal intersection is scored cleanly.
            cand_moves = list(prior_out.moves)
            if allowed_filtered is not None and not any(m in allowed_filtered for m in cand_moves):
                # Inject requested legal moves so searchmoves outside top-K still works cleanly.
                extra_probs = []
                for u in allowed_filtered[: self.top_k]:
                    if prior_out.all_move_logprobs and u in prior_out.all_move_logprobs:
                        lp = float(prior_out.all_move_logprobs[u])
                    else:
                        lp = -8.0
                    extra_probs.append((u, lp))
                extra_probs.sort(key=lambda kv: -kv[1])
                cand_moves = [u for u, _ in extra_probs]
                lps = np.array([lp for _, lp in extra_probs], dtype=np.float32)
                probs_e = np.exp(lps - lps.max()).astype(np.float32)
                probs_e /= max(float(probs_e.sum()), 1e-12)
                prior_out.moves = cand_moves
                prior_out.logits = lps
                prior_out.probs = probs_e

            # Plies 0-1 lack Allie think-time conditioning: default 0.8s opening pace.
            ply = board.ply()
            if ply < 2 or prior_out.think_time_sec is None or not math.isfinite(prior_out.think_time_sec):
                prior_out.think_time_sec = 0.8
            base_think_sec = float(prior_out.think_time_sec)

            # Candidate-restricted Stockfish MultiPV tactical evidence (cached for bitwise determinism).
            cp_scores: dict[str, float] | None = None
            if self.annotator is not None and cand_moves:
                sf_key = (board.epd(), tuple(sorted(cand_moves)))
                cached_cp = self._sf_cache.get(sf_key)
                if cached_cp is not None:
                    cp_scores = cached_cp
                else:
                    cp_scores = self.annotator.score_candidates(board, cand_moves)
                    if len(self._sf_cache) >= 256:
                        self._sf_cache.pop(next(iter(self._sf_cache)))
                    self._sf_cache[sf_key] = cp_scores

            # Build model inputs matching training feature definitions.
            if has_live_clock:
                clk_b = max(0.0, float(clock_before_sec))  # type: ignore[arg-type]
                clk_frac = max(0.0, min(1.5, clk_b / eff_base))
                bucket = time_pressure_bucket(clk_frac)
                opp_c = float(opp_clock_sec) if opp_clock_sec is not None else clk_b
            else:
                clk_b = eff_base
                clk_frac = 0.5
                bucket = "unknown"
                opp_c = eff_base

            row_meta = {
                "move_uci": "",
                "ply": ply,
                "has_clock": has_live_clock,
                "clock_before_sec": clk_b if has_live_clock else None,
                "opp_clock_sec": opp_c if has_live_clock else None,
                "effective_base_sec": eff_base,
                "effective_inc_sec": eff_inc,
                "prev_think_time_sec": prev_think_sec,
                "clock_fraction": clk_frac if has_live_clock else None,
                "time_pressure_bucket": bucket,
            }
            feat = compute_position_features(board, prior_out, cp_scores, row_meta, top_k=self.top_k)

            # Run forward pass once to extract exact deltas and probabilities for X-Ray Inspector.
            with torch.no_grad():
                cf_t = torch.from_numpy(feat["cand_features"]).unsqueeze(0).to(self.device)
                xf_t = torch.from_numpy(feat["context_features"]).unsqueeze(0).to(self.device)
                pl_t = torch.from_numpy(feat["prior_logits"]).unsqueeze(0).to(self.device)
                tlse_t = torch.tensor([float(feat["tail_logsumexp"])], dtype=torch.float32, device=self.device)
                cm_t = torch.from_numpy(feat["cand_mask"]).unsqueeze(0).to(self.device)
                pid_t = torch.tensor([self.player_id], dtype=torch.long, device=self.device)
                fwd = self.model(cf_t, xf_t, pl_t, tlse_t, cm_t, pid_t)
                deltas = fwd["delta"][0].cpu().numpy()
                reranked_probs = fwd["cand_probs"][0].cpu().numpy()

            # Negative temperature clamps deterministically to greedy (0.0).
            eff_temp = max(0.0, float(temperature))
            sim = self.model.simulate_turn(
                cand_moves=cand_moves,
                cand_features=feat["cand_features"],
                context_features=feat["context_features"],
                prior_logits=feat["prior_logits"],
                tail_logsumexp=float(feat["tail_logsumexp"]),
                cand_mask=feat["cand_mask"],
                cand_cpl=feat["cand_cpl"],
                clock_before_sec=clk_b if has_live_clock else max(60.0, eff_base),
                inc_sec=eff_inc,
                reserve_sec=float(reserve_sec) if has_live_clock else 0.0,
                allowed_moves=allowed_filtered,
                player_id=self.player_id,
                temperature=eff_temp,
                rng=rng,
            )

            chosen_uci = str(sim["move_uci"])
            chosen_mv = chess.Move.from_uci(chosen_uci)
            if chosen_mv not in legal_moves:
                raise RuntimeError(f"Engine selected illegal move {chosen_uci!r}")
            chosen_san = board.san(chosen_mv)
            prior_top1 = cand_moves[0] if cand_moves else chosen_uci

            candidates: list[CandidateInfo] = []
            m = len(cand_moves)
            for i in range(m):
                u = cand_moves[i]
                mv = chess.Move.from_uci(u)
                candidates.append(
                    CandidateInfo(
                        move_uci=u,
                        move_san=board.san(mv),
                        prior_prob=float(prior_out.probs[i]),
                        reranked_prob=float(reranked_probs[i]),
                        logit_delta=float(deltas[i]),
                        cp_loss=float(feat["cand_cpl"][i]),
                        win_prob_loss=float(feat["cand_features"][i, 5]),
                        is_capture=board.is_capture(mv),
                        is_check=board.gives_check(mv),
                    )
                )
            candidates.sort(key=lambda c: (-c.reranked_prob, c.move_uci))

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return TurnDecision(
                move_uci=chosen_uci,
                move_san=chosen_san,
                candidates=candidates,
                wdl=prior_out.wdl,
                tactical_gate=float(sim["tactical_gate"]),
                sharpness=float(feat["sharpness"]),
                policy_entropy=float(prior_out.policy_entropy),
                time_pressure_bucket=bucket,
                base_think_sec=base_think_sec,
                median_think_sec=float(sim["median_think_sec"]),
                expected_think_sec=float(sim["expected_think_sec"]),
                sampled_think_sec=float(sim["sampled_think_sec"]),
                time_mu=float(sim["time_mu"]),
                time_sigma=float(sim["time_sigma"]),
                expected_cpl=_finite_float(sim["expected_cpl"], 0.0),
                prior_top1_uci=prior_top1,
                is_tactical_override=(chosen_uci != prior_top1),
                prior_used=prior_used,
                latency_ms=latency_ms,
            )

    def counterfactual_clock_sweep(
        self,
        *,
        moves_uci: Sequence[str] = (),
        fen: str | None = None,
        base_sec: float = 180.0,
        inc_sec: float = 0.0,
        clock_values: Sequence[float] = (180.0, 60.0, 20.0, 4.0),
        temperature: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Evaluate the exact same board across multiple remaining clocks."""
        results: list[dict[str, Any]] = []
        for clk in clock_values:
            dec = self.analyze_position(
                moves_uci=moves_uci,
                fen=fen,
                base_sec=base_sec,
                inc_sec=inc_sec,
                clock_before_sec=float(clk),
                opp_clock_sec=float(base_sec) * 0.5,
                temperature=temperature,
                rng=np.random.default_rng(42),
            )
            results.append(
                {
                    "clock_sec": float(clk),
                    "move_uci": dec.move_uci,
                    "move_san": dec.move_san,
                    "prior_top1_uci": dec.prior_top1_uci,
                    "is_tactical_override": dec.is_tactical_override,
                    "tactical_gate": dec.tactical_gate,
                    "sharpness": dec.sharpness,
                    "median_think_sec": dec.median_think_sec,
                    "expected_think_sec": dec.expected_think_sec,
                    "expected_cpl": dec.expected_cpl,
                    "time_pressure_bucket": dec.time_pressure_bucket,
                    "candidates": [c.to_dict() for c in dec.candidates[:8]],
                }
            )
        return results

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.annotator is not None:
                self.annotator.close()
                self.annotator = None

    def __enter__(self) -> "ChesSoulEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
