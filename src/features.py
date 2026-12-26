"""Candidate feature construction, Stockfish MultiPV annotation, and Parquet caching."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.priors import Allie22Prior, FrozenPrior, HeuristicPrior, PriorOutput

CAND_FEAT_NAMES = (
    "prior_prob",
    "prior_log_prob",
    "prior_rank_norm",
    "prior_gap_to_best",
    "delta_eval",
    "win_prob_loss",
    "eval_scored",
    "engine_rank_norm",
    "is_capture",
    "is_check",
)
CTX_FEAT_NAMES = (
    "sharpness",
    "eval_std",
    "clock_fraction",
    "log_clock_sec",
    "log_opp_clock_sec",
    "clock_diff_norm",
    "log_increment",
    "policy_entropy",
    "top1_top2_margin",
    "ply_norm",
    "prev_think_log",
    "base_think_log",
)
CAND_FEAT_DIM = len(CAND_FEAT_NAMES)  # 10
CTX_FEAT_DIM = len(CTX_FEAT_NAMES)  # 12
CLOCK_CTX_INDICES = (2, 3, 4, 5, 6, 10)  # indices masked in clock-blind ablation
ENGINE_CAND_INDICES = (4, 5, 6, 7)  # indices masked in no-engine ablation
ENGINE_CTX_INDICES = (0, 1)  # sharpness & eval_std masked when engine features are absent

_MOVE_CLASS_TO_ID = {"quiet": 0, "capture": 1, "check": 2, "castling": 3}
_BUCKET_TO_ID = {
    "comfortable": 0,
    "moderate": 1,
    "pressured": 2,
    "critical": 3,
    "unknown": 4,
}


def cp_to_win_prob(cp: float) -> float:
    """Convert centipawn score (mover perspective) to win probability via Lichess sigmoid."""
    x = max(-4000.0, min(4000.0, float(cp)))
    return 1.0 / (1.0 + math.exp(-0.00368208 * x))


def _score_to_cp(score: chess.engine.PovScore, turn: bool) -> float:
    """Convert python-chess PovScore to centipawns from `turn`'s perspective."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate = pov.mate()
        if mate is None:
            return 0.0
        sign = 1.0 if mate > 0 else -1.0
        return sign * max(1000.0, 10000.0 - 100.0 * abs(mate))
    val = pov.score(mate_score=10000)
    return float(val) if val is not None else 0.0


def move_class_id(board: chess.Board, move: chess.Move) -> int:
    if board.is_castling(move):
        return _MOVE_CLASS_TO_ID["castling"]
    if board.gives_check(move):
        return _MOVE_CLASS_TO_ID["check"]
    if board.is_capture(move):
        return _MOVE_CLASS_TO_ID["capture"]
    return _MOVE_CLASS_TO_ID["quiet"]


def find_stockfish_binary(explicit_path: str | None = None) -> str | None:
    """Locate Stockfish binary on PATH or common Ubuntu/Debian/Colab locations."""
    if explicit_path:
        p = Path(explicit_path)
        return str(p) if p.exists() else None
    found = shutil.which("stockfish")
    if found:
        return found
    for candidate in ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish"):
        if Path(candidate).is_file():
            return candidate
    return None


class StockfishAnnotator:
    """Candidate-restricted Stockfish MultiPV evaluator (engine-agnostic UCI contract)."""

    def __init__(
        self,
        stockfish_path: str | None = None,
        *,
        depth: int = 12,
        time_limit: float = 0.05,
        threads: int = 1,
        hash_mb: int = 64,
    ) -> None:
        resolved = find_stockfish_binary(stockfish_path)
        if not resolved:
            raise FileNotFoundError(
                "Stockfish binary not found on PATH or /usr/games/stockfish. "
                "Install with `sudo apt-get install stockfish`."
            )
        self.stockfish_path = resolved
        self.depth = int(depth)
        self.time_limit = float(time_limit)
        self.engine = chess.engine.SimpleEngine.popen_uci(resolved)
        self.engine.configure({"Threads": int(threads), "Hash": int(hash_mb)})

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass

    def __enter__(self) -> "StockfishAnnotator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def score_candidates(self, board: chess.Board, candidate_ucis: list[str]) -> dict[str, float]:
        """Return {move_uci: cp_score} from side-to-move's perspective."""
        moves = []
        for u in candidate_ucis:
            try:
                mv = chess.Move.from_uci(u)
                if mv in board.legal_moves:
                    moves.append(mv)
            except ValueError:
                continue
        if not moves:
            return {}

        info = self.engine.analyse(
            board,
            limit=chess.engine.Limit(depth=self.depth, time=self.time_limit),
            multipv=len(moves),
            root_moves=moves,
        )
        if isinstance(info, dict):
            info = [info]

        scores: dict[str, float] = {}
        for entry in info:
            pv = entry.get("pv")
            sc = entry.get("score")
            if pv and sc is not None:
                scores[pv[0].uci()] = _score_to_cp(sc, board.turn)
        return scores


def compute_position_features(
    board: chess.Board,
    prior_out: PriorOutput,
    cand_cp_scores: dict[str, float] | None,
    row_meta: dict[str, Any],
    *,
    top_k: int = 16,
) -> dict[str, np.ndarray]:
    """Build padded fixed-shape candidate and context feature arrays for one position."""
    k = int(top_k)
    m = min(len(prior_out.moves), k)
    cand_features = np.zeros((k, CAND_FEAT_DIM), dtype=np.float32)
    prior_logits = np.full((k,), -1e9, dtype=np.float32)
    cand_mask = np.zeros((k,), dtype=np.float32)
    cand_cpl = np.zeros((k,), dtype=np.float32)
    cand_move_classes = np.zeros((k,), dtype=np.int64)

    cp_scores_arr = np.zeros((m,), dtype=np.float32)
    scored_flags = np.zeros((m,), dtype=np.float32)
    if cand_cp_scores:
        for i in range(m):
            u = prior_out.moves[i]
            if u in cand_cp_scores:
                cp_scores_arr[i] = float(cand_cp_scores[u])
                scored_flags[i] = 1.0

    has_any_eval = bool(scored_flags.sum() > 0)
    if has_any_eval:
        valid_cps = cp_scores_arr[scored_flags > 0]
        best_cp = float(valid_cps.max())
        best_wp = cp_to_win_prob(best_cp)
        order = np.argsort(-np.where(scored_flags > 0, cp_scores_arr, -1e9), kind="stable")
        eng_ranks = np.zeros((m,), dtype=np.float32)
        for r, idx in enumerate(order):
            eng_ranks[idx] = float(r) / max(1.0, float(m - 1))
        wps = np.array([cp_to_win_prob(float(c)) for c in cp_scores_arr], dtype=np.float32)
        valid_wps = wps[scored_flags > 0]
        eval_std = float(np.std(valid_wps)) if len(valid_wps) > 1 else 0.0
        if len(valid_wps) > 1:
            sorted_wps = np.sort(valid_wps)[::-1]
            wp_gap = float(sorted_wps[0] - sorted_wps[1])
            sharpness = float(np.clip(2.0 * wp_gap + 1.5 * eval_std, 0.0, 1.0))
        else:
            sharpness = 0.0
    else:
        best_cp = 0.0
        best_wp = 0.5
        eng_ranks = np.linspace(0.0, 1.0, num=max(1, m), dtype=np.float32)
        wps = np.full((m,), 0.5, dtype=np.float32)
        eval_std = 0.0
        sharpness = 0.0

    best_prior_logp = float(prior_out.logits[0]) if m > 0 else 0.0
    for i in range(m):
        u = prior_out.moves[i]
        mv = chess.Move.from_uci(u)
        prob = float(prior_out.probs[i])
        logp = float(prior_out.logits[i])
        rank_norm = float(i) / max(1.0, float(m - 1))
        gap_to_best = logp - best_prior_logp

        if scored_flags[i] > 0:
            raw_cpl = max(0.0, best_cp - float(cp_scores_arr[i]))
            delta_eval = float(np.clip(-raw_cpl / 100.0, -10.0, 0.0))
            wp_loss = float(np.clip(best_wp - float(wps[i]), 0.0, 1.0))
            cand_cpl[i] = float(min(raw_cpl, 1000.0))
        else:
            delta_eval = 0.0
            wp_loss = 0.0
            cand_cpl[i] = 0.0

        is_cap = 1.0 if board.is_capture(mv) else 0.0
        is_chk = 1.0 if board.gives_check(mv) else 0.0
        cand_features[i] = np.array(
            [
                prob,
                max(logp, -12.0),
                rank_norm,
                max(gap_to_best, -12.0),
                delta_eval,
                wp_loss,
                scored_flags[i],
                eng_ranks[i],
                is_cap,
                is_chk,
            ],
            dtype=np.float32,
        )
        prior_logits[i] = logp
        cand_mask[i] = 1.0
        cand_move_classes[i] = move_class_id(board, mv)

    # Clock and contextual features.
    has_clock = bool(row_meta.get("has_clock", False))
    clk_frac_val = row_meta.get("clock_fraction")
    clk_before = row_meta.get("clock_before_sec")
    opp_clk = row_meta.get("opp_clock_sec")
    eff_base = row_meta.get("effective_base_sec") or 180.0
    eff_inc = row_meta.get("effective_inc_sec") or 0.0
    prev_think = row_meta.get("prev_think_time_sec")
    ply = int(row_meta.get("ply", 0))

    if has_clock and clk_before is not None and not np.isnan(float(clk_before)):
        clk_f = float(np.clip(float(clk_frac_val if clk_frac_val is not None else float(clk_before) / max(1.0, float(eff_base))), 0.0, 1.5))
        log_clk = float(math.log1p(max(0.0, float(clk_before))))
        opp_c = float(opp_clk) if (opp_clk is not None and not np.isnan(float(opp_clk))) else float(clk_before)
        log_opp_clk = float(math.log1p(max(0.0, opp_c)))
        clk_diff_norm = float(np.clip((float(clk_before) - opp_c) / max(1.0, float(eff_base)), -1.0, 1.0))
    else:
        clk_f = 0.5
        log_clk = float(math.log1p(max(0.0, float(eff_base) * 0.5)))
        log_opp_clk = log_clk
        clk_diff_norm = 0.0

    log_inc = float(math.log1p(max(0.0, float(eff_inc))))
    prev_t_log = float(math.log1p(max(0.0, float(prev_think)))) if (prev_think is not None and not np.isnan(float(prev_think))) else 0.0
    base_t = prior_out.think_time_sec if prior_out.think_time_sec is not None else 2.5
    base_t_log = float(math.log1p(max(0.0, float(base_t))))

    context_features = np.array(
        [
            sharpness,
            eval_std,
            clk_f,
            log_clk,
            log_opp_clk,
            clk_diff_norm,
            log_inc,
            float(prior_out.policy_entropy),
            float(prior_out.top1_top2_margin),
            float(min(ply, 120)) / 120.0,
            prev_t_log,
            base_t_log,
        ],
        dtype=np.float32,
    )

    # Target mapping WITHOUT injecting the played move into the candidate set.
    actual_uci = str(row_meta.get("move_uci", ""))
    target_idx = -1
    if prior_out.all_move_logprobs and actual_uci in prior_out.all_move_logprobs:
        target_outside_logp = float(prior_out.all_move_logprobs[actual_uci])
    else:
        n_outside = max(1.0, float(board.legal_moves.count() - m))
        target_outside_logp = float(prior_out.tail_logsumexp - math.log(n_outside))
    target_cpl = 0.0
    target_move_class = 0
    if actual_uci:
        try:
            actual_mv = chess.Move.from_uci(actual_uci)
            target_move_class = move_class_id(board, actual_mv)
        except ValueError:
            target_move_class = 0
        if actual_uci in prior_out.moves[:m]:
            target_idx = prior_out.moves[:m].index(actual_uci)
            target_cpl = float(cand_cpl[target_idx])
            target_outside_logp = -1e9
        elif cand_cp_scores and actual_uci in cand_cp_scores:
            target_cpl = float(min(max(0.0, best_cp - float(cand_cp_scores[actual_uci])), 1000.0))

    cand_moves_arr = np.full((k,), "", dtype="<U5")
    for i in range(m):
        cand_moves_arr[i] = prior_out.moves[i]

    raw_think = row_meta.get("think_time_sec")
    has_think_target = (
        has_clock
        and raw_think is not None
        and not np.isnan(float(raw_think))
        and ply >= 2
    )
    think_target = float(max(0.0, float(raw_think))) if has_think_target else 0.0
    bucket_str = str(row_meta.get("time_pressure_bucket", "unknown"))

    return {
        "cand_moves": cand_moves_arr,
        "cand_features": cand_features,
        "context_features": context_features,
        "prior_logits": prior_logits,
        "tail_logsumexp": np.array(prior_out.tail_logsumexp, dtype=np.float32),
        "cand_mask": cand_mask,
        "cand_cpl": cand_cpl,
        "cand_move_classes": cand_move_classes,
        "sharpness": np.array(sharpness, dtype=np.float32),
        "target_idx": np.array(target_idx, dtype=np.int64),
        "target_outside_logp": np.array(target_outside_logp, dtype=np.float32),
        "target_cpl": np.array(target_cpl, dtype=np.float32),
        "target_move_class": np.array(target_move_class, dtype=np.int64),
        "think_time_sec": np.array(think_target, dtype=np.float32),
        "has_clock": np.array(1.0 if has_think_target else 0.0, dtype=np.float32),
        "clock_before_sec": np.array(
            float(clk_before) if (clk_before is not None and not np.isnan(float(clk_before))) else float(eff_base),
            dtype=np.float32,
        ),
        "clock_fraction": np.array(clk_f, dtype=np.float32),
        "base_think_sec": np.array(max(0.0, float(base_t)), dtype=np.float32),
        "bucket_id": np.array(_BUCKET_TO_ID.get(bucket_str, 4), dtype=np.int64),
    }


def _featurize_row(
    row: dict[str, Any],
    prior: FrozenPrior,
    annotator: StockfishAnnotator | None,
    top_k: int,
) -> dict[str, np.ndarray]:
    board = chess.Board(row["fen"])
    clocks_raw = json.loads(row["prefix_clocks_json"]) if row.get("prefix_clocks_json") else None
    tc_raw = row.get("time_control_raw") or None
    w_elo_raw = row.get("white_elo")
    b_elo_raw = row.get("black_elo")
    prior_out = prior.predict_topk(
        prefix_uci=row.get("prefix_uci") or "",
        fen=row["fen"],
        white_elo=None if pd.isna(w_elo_raw) else int(w_elo_raw),
        black_elo=None if pd.isna(b_elo_raw) else int(b_elo_raw),
        time_control=tc_raw,
        clocks=clocks_raw,
        top_k=top_k,
    )

    cp_scores: dict[str, float] | None = None
    if annotator is not None:
        to_score = list(prior_out.moves)
        actual_uci = row.get("move_uci")
        if actual_uci and actual_uci not in to_score:
            to_score.append(actual_uci)
        cp_scores = annotator.score_candidates(board, to_score)

    return compute_position_features(board, prior_out, cp_scores, row, top_k=top_k)


_WORKER_PRIOR: FrozenPrior | None = None
_WORKER_ANNOTATOR: StockfishAnnotator | None = None


def _cleanup_featurize_worker(*, force: bool = False) -> None:
    global _WORKER_ANNOTATOR
    ann = _WORKER_ANNOTATOR
    _WORKER_ANNOTATOR = None
    if ann is None:
        return
    if not force:
        try:
            ann.close()
            return
        except Exception:
            pass
    # Non-blocking fallback for atexit (python-chess quit() can deadlock during shutdown).
    try:
        transport = getattr(ann.engine, "transport", None)
        if transport is not None:
            pid = transport.get_pid()
            if pid:
                import os
                import signal

                os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


def _shutdown_featurize_worker(barrier: Any | None = None) -> bool:
    if barrier is not None:
        try:
            barrier.wait(timeout=10.0)
        except Exception:
            pass
    _cleanup_featurize_worker(force=False)
    return True


def _init_featurize_worker(config: dict[str, Any]) -> None:
    import atexit

    global _WORKER_PRIOR, _WORKER_ANNOTATOR
    prior_type: str = config["prior_type"]
    allie_repo: str = config["allie_repo"]
    allie_search: int = int(config["allie_search"])
    use_stockfish: bool = bool(config["use_stockfish"])
    stockfish_path: str | None = config["stockfish_path"]
    depth: int = int(config["depth"])
    time_limit: float = float(config["time_limit"])

    if prior_type == "allie22":
        _WORKER_PRIOR = Allie22Prior(
            allie_repo,
            search=allie_search,
            threads=1,
            spin=0.0,
            backend="rust",
        )
    else:
        _WORKER_PRIOR = HeuristicPrior()

    _WORKER_ANNOTATOR = None
    if use_stockfish:
        _WORKER_ANNOTATOR = StockfishAnnotator(
            stockfish_path=stockfish_path,
            depth=depth,
            time_limit=time_limit,
            threads=1,
        )
    atexit.register(lambda: _cleanup_featurize_worker(force=True))


def _featurize_chunk_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker featurizing one game-aligned chunk using persistent Allie + Stockfish instances."""
    import os

    assert _WORKER_PRIOR is not None, "Featurize worker prior not initialized"
    chunk_idx: int = int(payload["chunk_idx"])
    items: list[tuple[int, dict[str, Any]]] = payload["items"]
    top_k: int = int(payload["top_k"])
    chunk_path_str: str | None = payload["chunk_path"]

    orig_indices: list[int] = []
    feats: list[dict[str, np.ndarray]] = []
    for orig_idx, row in items:
        orig_indices.append(int(orig_idx))
        feats.append(_featurize_row(row, _WORKER_PRIOR, _WORKER_ANNOTATOR, top_k))

    keys = list(feats[0].keys())
    stacked: dict[str, np.ndarray] = {k: np.stack([f[k] for f in feats], axis=0) for k in keys}
    stacked["orig_indices"] = np.array(orig_indices, dtype=np.int64)

    if chunk_path_str is not None:
        cp = Path(chunk_path_str)
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **stacked)
        os.replace(tmp, cp)

    return {"chunk_idx": chunk_idx, "chunk_path": chunk_path_str, "n_rows": len(orig_indices), "data": None if chunk_path_str else stacked}


def _featurize_shard_worker(payload: dict[str, Any]) -> list[tuple[int, dict[str, np.ndarray]]]:
    """Backwards-compatible single-call worker processing a list of (orig_idx, row)."""
    prior_type: str = payload["prior_type"]
    allie_repo: str = payload["allie_repo"]
    allie_search: int = int(payload["allie_search"])
    use_stockfish: bool = bool(payload["use_stockfish"])
    stockfish_path: str | None = payload["stockfish_path"]
    depth: int = int(payload["depth"])
    time_limit: float = float(payload["time_limit"])
    top_k: int = int(payload["top_k"])

    prior: FrozenPrior = (
        Allie22Prior(allie_repo, search=allie_search, threads=1, spin=0.0, backend="rust")
        if prior_type == "allie22"
        else HeuristicPrior()
    )
    annotator: StockfishAnnotator | None = (
        StockfishAnnotator(stockfish_path=stockfish_path, depth=depth, time_limit=time_limit, threads=1)
        if use_stockfish
        else None
    )
    results: list[tuple[int, dict[str, np.ndarray]]] = []
    try:
        for orig_idx, row in payload["items"]:
            results.append((orig_idx, _featurize_row(row, prior, annotator, top_k)))
    finally:
        if annotator is not None:
            annotator.close()
    return results


def featurize_parquet(
    parquet_path: str | Path,
    prior: FrozenPrior,
    annotator: StockfishAnnotator | None = None,
    *,
    out_npz_path: str | Path | None = None,
    top_k: int = 16,
    max_rows: int | None = None,
    player_index: int = 1,
    show_progress: bool = False,
) -> dict[str, np.ndarray]:
    """Featurize a ChesSoul decision Parquet shard into a stacked NPZ tensor dictionary."""
    df = pd.read_parquet(parquet_path)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[: int(max_rows)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Empty Parquet shard: {parquet_path}")

    # Map game_id strings to deterministic integer IDs for game-clustered bootstrapping.
    game_id_map: dict[str, int] = {}
    records: list[dict[str, np.ndarray]] = []
    game_ids: list[int] = []
    player_ids: list[int] = []

    iterator = df.to_dict(orient="records")
    if show_progress:
        iterator = tqdm(iterator, total=len(df), desc=f"featurize:{Path(parquet_path).stem}")

    for row in iterator:
        feat = _featurize_row(row, prior, annotator, top_k)
        records.append(feat)
        gid_str = str(row["game_id"])
        if gid_str not in game_id_map:
            game_id_map[gid_str] = len(game_id_map)
        game_ids.append(game_id_map[gid_str])
        player_ids.append(int(player_index))

    keys = list(records[0].keys())
    stacked: dict[str, np.ndarray] = {k: np.stack([r[k] for r in records], axis=0) for k in keys}
    stacked["game_id"] = np.array(game_ids, dtype=np.int64)
    stacked["player_id"] = np.array(player_ids, dtype=np.int64)

    if out_npz_path is not None:
        out = Path(out_npz_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **stacked)

    return stacked


def _queue_featurize_worker(
    worker_cfg: dict[str, Any],
    task_q: Any,
    result_q: Any,
) -> None:
    import traceback

    try:
        _init_featurize_worker(worker_cfg)
        while True:
            pl = task_q.get()
            if pl is None:
                break
            res = _featurize_chunk_worker(pl)
            result_q.put(("ok", res))
    except Exception:
        result_q.put(("err", traceback.format_exc()))
    finally:
        _cleanup_featurize_worker(force=False)


def featurize_parquet_parallel(
    parquet_path: str | Path,
    *,
    prior_type: str = "allie22",
    allie_repo: str = "yimingzhang/allie-2.2",
    allie_search: int = 0,
    use_stockfish: bool = True,
    stockfish_path: str | None = None,
    depth: int = 8,
    time_limit: float = 0.03,
    workers: int = 4,
    out_npz_path: str | Path | None = None,
    top_k: int = 16,
    max_rows: int | None = None,
    player_index: int = 1,
    chunk_games: int = 10,
    max_chunks: int | None = None,
) -> dict[str, np.ndarray] | None:
    """Resumable game-chunked parallel featurization preserving deterministic order and KV locality."""
    import multiprocessing as mp
    import os
    import time

    t0 = time.perf_counter()
    df = pd.read_parquet(parquet_path)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[: int(max_rows)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Empty Parquet shard: {parquet_path}")

    rows = df.to_dict(orient="records")
    n_rows = len(rows)
    stem = Path(parquet_path).stem

    # Group row indices by game_id so each chunk keeps full Allie KV-cache locality.
    game_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, row in enumerate(rows):
        gid = str(row["game_id"])
        game_groups.setdefault(gid, []).append((idx, row))
    for gid in game_groups:
        game_groups[gid].sort(key=lambda pair: int(pair[1]["ply"]))

    sorted_gids = sorted(game_groups.keys())
    cg = max(1, int(chunk_games))
    raw_chunks: list[list[tuple[int, dict[str, Any]]]] = []
    for start in range(0, len(sorted_gids), cg):
        items: list[tuple[int, dict[str, Any]]] = []
        for gid in sorted_gids[start : start + cg]:
            items.extend(game_groups[gid])
        if items:
            raw_chunks.append(items)

    out_path = Path(out_npz_path) if out_npz_path is not None else None
    chunk_dir = (out_path.parent / ".chunks") if out_path is not None else None
    chunk_prefix = f"{out_path.stem}_r{n_rows}_chunk_" if out_path is not None else ""
    if chunk_dir is not None:
        chunk_dir.mkdir(parents=True, exist_ok=True)

    chunk_paths: list[Path | None] = [
        (chunk_dir / f"{chunk_prefix}{c_idx:04d}.npz") if chunk_dir is not None else None
        for c_idx in range(len(raw_chunks))
    ]

    pending_payloads: list[dict[str, Any]] = []
    in_memory_chunks: dict[int, dict[str, np.ndarray]] = {}
    done_rows = 0
    reused_chunks = 0
    for c_idx, items in enumerate(raw_chunks):
        cp = chunk_paths[c_idx]
        if cp is not None and cp.is_file():
            reused_chunks += 1
            done_rows += len(items)
            continue
        pending_payloads.append(
            {
                "chunk_idx": c_idx,
                "items": items,
                "top_k": top_k,
                "chunk_path": str(cp) if cp is not None else None,
            }
        )

    if reused_chunks > 0:
        print(
            f"[features] {stem}: reusing {reused_chunks}/{len(raw_chunks)} cached chunks ({done_rows}/{n_rows} rows)",
            flush=True,
        )

    remaining_after_batch = 0
    if max_chunks is not None and max_chunks > 0 and len(pending_payloads) > max_chunks:
        remaining_after_batch = len(pending_payloads) - max_chunks
        pending_payloads = pending_payloads[:max_chunks]

    if pending_payloads:
        worker_cfg = {
            "prior_type": prior_type,
            "allie_repo": allie_repo,
            "allie_search": allie_search,
            "use_stockfish": use_stockfish,
            "stockfish_path": stockfish_path,
            "depth": depth,
            "time_limit": time_limit,
        }
        n_workers = max(1, min(int(workers), len(pending_payloads)))
        if n_workers == 1:
            _init_featurize_worker(worker_cfg)
            try:
                for pl in pending_payloads:
                    res = _featurize_chunk_worker(pl)
                    done_rows += int(res["n_rows"])
                    if res["data"] is not None:
                        in_memory_chunks[res["chunk_idx"]] = res["data"]
                    print(
                        f"[features] {stem}: {done_rows}/{n_rows} rows ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
            finally:
                _cleanup_featurize_worker(force=False)
        else:
            ctx = mp.get_context("spawn")
            task_q = ctx.Queue()
            result_q = ctx.Queue()
            for pl in pending_payloads:
                task_q.put(pl)
            for _ in range(n_workers):
                task_q.put(None)
            procs = [
                ctx.Process(target=_queue_featurize_worker, args=(worker_cfg, task_q, result_q))
                for _ in range(n_workers)
            ]
            for p in procs:
                p.start()
            try:
                completed = 0
                while completed < len(pending_payloads):
                    status, payload_out = result_q.get()
                    if status == "err":
                        raise RuntimeError(f"Featurize worker failed:\n{payload_out}")
                    completed += 1
                    done_rows += int(payload_out["n_rows"])
                    if payload_out["data"] is not None:
                        in_memory_chunks[payload_out["chunk_idx"]] = payload_out["data"]
                    print(
                        f"[features] {stem}: {done_rows}/{n_rows} rows ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
            finally:
                for p in procs:
                    p.join(timeout=15.0)
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=5.0)
                        if p.is_alive():
                            p.kill()

    if remaining_after_batch > 0:
        print(
            f"[features] {stem}: paused with {remaining_after_batch} chunks remaining (run again to resume)",
            flush=True,
        )
        return None

    # Reassemble chunks into exact original row order.
    sample_data: dict[str, np.ndarray] | None = None
    chunk_arrays: list[dict[str, np.ndarray]] = []
    for c_idx in range(len(raw_chunks)):
        cp = chunk_paths[c_idx]
        if cp is not None:
            with np.load(cp, allow_pickle=False) as d:
                cdata = {k: d[k] for k in d.files}
        else:
            cdata = in_memory_chunks[c_idx]
        if sample_data is None:
            sample_data = cdata
        chunk_arrays.append(cdata)

    assert sample_data is not None, "No feature chunks produced"
    feat_keys = [k for k in sample_data.keys() if k != "orig_indices"]
    stacked: dict[str, np.ndarray] = {}
    for k in feat_keys:
        arr0 = sample_data[k]
        stacked[k] = np.empty((n_rows,) + arr0.shape[1:], dtype=arr0.dtype)

    seen_mask = np.zeros((n_rows,), dtype=bool)
    for cdata in chunk_arrays:
        oidx = cdata["orig_indices"]
        seen_mask[oidx] = True
        for k in feat_keys:
            stacked[k][oidx] = cdata[k]
    assert bool(seen_mask.all()), f"Missing {int((~seen_mask).sum())} rows after chunk reassembly"

    game_id_map: dict[str, int] = {}
    game_ids: list[int] = []
    player_ids: list[int] = []
    for row in rows:
        gid_str = str(row["game_id"])
        if gid_str not in game_id_map:
            game_id_map[gid_str] = len(game_id_map)
        game_ids.append(game_id_map[gid_str])
        player_ids.append(int(player_index))

    stacked["game_id"] = np.array(game_ids, dtype=np.int64)
    stacked["player_id"] = np.array(player_ids, dtype=np.int64)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_final = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_final, **stacked)
        os.replace(tmp_final, out_path)
        for cp in chunk_paths:
            if cp is not None and cp.is_file():
                cp.unlink()
        if chunk_dir is not None and chunk_dir.is_dir():
            try:
                chunk_dir.rmdir()
            except OSError:
                pass

    return stacked


def load_npz_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main(argv: list[str] | None = None) -> int:
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description="Precompute ChesSoul features from Parquet splits")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with {player_id}_{split}.parquet")
    parser.add_argument("--player-id", type=str, default="magnus_carlsen")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for NPZ caches")
    parser.add_argument("--prior", choices=["allie22", "heuristic"], default="allie22")
    parser.add_argument("--allie-repo", type=str, default="yimingzhang/allie-2.2")
    parser.add_argument("--allie-search", type=int, default=0, help="0 for Allie 2.2, >0 for Allie 2.2S")
    parser.add_argument("--stockfish", type=str, default=None, help="Path to Stockfish binary")
    parser.add_argument("--no-stockfish", action="store_true", help="Skip Stockfish annotation")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--time-limit", type=float, default=0.03)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Parallel game-chunked workers")
    parser.add_argument("--chunk-games", type=int, default=10, help="Games per resumable checkpoint chunk")
    parser.add_argument("--max-chunks", type=int, default=None, help="Pause after processing N pending chunks")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val", "test"],
        help="Subset of splits to featurize",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip splits whose NPZ already exists")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_stockfish = not args.no_stockfish
    sf_path = find_stockfish_binary(args.stockfish) if use_stockfish else None
    if use_stockfish and not sf_path:
        raise FileNotFoundError(
            "Stockfish binary not found on PATH or /usr/games/stockfish. Pass --no-stockfish or install stockfish."
        )

    prior_name = (
        (f"allie-2.2s({args.allie_search})" if args.allie_search > 0 else "allie-2.2")
        if args.prior == "allie22"
        else "heuristic_prior"
    )

    manifest_path = out_dir / "feature_manifest.json"
    split_counts: dict[str, int] = {}
    if manifest_path.is_file():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(old_manifest.get("splits"), dict):
                split_counts.update({str(k): int(v) for k, v in old_manifest["splits"].items()})
        except Exception:
            pass

    selected_splits = list(args.splits)
    if int(args.workers) > 1:
        for split in selected_splits:
            pq_path = data_dir / f"{args.player_id}_{split}.parquet"
            if not pq_path.exists():
                print(f"[features] Skipping missing shard: {pq_path}", flush=True)
                continue
            npz_path = out_dir / f"{args.player_id}_{split}.npz"
            if args.skip_existing and npz_path.exists():
                with np.load(npz_path, allow_pickle=False) as existing:
                    split_counts[split] = int(len(existing["target_idx"]))
                print(f"[features] Reusing existing {npz_path} ({split_counts[split]} rows)", flush=True)
                continue
            stacked = featurize_parquet_parallel(
                pq_path,
                prior_type=args.prior,
                allie_repo=args.allie_repo,
                allie_search=args.allie_search,
                use_stockfish=use_stockfish,
                stockfish_path=sf_path,
                depth=args.depth,
                time_limit=args.time_limit,
                workers=args.workers,
                out_npz_path=npz_path,
                top_k=args.top_k,
                max_rows=args.max_rows,
                chunk_games=args.chunk_games,
                max_chunks=args.max_chunks,
            )
            if stacked is None:
                return 0
            split_counts[split] = int(len(stacked["target_idx"]))
            print(f"[features] Wrote {npz_path} ({split_counts[split]} rows)", flush=True)
    else:
        prior: FrozenPrior = (
            Allie22Prior(args.allie_repo, search=args.allie_search, threads=1, spin=0.0, backend="rust")
            if args.prior == "allie22"
            else HeuristicPrior()
        )
        annotator: StockfishAnnotator | None = None
        if use_stockfish:
            annotator = StockfishAnnotator(
                stockfish_path=sf_path,
                depth=args.depth,
                time_limit=args.time_limit,
                threads=args.threads,
            )
        try:
            for split in selected_splits:
                pq_path = data_dir / f"{args.player_id}_{split}.parquet"
                if not pq_path.exists():
                    print(f"[features] Skipping missing shard: {pq_path}", flush=True)
                    continue
                npz_path = out_dir / f"{args.player_id}_{split}.npz"
                if args.skip_existing and npz_path.exists():
                    with np.load(npz_path, allow_pickle=False) as existing:
                        split_counts[split] = int(len(existing["target_idx"]))
                    print(f"[features] Reusing existing {npz_path} ({split_counts[split]} rows)", flush=True)
                    continue
                stacked = featurize_parquet(
                    pq_path,
                    prior,
                    annotator,
                    out_npz_path=npz_path,
                    top_k=args.top_k,
                    max_rows=args.max_rows,
                    show_progress=True,
                )
                split_counts[split] = int(len(stacked["target_idx"]))
                print(f"[features] Wrote {npz_path} ({split_counts[split]} rows)", flush=True)
        finally:
            if annotator is not None:
                annotator.close()

    # Keep manifest counts accurate for any split NPZs already on disk.
    for sp in ("train", "val", "test"):
        sp_npz = out_dir / f"{args.player_id}_{sp}.npz"
        if sp not in split_counts and sp_npz.is_file():
            with np.load(sp_npz, allow_pickle=False) as existing:
                split_counts[sp] = int(len(existing["target_idx"]))

    manifest = {
        "player_id": args.player_id,
        "prior_name": prior_name,
        "prior_repo": args.allie_repo if args.prior == "allie22" else None,
        "allie_search": int(args.allie_search) if args.prior == "allie22" else 0,
        "top_k": int(args.top_k),
        "stockfish_enabled": use_stockfish,
        "stockfish_depth": int(args.depth) if use_stockfish else None,
        "stockfish_time_limit": float(args.time_limit) if use_stockfish else None,
        "stockfish_nodes": None,
        "workers": int(args.workers),
        "splits": split_counts,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[features] Wrote {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
