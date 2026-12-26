"""Tier 1 Feature Coverage — F6: Unified Thread-Safe ChesSoulEngine Runtime (src/engine.py)."""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

import chess
import numpy as np
import pytest

from tests.e2e.helpers.chess_fixtures import RUY_LOPEZ_12_PLIES, build_fen_after_moves
from tests.e2e.helpers.guards import assert_clock_reserve_safe, require_artifact, require_module
from tests.e2e.helpers.proc_hygiene import assert_no_leaked_stockfish, scan_stockfish_procs

pytestmark = [pytest.mark.tier1, pytest.mark.f6, pytest.mark.live_model]


def test_engine_from_checkpoint_loads_and_analyzes_startpos(live_magnus_engine) -> None:
    """T1-F6-01: ChesSoulEngine loads v2.0 checkpoint, analyzes startpos, ply-0 0.8s pace, JSON to_dict."""
    dec = live_magnus_engine.analyze_position(
        moves_uci=[],
        base_sec=180.0,
        inc_sec=0.0,
        clock_before_sec=180.0,
        opp_clock_sec=180.0,
        temperature=0.0,
    )
    board = chess.Board()
    mv = chess.Move.from_uci(dec.move_uci)
    assert mv in board.legal_moves
    assert dec.move_san == board.san(mv)
    assert len(dec.candidates) >= 5
    assert 0.0 <= float(dec.tactical_gate) <= 1.0
    assert float(dec.base_think_sec) == pytest.approx(0.8, abs=0.25)
    assert len(dec.wdl) == 3 and abs(sum(dec.wdl) - 1.0) < 1e-2
    assert "allie" in str(dec.prior_used).lower() or str(dec.prior_used)
    serialized = json.dumps(dec.to_dict(), allow_nan=False)
    assert dec.move_uci in serialized


def test_engine_middlegame_telemetry_and_latency(live_magnus_engine) -> None:
    """T1-F6-02: Warm middlegame call <500 ms with complete sorted CandidateInfo & TurnDecision telemetry."""
    # Warm-up call
    live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES[:6],
        base_sec=180.0,
        inc_sec=0.0,
        clock_before_sec=150.0,
        opp_clock_sec=150.0,
        temperature=0.0,
    )
    dec = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        inc_sec=0.0,
        clock_before_sec=120.0,
        opp_clock_sec=115.0,
        temperature=0.0,
    )
    board = chess.Board(build_fen_after_moves(RUY_LOPEZ_12_PLIES))
    legal = {m.uci() for m in board.legal_moves}

    assert float(dec.latency_ms) > 0.0 and float(dec.latency_ms) < 500.0, (
        f"Warm live engine latency exceeded budget: {dec.latency_ms:.1f} ms >= 500 ms"
    )
    assert dec.move_uci in legal
    assert len(dec.candidates) >= 5

    probs = [float(c.reranked_prob) for c in dec.candidates]
    assert all(probs[i] >= probs[i + 1] - 1e-6 for i in range(len(probs) - 1)), "Candidates not sorted descending"
    assert sum(probs) <= 1.0 + 1e-3

    for c in dec.candidates:
        assert c.move_uci in legal
        mv = chess.Move.from_uci(c.move_uci)
        assert c.move_san == board.san(mv)
        assert 0.0 <= float(c.prior_prob) <= 1.0
        assert 0.0 <= float(c.reranked_prob) <= 1.0
        assert abs(float(c.logit_delta)) <= 6.0 + 1e-3
        assert float(c.cp_loss) >= -1e-6
        assert 0.0 <= float(c.win_prob_loss) <= 1.0 + 1e-4
        assert bool(c.is_capture) == board.is_capture(mv)
        assert bool(c.is_check) == board.gives_check(mv)

    assert bool(dec.is_tactical_override) == (dec.move_uci != dec.prior_top1_uci)
    assert float(dec.policy_entropy) >= 0.0
    assert 0.0 <= float(dec.sharpness) <= 1.0
    assert float(dec.time_sigma) > 0.0


def test_engine_clock_reserve_guard_and_time_buckets(live_magnus_engine) -> None:
    """T1-F6-03: Clock buckets map accurately and clock-reserve guard clamps every predicted/sampled duration."""
    expected_map = [
        (150.0, "comfortable"),
        (60.0, "moderate"),
        (20.0, "pressured"),
        (4.0, "critical"),
    ]
    for clk, expected_bucket in expected_map:
        dec = live_magnus_engine.analyze_position(
            moves_uci=RUY_LOPEZ_12_PLIES,
            base_sec=180.0,
            inc_sec=0.0,
            clock_before_sec=clk,
            opp_clock_sec=120.0,
            reserve_sec=0.3,
            temperature=0.0,
            rng=np.random.default_rng(42),
        )
        assert dec.time_pressure_bucket == expected_bucket, (
            f"Clock {clk}/180 mapped to {dec.time_pressure_bucket!r} != {expected_bucket!r}"
        )
        assert_clock_reserve_safe(dec.sampled_think_sec, clock_before_sec=clk, inc_sec=0.0, reserve_sec=0.3)
        assert_clock_reserve_safe(dec.median_think_sec, clock_before_sec=clk, inc_sec=0.0, reserve_sec=0.3)
        assert_clock_reserve_safe(dec.expected_think_sec, clock_before_sec=clk, inc_sec=0.0, reserve_sec=0.3)


def test_engine_counterfactual_clock_sweep_output_and_direction(live_magnus_engine) -> None:
    """T1-F6-04: counterfactual_clock_sweep returns 4 ordered clock entries with higher think time at 180s vs 4s."""
    clocks = (180.0, 60.0, 20.0, 4.0)
    rows = live_magnus_engine.counterfactual_clock_sweep(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        inc_sec=0.0,
        clock_values=clocks,
        temperature=0.0,
    )
    assert isinstance(rows, list) and len(rows) == 4
    for entry in rows:
        assert isinstance(entry, dict)
        for req_key in ("move_uci", "tactical_gate", "median_think_sec", "expected_cpl", "time_pressure_bucket"):
            assert req_key in entry, f"Counterfactual entry missing {req_key!r}: {entry}"
        assert math.isfinite(float(entry["median_think_sec"]))
    assert float(rows[0]["median_think_sec"]) > float(rows[-1]["median_think_sec"]), (
        f"Expected 180s median think ({rows[0]['median_think_sec']:.3f}s) > 4s ({rows[-1]['median_think_sec']:.3f}s)"
    )


def test_engine_deterministic_seeding_and_allowed_moves(live_magnus_engine) -> None:
    """T1-F6-05: Identical RNG seed yields identical move & sampled_think_sec; allowed_moves restricts output."""
    d1 = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        clock_before_sec=120.0,
        temperature=0.8,
        rng=np.random.default_rng(12345),
    )
    d2 = live_magnus_engine.analyze_position(
        moves_uci=RUY_LOPEZ_12_PLIES,
        base_sec=180.0,
        clock_before_sec=120.0,
        temperature=0.8,
        rng=np.random.default_rng(12345),
    )
    assert d1.move_uci == d2.move_uci
    assert d1.sampled_think_sec == pytest.approx(d2.sampled_think_sec, abs=1e-6)

    subset = ["g1f3", "e2e4"]
    d_sub = live_magnus_engine.analyze_position(
        moves_uci=[],
        base_sec=180.0,
        clock_before_sec=180.0,
        temperature=0.0,
        allowed_moves=subset,
    )
    assert d_sub.move_uci in set(subset), f"allowed_moves violated: {d_sub.move_uci!r} not in {subset}"


def test_engine_thread_safety_and_clean_resource_close(
    magnus_checkpoint_path: Path, e2e_prior_override: str, e2e_no_stockfish: bool
) -> None:
    """T1-F6-06: 4 concurrent threads share ChesSoulEngine safely via RLock; context manager leaks 0 Stockfish."""
    eng_mod = require_module("src.engine", feature="F6", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)

    before_sf = {p.pid for p in scan_stockfish_procs(pid_in_tree=os.getpid())}
    errors: list[Exception] = []
    results: list[str] = []

    with eng_mod.ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name=e2e_prior_override,
        use_stockfish=not e2e_no_stockfish,
        stockfish_threads=1,
        allie_threads=1,
        device="cpu",
    ) as eng:
        def _worker(clk: float) -> None:
            try:
                dec = eng.analyze_position(
                    moves_uci=RUY_LOPEZ_12_PLIES,
                    base_sec=180.0,
                    clock_before_sec=clk,
                    temperature=0.0,
                )
                results.append(dec.move_uci)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(c,)) for c in (180.0, 90.0, 30.0, 5.0)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            assert not t.is_alive(), "Concurrent ChesSoulEngine thread deadlocked"

        # Double close must also be idempotent
        eng.close()

    assert not errors, f"Concurrent thread errors: {errors}"
    assert len(results) == 4
    assert_no_leaked_stockfish(pid_in_tree=os.getpid(), baseline_pids=before_sf, grace_sec=1.0)
