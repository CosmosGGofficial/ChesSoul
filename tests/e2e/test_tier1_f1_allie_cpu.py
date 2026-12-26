"""Tier 1 Feature Coverage — F1: Allie 2.2 CPU (rust/allie-fast) Install & Weight Cache."""

from __future__ import annotations

import math
import statistics
import subprocess
import time
from pathlib import Path

import chess
import numpy as np
import pytest

from tests.e2e.helpers.chess_fixtures import (
    RUY_LOPEZ_5_PLIES,
    RUY_LOPEZ_6_PLIES,
    RUY_LOPEZ_12_PLIES,
    build_fen_after_moves,
)
from tests.e2e.helpers.guards import require_artifact, require_module

pytestmark = [pytest.mark.tier1, pytest.mark.f1]


def test_install_script_exists_and_shell_valid(repo_root: Path) -> None:
    """T1-F1-01: scripts/install_allie_cpu.sh exists, passes bash -n, uses --no-deps and zero CUDA."""
    script = require_artifact(
        repo_root / "scripts" / "install_allie_cpu.sh",
        feature="F1",
        milestone="M1",
        min_bytes=100,
        hint="Create reproducible CPU Allie 2.2 install script at scripts/install_allie_cpu.sh.",
    )
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=15)
    assert syntax.returncode == 0, f"bash -n failed on {script}:\n{syntax.stderr}"
    text = script.read_text(encoding="utf-8")
    assert "--no-deps" in text, "install_allie_cpu.sh must install `allie` with `--no-deps` to protect CPU torch"
    assert "allie-fast" in text or "allie_fast" in text, "install_allie_cpu.sh must compile rust/allie-fast"
    lowered = text.lower()
    assert "pytorch-cu128" not in lowered and "cu128" not in lowered, (
        "install_allie_cpu.sh must never pull CUDA cu128 PyTorch wheels"
    )


def test_allie_and_allie_fast_importable_with_cpu_torch() -> None:
    """T1-F1-02: allie, allie_fast, huggingface_hub, safetensors import cleanly with CPU-only torch."""
    torch = require_module("torch", feature="F1", milestone="M1")
    require_module("huggingface_hub", feature="F1", milestone="M1", hint="Run scripts/install_allie_cpu.sh")
    require_module("safetensors", feature="F1", milestone="M1", hint="Run scripts/install_allie_cpu.sh")
    require_module("allie", feature="F1", milestone="M1", hint="Run scripts/install_allie_cpu.sh")
    allie_fast = require_module("allie_fast", feature="F1", milestone="M1", hint="Build rust/allie-fast in M1")

    assert hasattr(allie_fast, "Engine"), "allie_fast missing Engine class"
    assert torch.version.cuda is None or "+cpu" in torch.__version__, (
        f"Expected CPU-only torch in .venv, got torch=={torch.__version__} (cuda={torch.version.cuda})"
    )


def test_allie22_prior_valid_legal_distribution_and_wdl() -> None:
    """T1-F1-03: Allie22Prior returns legal top-K moves, exact tail mass, WDL, think time, and full logprobs."""
    require_module("allie_fast", feature="F1", milestone="M1", hint="Build rust/allie-fast in M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")

    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)
    fen = build_fen_after_moves(RUY_LOPEZ_5_PLIES)
    board = chess.Board(fen)

    out = prior.predict_topk(
        prefix_uci=" ".join(RUY_LOPEZ_5_PLIES),
        fen=fen,
        white_elo=2850,
        black_elo=2800,
        time_control="180+0",
        clocks=[180.0, 180.0, 179.0, 178.0, 177.0],
        top_k=16,
    )
    assert len(out.moves) == min(16, board.legal_moves.count())
    legal_ucis = {m.uci() for m in board.legal_moves}
    assert all(m in legal_ucis for m in out.moves), f"Illegal move returned by Allie22Prior: {out.moves}"
    assert np.all(np.diff(out.probs) <= 1e-6), "Prior probabilities not sorted descending"
    total_mass = float(out.probs.sum()) + (math.exp(out.tail_logsumexp) if out.tail_logsumexp > -1e6 else 0.0)
    assert abs(total_mass - 1.0) < 1e-3, f"Full-vocab probability mass != 1.0: {total_mass}"
    assert len(out.wdl) == 3 and all(0.0 <= w <= 1.0 for w in out.wdl)
    assert abs(sum(out.wdl) - 1.0) < 1e-3, f"WDL does not sum to 1.0: {out.wdl}"
    assert out.think_time_sec is not None and math.isfinite(out.think_time_sec) and out.think_time_sec > 0.0
    all_lp = getattr(out, "all_move_logprobs", None)
    assert isinstance(all_lp, dict) and len(all_lp) == board.legal_moves.count(), (
        "PriorOutput.all_move_logprobs must contain every legal move for exact target_outside_logp"
    )


def test_allie22_warm_latency_under_cpu_budget() -> None:
    """T1-F1-04: Warm single-position CPU latency <120 ms median proves native Rust allie-fast."""
    require_module("allie_fast", feature="F1", milestone="M1", hint="Build rust/allie-fast in M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    # 2 warm-up calls
    for k in (1, 2):
        sub = RUY_LOPEZ_6_PLIES[:k]
        prior.predict_topk(
            prefix_uci=" ".join(sub),
            fen=build_fen_after_moves(sub),
            white_elo=2850,
            black_elo=2800,
            time_control="180+0",
            clocks=[180.0 - i for i in range(k)],
            top_k=16,
        )

    latencies_ms: list[float] = []
    for k in range(2, len(RUY_LOPEZ_6_PLIES) + 1):
        sub = RUY_LOPEZ_6_PLIES[:k]
        fen = build_fen_after_moves(sub)
        t0 = time.perf_counter()
        prior.predict_topk(
            prefix_uci=" ".join(sub),
            fen=fen,
            white_elo=2850,
            black_elo=2800,
            time_control="180+0",
            clocks=[180.0 - i for i in range(k)],
            top_k=16,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = statistics.median(latencies_ms)
    max_ms = max(latencies_ms)
    assert med_ms < 120.0, f"Allie 2.2 warm median latency too slow ({med_ms:.1f} ms >= 120 ms): {latencies_ms}"
    assert max_ms < 350.0, f"Allie 2.2 max warm latency spiked ({max_ms:.1f} ms >= 350 ms): {latencies_ms}"


def test_allie22_elo_and_clock_conditioning_sensitivity() -> None:
    """T1-F1-05: Allie 2.2 responds to both Elo conditioning (1400 vs 2850) and clock remaining (150s vs 4s)."""
    require_module("allie_fast", feature="F1", milestone="M1", hint="Build rust/allie-fast in M1")
    priors = require_module("src.priors", feature="F1", milestone="M1")
    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)

    # Use a rich Sicilian Najdorf decision (after 5...a6) rather than a forced bishop retreat (7.Bb3).
    sicilian = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]
    fen = build_fen_after_moves(sicilian)
    prefix = " ".join(sicilian)
    clocks_high = [180.0 - 2.0 * i for i in range(len(sicilian))]
    clocks_low = list(clocks_high[:-2]) + [6.0, 4.0]

    out_gm = prior.predict_topk(
        prefix_uci=prefix, fen=fen, white_elo=2850, black_elo=2850, time_control="180+0", clocks=clocks_high, top_k=16
    )
    out_club = prior.predict_topk(
        prefix_uci=prefix, fen=fen, white_elo=1400, black_elo=1400, time_control="180+0", clocks=clocks_high, top_k=16
    )
    out_low_clk = prior.predict_topk(
        prefix_uci=prefix, fen=fen, white_elo=2850, black_elo=2850, time_control="180+0", clocks=clocks_low, top_k=16
    )

    all_moves = set(out_gm.moves) | set(out_club.moves)
    p_gm = dict(zip(out_gm.moves, out_gm.probs.tolist()))
    p_cl = dict(zip(out_club.moves, out_club.probs.tolist()))
    l1_diff = sum(abs(p_gm.get(m, 0.0) - p_cl.get(m, 0.0)) for m in all_moves)
    assert l1_diff > 0.02, f"Expected Elo conditioning shift (L1 > 0.02), got {l1_diff:.5f}"

    assert out_gm.think_time_sec is not None and out_low_clk.think_time_sec is not None
    assert out_gm.think_time_sec > out_low_clk.think_time_sec, (
        f"Expected higher think time at high clock ({out_gm.think_time_sec:.3f}s) "
        f"than critical clock ({out_low_clk.think_time_sec:.3f}s)"
    )
