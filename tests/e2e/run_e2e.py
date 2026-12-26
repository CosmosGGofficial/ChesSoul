#!/usr/bin/env python3
"""Structured CLI runner for ChesSoul opaque-box E2E tests.

Examples:
  .venv/bin/python tests/e2e/run_e2e.py --tier self-test
  .venv/bin/python tests/e2e/run_e2e.py --collect-only --tier all
  .venv/bin/python tests/e2e/run_e2e.py --tier 1
  .venv/bin/python tests/e2e/run_e2e.py --tier 2 --feature F7
  .venv/bin/python tests/e2e/run_e2e.py --tier 4 --screenshot-dir /tmp/chessoul_shots
  .venv/bin/python tests/e2e/run_e2e.py --tier browser
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent

TIER_TO_EXPR = {
    "1": "tier1",
    "2": "tier2",
    "3": "tier3",
    "4": "tier4",
    "browser": "browser",
    "self-test": "self_test",
    "all": "tier1 or tier2 or tier3 or tier4",
}

VALID_FEATURES = frozenset({f"f{i}" for i in range(1, 11)})


def _resolve_pytest(repo_root: Path) -> Path:
    cand = repo_root / ".venv" / "bin" / "pytest"
    if cand.is_file():
        return cand
    raise FileNotFoundError(
        f"Project virtualenv pytest not found at {cand}. Ensure .venv is installed."
    )


def _build_markexpr(tier: str, feature: str | None) -> str:
    base = TIER_TO_EXPR[tier]
    if feature:
        feat = feature.strip().lower()
        if feat not in VALID_FEATURES:
            raise ValueError(f"Invalid --feature {feature!r}; expected one of f1..f10")
        return f"({base}) and {feat}"
    return base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ChesSoul opaque-box E2E test tiers with strict markers and clean env"
    )
    parser.add_argument(
        "--tier",
        choices=list(TIER_TO_EXPR.keys()),
        default="all",
        help="Tier to execute (1, 2, 3, 4, browser, self-test, or all [tiers 1-4])",
    )
    parser.add_argument(
        "--feature",
        type=str,
        default=None,
        help="Optional feature filter (F1..F10, case-insensitive)",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Verify collection without executing tests",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Override CHESSOUL_E2E_CHECKPOINT")
    parser.add_argument("--eval-dir", type=str, default=None, help="Override CHESSOUL_E2E_EVAL_DIR")
    parser.add_argument("--data-dir", type=str, default=None, help="Override CHESSOUL_E2E_DATA_DIR")
    parser.add_argument("--prior", type=str, default=None, help="Override CHESSOUL_E2E_PRIOR (auto|allie22|heuristic)")
    parser.add_argument("--no-stockfish", action="store_true", help="Set CHESSOUL_E2E_NO_STOCKFISH=1")
    parser.add_argument("--screenshot-dir", type=str, default=None, help="Set CHESSOUL_SCREENSHOT_DIR")
    parser.add_argument("--junit-xml", type=str, default=None, help="Optional JUnit XML report output path")
    parser.add_argument("--json-report", type=str, default=None, help="Optional runner summary JSON path")
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional arguments forwarded directly to pytest (e.g. -k ... -x -s)",
    )

    args, unknown = parser.parse_known_args(argv)
    extra_pytest_args = list(unknown) + [a for a in (args.extra_args or []) if a != "--"]

    try:
        markexpr = _build_markexpr(args.tier, args.feature)
    except ValueError as exc:
        print(f"[run_e2e] ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        pytest_bin = _resolve_pytest(REPO_ROOT)
    except FileNotFoundError as exc:
        print(f"[run_e2e] ERROR: {exc}", file=sys.stderr)
        return 2

    cmd = [
        str(pytest_bin),
        str(E2E_DIR),
        "--strict-markers",
        "-m",
        markexpr,
    ]
    if args.collect_only:
        cmd.extend(["--collect-only", "-q"])
    else:
        cmd.append("-v")
    if args.junit_xml:
        cmd.append(f"--junitxml={args.junit_xml}")
    cmd.extend(extra_pytest_args)

    env = dict(os.environ)
    env.update(
        {
            "CHESSOUL_RUN_E2E": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if args.checkpoint:
        env["CHESSOUL_E2E_CHECKPOINT"] = args.checkpoint
    if args.eval_dir:
        env["CHESSOUL_E2E_EVAL_DIR"] = args.eval_dir
    if args.data_dir:
        env["CHESSOUL_E2E_DATA_DIR"] = args.data_dir
    if args.prior:
        env["CHESSOUL_E2E_PRIOR"] = args.prior
    if args.no_stockfish:
        env["CHESSOUL_E2E_NO_STOCKFISH"] = "1"
    if args.screenshot_dir:
        Path(args.screenshot_dir).mkdir(parents=True, exist_ok=True)
        env["CHESSOUL_SCREENSHOT_DIR"] = str(Path(args.screenshot_dir).resolve())

    t0 = time.monotonic()
    print(f"[run_e2e] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = round(time.monotonic() - t0, 3)

    if proc.returncode == 5:
        print(
            f"[run_e2e] ERROR: pytest exited with code 5 (NO tests collected for -m {markexpr!r})!",
            file=sys.stderr,
            flush=True,
        )

    if args.json_report:
        summary = {
            "tier": args.tier,
            "feature": args.feature,
            "collect_only": args.collect_only,
            "markexpr": markexpr,
            "returncode": int(proc.returncode),
            "elapsed_sec": elapsed,
            "cmd": cmd,
        }
        out_path = Path(args.json_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
