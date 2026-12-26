"""Subprocess bridge invoking `tests/e2e/browser_e2e.py` under a Playwright-capable Python."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.helpers.guards import require_executable

DEFAULT_PLAYWRIGHT_PYTHON = "/opt/pyenv/shims/python"
DEFAULT_CHROME_PATH = "/usr/bin/google-chrome"


def resolve_playwright_python() -> str:
    """Find a Python interpreter with `playwright.sync_api` installed, or fail loudly."""
    candidates: list[str] = []
    env_py = os.environ.get("CHESSOUL_PLAYWRIGHT_PYTHON")
    if env_py:
        candidates.append(env_py)
    candidates.append(sys.executable)
    candidates.append(DEFAULT_PLAYWRIGHT_PYTHON)

    tried: list[str] = []
    seen: set[str] = set()
    for py in candidates:
        if not py or py in seen:
            continue
        seen.add(py)
        if not Path(py).is_file():
            tried.append(f"{py} (not found)")
            continue
        probe = subprocess.run(
            [py, "-c", "import playwright.sync_api"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if probe.returncode == 0:
            return py
        tried.append(f"{py} ({probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else 'import failed'})")

    pytest.fail(
        "[F9 / E2E] No Python interpreter with `playwright.sync_api` available. "
        f"Tried: {'; '.join(tried)} | Fix: ensure /opt/pyenv/shims/python has playwright "
        "or set CHESSOUL_PLAYWRIGHT_PYTHON.",
        pytrace=False,
    )


def resolve_chrome_path() -> str:
    chrome = os.environ.get("CHESSOUL_CHROME_PATH", DEFAULT_CHROME_PATH)
    return require_executable(
        chrome,
        feature="F9",
        milestone="E2E",
        hint="Install Google Chrome at /usr/bin/google-chrome or set CHESSOUL_CHROME_PATH.",
    )


def run_browser_e2e(
    *,
    repo_root: Path,
    url: str,
    mode: str,
    screenshot_dir: Path | None = None,
    allow_errors: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run `tests/e2e/browser_e2e.py` in attached mode and return its structured JSON report."""
    pw_python = resolve_playwright_python()
    chrome_path = resolve_chrome_path()
    script_path = repo_root / "tests" / "e2e" / "browser_e2e.py"
    assert script_path.is_file(), f"Missing standalone browser script: {script_path}"

    if screenshot_dir is None:
        env_dir = os.environ.get("CHESSOUL_SCREENSHOT_DIR")
        if env_dir:
            screenshot_dir = Path(env_dir)
        else:
            screenshot_dir = Path(tempfile.mkdtemp(prefix=f"chessoul_browser_{mode}_"))
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    report_path = screenshot_dir / f"report_{mode}.json"

    cmd = [
        pw_python,
        str(script_path),
        "--url",
        url,
        "--mode",
        mode,
        "--screenshot-dir",
        str(screenshot_dir),
        "--chrome-path",
        chrome_path,
        "--report-json",
        str(report_path),
    ]
    if allow_errors:
        cmd.append("--allow-errors")

    env = dict(os.environ)
    env["CHESSOUL_SCREENSHOT_DIR"] = str(screenshot_dir)
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    report: dict[str, Any] = {}
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}

    if not allow_errors and proc.returncode != 0:
        raise AssertionError(
            f"browser_e2e.py --mode {mode} failed (exit {proc.returncode}).\n"
            f"REPORT: {json.dumps(report, indent=2)[:2000]}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )

    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "report": report,
        "report_path": str(report_path),
        "screenshot_dir": str(screenshot_dir),
    }
