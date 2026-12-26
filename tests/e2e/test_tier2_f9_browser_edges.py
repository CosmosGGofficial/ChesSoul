"""Tier 2 Boundary, Corner & Negative Tests — F9: /browser Headless Chrome Edge & Robustness Cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e.helpers.browser_runner import run_browser_e2e
from tests.e2e.helpers.web_server import RunningWebServer

pytestmark = [pytest.mark.tier2, pytest.mark.f9, pytest.mark.browser, pytest.mark.web, pytest.mark.live_model]


def test_browser_narrow_viewport_1280x800_no_horizontal_overflow(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T2-F9-01: 1280x800 viewport has zero horizontal overflow and remains fully playable with 0 JS errors."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="narrow_viewport",
        screenshot_dir=tmp_path / "t2_f9_01",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["details"]["move_ok"] is True


def test_browser_illegal_click_and_rapid_double_click_guard(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T2-F9-02: Clicking empty/opponent squares fires 0 POSTs; rapid double-click sends exactly 1 move."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="illegal_click",
        screenshot_dir=tmp_path / "t2_f9_02",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["details"]["move_posts"] == [200]


def test_browser_play_as_black_and_flip_board_orientation(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T2-F9-03: Play as Black triggers Magnus ply 1 automatically; Flip Board swaps square orientation."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="play_as_black_flip",
        screenshot_dir=tmp_path / "t2_f9_03",
    )
    assert res["report"]["passed"] is True


def test_browser_authentic_pacing_thinking_indicator_and_skip(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T2-F9-04: Authentic pacing (without ?instant=1) completes ply 1 cleanly with zero JS/HTTP errors."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="authentic_pacing",
        screenshot_dir=tmp_path / "t2_f9_04",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["details"]["magnus_move_san"]


def test_browser_resign_and_undo_on_empty_board_ui(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T2-F9-05: Empty-board Undo, 1-turn Undo, and Resign lock board cleanly with zero JS/HTTP errors."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="resign_undo",
        screenshot_dir=tmp_path / "t2_f9_05",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["details"]["undo_and_resign_ok"] is True
