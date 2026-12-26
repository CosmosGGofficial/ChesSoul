"""Tier 1 Feature Coverage — F9: /browser Headless Chrome Verification, E2E Contract & Behavioral Sanity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import chess
import pytest

from tests.e2e.helpers.browser_runner import run_browser_e2e
from tests.e2e.helpers.chess_fixtures import (
    FREE_QUEEN_TACTIC_FEN,
    QUIET_ENDGAME_FEN,
    STANDARD_GM_OPENING_MOVES,
)
from tests.e2e.helpers.guards import require_artifact
from tests.e2e.helpers.proc_hygiene import make_tagged_env
from tests.e2e.helpers.web_server import RunningWebServer

pytestmark = [pytest.mark.tier1, pytest.mark.f9]


@pytest.mark.browser
@pytest.mark.web
@pytest.mark.live_model
def test_browser_initial_render_board_svg_and_zero_errors(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T1-F9-01: Headless Chrome renders 64 squares + 32 inline SVG pieces at 1440x900 with 0 console/CDN errors."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="initial",
        screenshot_dir=tmp_path / "t1_f9_01",
    )
    assert res["report"]["passed"] is True
    tel = res["report"]["telemetry"]
    assert tel["console_errors"] == []
    assert tel["page_errors"] == []
    assert tel["http_errors"] == []
    assert tel["external_requests"] == []


@pytest.mark.browser
@pytest.mark.web
@pytest.mark.live_model
def test_browser_interactive_move_instant_and_xray_inspector(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T1-F9-02: Click e2->e4 on /?instant=1 triggers Magnus reply and populates X-Ray Inspector & think-time SVG."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="move_xray",
        screenshot_dir=tmp_path / "t1_f9_02",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["details"].get("magnus_turn_uci")


@pytest.mark.browser
@pytest.mark.web
@pytest.mark.live_model
def test_browser_counterfactual_slider_and_eval_results_tab(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T1-F9-03: Counterfactual clock slider (180->3s) updates live and Evaluation Results tab loads 4 PNGs."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="counterfactual_eval",
        screenshot_dir=tmp_path / "t1_f9_03",
    )
    assert res["report"]["passed"] is True
    eval_figs = res["report"]["details"]["eval_tab"]["figures"]
    assert len(eval_figs) >= 4
    assert all(f["complete"] and f["width"] > 200 for f in eval_figs)


def test_e2e_suite_docs_and_marker_coverage_contract(repo_root: Path, venv_python: Path) -> None:
    """T1-F9-04: TEST_INFRA.md, TEST_READY.md, tests/e2e/run_e2e.py exist & suite meets exact tier/feature counts."""
    require_artifact(
        repo_root / "TEST_INFRA.md",
        feature="F9",
        milestone="E2E",
        min_bytes=1500,
        hint="Author TEST_INFRA.md documenting E2E architecture, commands, and traceability.",
    )
    require_artifact(
        repo_root / "TEST_READY.md",
        feature="F9",
        milestone="E2E",
        min_bytes=200,
        hint="Publish TEST_READY.md after E2E Track gate passes.",
    )
    require_artifact(
        repo_root / "tests" / "e2e" / "run_e2e.py",
        feature="F9",
        milestone="E2E",
        min_bytes=500,
    )

    script = (
        "import json, pytest\n"
        "records = []\n"
        "class Plugin:\n"
        "    def pytest_collection_modifyitems(self, items):\n"
        "        for it in items:\n"
        "            records.append(sorted(m.name for m in it.iter_markers()))\n"
        "rc = pytest.main(['tests/e2e', '--collect-only', '--strict-markers', '-q'], plugins=[Plugin()])\n"
        "print('__COV__' + json.dumps({'rc': int(rc), 'markers': records}))\n"
    )
    env, _ = make_tagged_env(extra={"CHESSOUL_RUN_E2E": "1"})
    proc = subprocess.run(
        [str(venv_python), "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Collection failed:\n{proc.stdout}\n{proc.stderr}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__COV__")][-1]
    data = json.loads(line[len("__COV__") :])
    assert data["rc"] == 0
    markers = data["markers"]
    t1 = [m for m in markers if "tier1" in m]
    t2 = [m for m in markers if "tier2" in m]
    t3 = [m for m in markers if "tier3" in m]
    t4 = [m for m in markers if "tier4" in m]
    assert len(t1) >= 50 and len(t2) >= 50 and len(t3) >= 15 and len(t4) >= 6
    for i in range(1, 11):
        f = f"f{i}"
        assert sum(1 for m in t1 if f in m) >= 5
        assert sum(1 for m in t2 if f in m) >= 5


@pytest.mark.live_model
def test_held_out_magnus_opening_and_tactical_sanity_live(live_magnus_engine) -> None:
    """T1-F9-05: Live trained Magnus engine plays GM openings, captures free Queen, and sees low sharpness in quiet endgame."""
    # 1. Startpos GM opening repertoire check
    d_open = live_magnus_engine.analyze_position(
        moves_uci=[],
        base_sec=180.0,
        clock_before_sec=180.0,
        temperature=0.0,
    )
    top3_ucis = {c.move_uci for c in d_open.candidates[:3]}
    assert top3_ucis & STANDARD_GM_OPENING_MOVES, (
        f"Startpos top-3 {top3_ucis} contains none of standard GM openings {STANDARD_GM_OPENING_MOVES}"
    )

    # 2. Tactical sanity: free Queen on d4 captured by f3d4 (from real legal game prefix!)
    tactic_prefix = ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "d8d4"]  # wait: d8d4 illegal? Let's verify via FEN!
    # Use clean legal prefix: 1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 -> not free queen;
    # 1. e4 d5 2. exd5 Qxd5 3. Nc3 Qd4? -> 3...Qd4 allows Nxd5? No, knight on c3 doesn't attack d4; 1. e4 d5 2. Nf3 Qxd5? No, 1...d5 2. exd5 Qxd5 3. Nc3 Qe6+ etc.
    # Legal prefix where Black blunders Queen on d4: 1. e4 e5 2. Nf3 Nc6 3. c3 d5 4. exd5 Qxd5 -> not free.
    # Cleanest legal prefix: 1. e4 e5 2. Nf3 d5 3. d3 dxe4 -> no; 1. e4 e5 2. Nf3 f6 3. Nxe5 fxe5 4. Qh5+ -> sharp tactic!
    # Or use FREE_QUEEN_TACTIC_FEN directly (custom FEN with Stockfish enabled -> f3d4 wins the free queen!).
    d_tac = live_magnus_engine.analyze_position(
        moves_uci=[],
        fen=FREE_QUEEN_TACTIC_FEN,
        base_sec=180.0,
        clock_before_sec=120.0,
        temperature=0.0,
    )
    chosen_cand = next((c for c in d_tac.candidates if c.move_uci == d_tac.move_uci), None)
    assert chosen_cand is not None
    assert d_tac.move_uci == "f3d4" or float(chosen_cand.cp_loss) < 35.0, (
        f"Tactical blunder on free-queen position: chose {d_tac.move_uci} (cpl={chosen_cand.cp_loss})"
    )

    # 3. Quiet king+pawn endgame -> low sharpness
    d_quiet = live_magnus_engine.analyze_position(
        moves_uci=[],
        fen=QUIET_ENDGAME_FEN,
        base_sec=180.0,
        clock_before_sec=120.0,
        temperature=0.0,
    )
    assert chess.Move.from_uci(d_quiet.move_uci) in chess.Board(QUIET_ENDGAME_FEN).legal_moves
    assert float(d_quiet.sharpness) < 0.55, f"Quiet endgame had unexpectedly high sharpness: {d_quiet.sharpness}"
