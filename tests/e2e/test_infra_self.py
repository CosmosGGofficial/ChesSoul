"""E2E Infrastructure Self-Tests (SELF-01 .. SELF-10).

These 10 tests validate the E2E testing infrastructure itself (collection, marker counts,
non-vacuous fail-loudly guards, CLI runner, PNG/CDN/clock/PGN/port/process-leak helpers,
and the Playwright + headless Chrome subprocess bridge) and must PASS 100% independently
of M1-M4 milestone completion.
"""

from __future__ import annotations

import ast
import json
import socket
import subprocess
import time
from pathlib import Path

import chess
import pytest
from _pytest.outcomes import Failed, Skipped
from PIL import Image

from tests.e2e.helpers.browser_runner import run_browser_e2e
from tests.e2e.helpers.chess_fixtures import (
    FORCED_SINGLE_MOVE_FEN,
    build_long_legal_game_uci,
    local_mock_html_server,
)
from tests.e2e.helpers.guards import (
    assert_clock_reserve_safe,
    assert_valid_png,
    assert_zero_cdn_in_text,
    assert_zero_cdn_requests,
    parse_pgn_clocks,
    require_artifact,
    require_dir,
    require_executable,
    require_module,
)
from tests.e2e.helpers.proc_hygiene import (
    allocate_free_port,
    assert_no_leaked_stockfish,
    make_tagged_env,
    snapshot_child_pids,
    terminate_process_group,
)

pytestmark = [pytest.mark.self_test]

E2E_DIR = Path(__file__).resolve().parent


def _collect_e2e_marker_inventory(repo_root: Path, venv_python: Path) -> list[dict]:
    """Run pytest collection in a clean subprocess and return [{nodeid, markers}, ...]."""
    script = (
        "import json, pytest\n"
        "records = []\n"
        "class Plugin:\n"
        "    def pytest_collection_modifyitems(self, items):\n"
        "        for it in items:\n"
        "            records.append({'nodeid': it.nodeid, 'markers': sorted(m.name for m in it.iter_markers())})\n"
        "rc = pytest.main(['tests/e2e', '--collect-only', '--strict-markers', '-q'], plugins=[Plugin()])\n"
        "print('__INVENTORY_JSON__' + json.dumps({'rc': int(rc), 'items': records}))\n"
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
    assert proc.returncode == 0, f"Inventory probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    marker_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__INVENTORY_JSON__")]
    assert marker_line, f"Missing inventory JSON line in stdout:\n{proc.stdout}"
    payload = json.loads(marker_line[-1][len("__INVENTORY_JSON__") :])
    assert payload["rc"] == 0, f"pytest --collect-only returned {payload['rc']}"
    return payload["items"]


def test_self_collect_only_zero_errors(repo_root: Path, venv_python: Path) -> None:
    """SELF-01: `pytest tests/e2e --collect-only --strict-markers` exits 0 with >=140 tests."""
    env, _ = make_tagged_env(extra={"CHESSOUL_RUN_E2E": "1"})
    proc = subprocess.run(
        [str(venv_python), "-m", "pytest", "tests/e2e", "--collect-only", "--strict-markers", "-q"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Collection failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    test_lines = [ln for ln in proc.stdout.splitlines() if "::test_" in ln]
    assert len(test_lines) >= 140, f"Expected >=140 E2E tests collected, got {len(test_lines)}"


def test_self_marker_counts_meet_all_tier_and_feature_minimums(repo_root: Path, venv_python: Path) -> None:
    """SELF-02: Verify exact tier and feature marker thresholds across all F1..F10."""
    items = _collect_e2e_marker_inventory(repo_root, venv_python)
    t1 = [i for i in items if "tier1" in i["markers"]]
    t2 = [i for i in items if "tier2" in i["markers"]]
    t3 = [i for i in items if "tier3" in i["markers"]]
    t4 = [i for i in items if "tier4" in i["markers"]]
    st = [i for i in items if "self_test" in i["markers"]]
    br = [i for i in items if "browser" in i["markers"]]

    assert len(t1) >= 50, f"Tier 1 count {len(t1)} < 50"
    assert len(t2) >= 50, f"Tier 2 count {len(t2)} < 50"
    assert len(t3) >= 15, f"Tier 3 count {len(t3)} < 15"
    assert len(t4) >= 6, f"Tier 4 count {len(t4)} < 6"
    assert len(st) == 10, f"Self-test count {len(st)} != 10"
    assert len(br) >= 1, f"Browser test count {len(br)} < 1"

    for idx in range(1, 11):
        feat = f"f{idx}"
        c1 = sum(1 for i in t1 if feat in i["markers"])
        c2 = sum(1 for i in t2 if feat in i["markers"])
        assert c1 >= 5, f"Tier 1 feature {feat} has only {c1} tests (< 5)"
        assert c2 >= 5, f"Tier 2 feature {feat} has only {c2} tests (< 5)"


def test_self_unique_test_ids_and_docstrings(repo_root: Path, venv_python: Path) -> None:
    """SELF-03: Every test in tests/e2e has unique name, docstring, and exact primary tier marker."""
    test_files = sorted(E2E_DIR.glob("test_*.py"))
    assert len(test_files) >= 22, f"Expected >=22 E2E test modules, found {len(test_files)}"

    seen_global: set[str] = set()
    for tf in test_files:
        tree = ast.parse(tf.read_text(encoding="utf-8"), filename=str(tf))
        local_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                assert node.name not in local_names, f"Duplicate test {node.name} in {tf.name}"
                assert node.name not in seen_global, f"Duplicate test name across E2E suite: {node.name}"
                local_names.add(node.name)
                seen_global.add(node.name)
                doc = ast.get_docstring(node)
                assert doc and len(doc.strip()) >= 10, f"Missing docstring on {tf.name}::{node.name}"

    items = _collect_e2e_marker_inventory(repo_root, venv_python)
    tier_set = {"tier1", "tier2", "tier3", "tier4", "self_test"}
    for it in items:
        found = tier_set.intersection(it["markers"])
        assert len(found) == 1, f"Test {it['nodeid']} must have exactly 1 tier marker, got {found}"


def test_self_guards_fail_loudly_never_skip_or_pass(tmp_path: Path) -> None:
    """SELF-04: require_* guards ALWAYS raise pytest Failed (NEVER Skipped or silent return)."""
    with pytest.raises(Failed) as exc_mod:
        require_module("definitely_nonexistent_chessoul_module_999", feature="F6", milestone="M3")
    assert not isinstance(exc_mod.value, Skipped)
    assert "F6" in str(exc_mod.value) and "M3" in str(exc_mod.value)

    missing_file = tmp_path / "missing_checkpoint.pt"
    with pytest.raises(Failed) as exc_art:
        require_artifact(missing_file, feature="F5", milestone="M2")
    assert not isinstance(exc_art.value, Skipped)
    assert "F5" in str(exc_art.value)

    tiny_file = tmp_path / "tiny.bin"
    tiny_file.write_bytes(b"x")
    with pytest.raises(Failed):
        require_artifact(tiny_file, feature="F5", milestone="M2", min_bytes=64)

    with pytest.raises(Failed):
        require_dir(tmp_path / "missing_dir", feature="F3", milestone="M2")

    with pytest.raises(Failed):
        require_executable("/nonexistent/binary/chessoul_999", feature="F7", milestone="M3")


def test_self_runner_cli_modes_and_invalid_args(repo_root: Path, venv_python: Path, tmp_path: Path) -> None:
    """SELF-05: run_e2e.py supports --collect-only tiers, --json-report, and rejects invalid args."""
    runner = repo_root / "tests" / "e2e" / "run_e2e.py"
    report_json = tmp_path / "runner_report.json"

    ok = subprocess.run(
        [str(venv_python), str(runner), "--tier", "1", "--collect-only", "--json-report", str(report_json)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ok.returncode == 0, f"run_e2e --tier 1 --collect-only failed:\n{ok.stdout}\n{ok.stderr}"
    assert report_json.is_file()
    summary = json.loads(report_json.read_text(encoding="utf-8"))
    assert summary["tier"] == "1" and summary["returncode"] == 0

    bad_tier = subprocess.run(
        [str(venv_python), str(runner), "--tier", "invalid_tier"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_tier.returncode != 0

    bad_feat = subprocess.run(
        [str(venv_python), str(runner), "--tier", "1", "--feature", "F99", "--collect-only"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_feat.returncode != 0


def test_self_zero_cdn_auditor_catches_external_urls() -> None:
    """SELF-06: Zero-CDN auditors accept localhost/SVG XMLNS and fail loudly on external CDNs."""
    assert_zero_cdn_requests(
        [
            "http://127.0.0.1:8765/",
            "http://localhost:8765/static/app.js",
            "data:image/png;base64,abc",
            "blob:http://127.0.0.1:8765/xyz",
        ]
    )
    with pytest.raises(AssertionError, match="cdn.jsdelivr.net"):
        assert_zero_cdn_requests(["http://127.0.0.1:8765/", "https://cdn.jsdelivr.net/npm/chess.js"])

    clean_html = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg><script src="/static/app.js"></script>'
    assert_zero_cdn_in_text(clean_html, source_name="clean.html")

    dirty_html = '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/chessboard.css">'
    with pytest.raises(AssertionError, match="cdnjs"):
        assert_zero_cdn_in_text(dirty_html, source_name="dirty.html")


def test_self_png_validator_accepts_real_rejects_corrupt(tmp_path: Path) -> None:
    """SELF-07: PNG validator accepts genuine PNGs and rejects empty/text/truncated files."""
    good_png = tmp_path / "good.png"
    img = Image.new("RGB", (640, 360), color=(24, 48, 96))
    for x in range(0, 640, 4):
        for y in range(0, 360, 4):
            img.putpixel((x, y), ((x * 7) % 255, (y * 11) % 255, ((x + y) * 3) % 255))
    img.save(good_png, format="PNG")
    size, w, h = assert_valid_png(good_png, min_bytes=512, min_width=640, min_height=360)
    assert size >= 512 and w == 640 and h == 360

    empty_f = tmp_path / "empty.png"
    empty_f.write_bytes(b"")
    with pytest.raises(AssertionError):
        assert_valid_png(empty_f)

    fake_f = tmp_path / "fake.png"
    fake_f.write_text("not a png file at all", encoding="utf-8")
    with pytest.raises(AssertionError):
        assert_valid_png(fake_f)


def test_self_clock_reserve_pgn_clk_and_long_game_helpers() -> None:
    """SELF-08: Validate clock-reserve helper, PGN [%clk] parser, forced FEN, and 1,016-ply generator."""
    assert_clock_reserve_safe(0.15, clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)
    with pytest.raises(AssertionError):
        assert_clock_reserve_safe(0.45, clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)
    with pytest.raises(AssertionError):
        assert_clock_reserve_safe(0.55, clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)

    sample_pgn = (
        '[Event "Test"]\n[White "Human"]\n[Black "Magnus"]\n[Result "*"]\n\n'
        '1. e4 {[%clk 0:02:58.5]} 1... c5 {[%clk 0:02:57.2]} 2. Nf3 {[%clk 0:02:55.0]} *\n'
    )
    _, moves, clocks = parse_pgn_clocks(sample_pgn)
    assert moves == ["e2e4", "c7c5", "g1f3"]
    assert clocks == [pytest.approx(178.5), pytest.approx(177.2), pytest.approx(175.0)]

    forced_board = chess.Board(FORCED_SINGLE_MOVE_FEN)
    assert forced_board.legal_moves.count() == 1

    long_moves, long_fen = build_long_legal_game_uci(1016)
    assert len(long_moves) == 1016
    b = chess.Board(long_fen)
    assert b.legal_moves.count() > 0


def test_self_process_leak_and_ephemeral_port_helpers() -> None:
    """SELF-09: Ephemeral port allocator binds cleanly and /proc child snapshot tracks subprocesses."""
    port = allocate_free_port("127.0.0.1")
    assert 1024 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", port))

    before = snapshot_child_pids()
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        time.sleep(0.1)
        during = snapshot_child_pids()
        assert proc.pid in (during - before), "snapshot_child_pids failed to detect live child"
    finally:
        terminate_process_group(proc, grace_sec=2.0)

    after = snapshot_child_pids()
    assert proc.pid not in after, "Child PID still alive after terminate_process_group"
    assert_no_leaked_stockfish(run_id="self_test_nonexistent_run_id", grace_sec=0.1)


def test_self_playwright_chrome_bridge_smoke_against_mock_server(repo_root: Path, tmp_path: Path) -> None:
    """SELF-10: Headless Chrome Playwright bridge passes clean local HTML AND catches console/CDN errors."""
    clean_html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>ChesSoul Mock Clean</title></head>
<body style="background:#141820;color:#fff;font-family:sans-serif;padding:24px;">
  <h1>ChesSoul Clean Mock</h1>
  <svg width="240" height="240" xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="120" height="120" fill="#f0d9b5"/>
    <rect x="120" y="0" width="120" height="120" fill="#b58863"/>
    <circle cx="120" cy="120" r="50" fill="#38bdf8"/>
  </svg>
</body></html>"""

    dirty_html = b"""<!doctype html>
<html><head><meta charset="utf-8"><title>ChesSoul Mock Dirty</title></head>
<body>
  <img src="https://cdn.jsdelivr.net/npm/nonexistent-chessoul-probe.png" alt="bad"/>
  <script>console.error("deliberate-e2e-console-error");</script>
</body></html>"""

    with local_mock_html_server({"/": (200, "text/html; charset=utf-8", clean_html)}) as url:
        res = run_browser_e2e(
            repo_root=repo_root,
            url=url,
            mode="smoke_mock",
            screenshot_dir=tmp_path / "clean_shots",
            allow_errors=False,
        )
        assert res["returncode"] == 0
        assert res["report"]["passed"] is True
        assert res["report"]["telemetry"]["console_errors"] == []
        assert res["report"]["telemetry"]["external_requests"] == []
        shot_info = res["report"]["details"]["screenshots"]["smoke_mock"]
        assert_valid_png(shot_info["path"], min_bytes=2048, min_width=1440, min_height=900)

    with local_mock_html_server({"/": (200, "text/html; charset=utf-8", dirty_html)}) as bad_url:
        # Strict mode MUST fail loudly!
        with pytest.raises(AssertionError):
            run_browser_e2e(
                repo_root=repo_root,
                url=bad_url,
                mode="smoke_mock",
                screenshot_dir=tmp_path / "dirty_strict",
                allow_errors=False,
            )
        # Telemetry inspection mode confirms BOTH console.error and external CDN were captured!
        diag = run_browser_e2e(
            repo_root=repo_root,
            url=bad_url,
            mode="smoke_mock",
            screenshot_dir=tmp_path / "dirty_diag",
            allow_errors=True,
        )
        tel = diag["report"]["telemetry"]
        assert any("deliberate-e2e-console-error" in e for e in tel["console_errors"]), (
            f"Console error not captured: {tel}"
        )
        assert any("cdn.jsdelivr.net" in u for u in tel["external_requests"]), (
            f"External CDN request not captured: {tel}"
        )
