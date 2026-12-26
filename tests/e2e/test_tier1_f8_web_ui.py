"""Tier 1 Feature Coverage — F8: Zero-CDN Playable Local Web UI & REST API (src/web_app.py)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import chess
import pytest
import requests

from tests.e2e.helpers.guards import (
    assert_valid_png_bytes,
    assert_zero_cdn_in_text,
    parse_pgn_clocks,
)
from tests.e2e.helpers.web_server import (
    RunningWebServer,
    extract_clock,
    extract_decision,
    extract_health_ok,
    extract_pgn_text,
    extract_state,
)

pytestmark = [pytest.mark.tier1, pytest.mark.f8, pytest.mark.web, pytest.mark.live_model]

MODEL_ORDER = (
    "base_prior",
    "temp_scaled_prior",
    "linear_tactical_fusion",
    "chessoul_no_clock",
    "chessoul_no_kl",
    "chessoul_full",
)
FIGURE_NAMES = (
    "model_comparison.png",
    "time_trouble_calibration.png",
    "think_time_pacing.png",
    "training_curves.png",
)


def test_web_static_assets_and_zero_cdn_enforcement(live_web_server: RunningWebServer, tmp_path: Path) -> None:
    """T1-F8-01: /, style.css, pieces.js, app.js return 200 with zero CDN URLs & inline SVG piece definitions."""
    assets = [
        ("/", "text/html"),
        ("/static/style.css", "text/css"),
        ("/static/pieces.js", "javascript"),
        ("/static/app.js", "javascript"),
    ]
    fetched: dict[str, str] = {}
    for path, expected_ct in assets:
        resp = requests.get(f"{live_web_server.base_url}{path}", timeout=10.0)
        assert resp.status_code == 200, f"GET {path} returned {resp.status_code}"
        ctype = (resp.headers.get("Content-Type") or "").lower()
        assert expected_ct in ctype, f"GET {path} Content-Type {ctype!r} missing {expected_ct!r}"
        assert len(resp.text.strip()) > 50, f"GET {path} unexpectedly empty"
        assert_zero_cdn_in_text(resp.text, source_name=path)
        fetched[path] = resp.text

    pieces_js = fetched["/static/pieces.js"]
    assert "<svg" in pieces_js.lower(), "pieces.js must contain inline SVG chess piece definitions"
    # Verify syntax via node --check if node is installed
    node_bin = shutil.which("node")
    if node_bin:
        for name in ("pieces.js", "app.js"):
            js_file = tmp_path / name
            js_file.write_text(fetched[f"/static/{name}"], encoding="utf-8")
            chk = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, timeout=10)
            assert chk.returncode == 0, f"JS syntax error in {name}:\n{chk.stderr}"


def test_web_api_health_and_new_game_white_and_black(live_web_server: RunningWebServer) -> None:
    """T1-F8-02: /api/health returns ok; /api/game/new starts clean White game and auto-plays Magnus for Black."""
    h = requests.get(f"{live_web_server.base_url}/api/health", timeout=10.0)
    assert h.status_code == 200
    hdata = h.json()
    assert extract_health_ok(hdata), f"Unhealthy /api/health response: {hdata}"

    rw = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "opponent_elo": 2800, "seed": 42},
        timeout=20.0,
    )
    assert rw.status_code == 200, rw.text
    dw = rw.json()
    assert dw.get("game_id"), f"Missing game_id: {dw}"
    sw = extract_state(dw)
    assert sw["fen"] == chess.STARTING_FEN
    assert dw.get("magnus_turn") is None

    rb = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "black", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "opponent_elo": 2800, "seed": 42},
        timeout=20.0,
    )
    assert rb.status_code == 200, rb.text
    db = rb.json()
    assert db.get("game_id") and db["game_id"] != dw["game_id"]
    sb = extract_state(db)
    assert sb["fen"] != chess.STARTING_FEN and " b " in sb["fen"], (
        f"Expected Magnus to auto-play ply 1 when human plays Black: {db}"
    )
    assert isinstance(db.get("magnus_turn"), dict) and db["magnus_turn"].get("move_uci")


def test_web_api_move_returns_two_phase_state_and_telemetry(live_web_server: RunningWebServer) -> None:
    """T1-F8-03: POST /api/game/move returns state_after_human, magnus_turn, state_after_magnus with clocks."""
    new_r = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    assert new_r.status_code == 200
    gid = new_r.json()["game_id"]

    mr = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 1.5},
        timeout=25.0,
    )
    assert mr.status_code == 200, mr.text
    data = mr.json()
    for req_key in ("state_after_human", "magnus_turn", "state_after_magnus"):
        assert req_key in data, f"/api/game/move missing required contract key {req_key!r}: {sorted(data.keys())}"

    b_after_human = chess.Board(data["state_after_human"]["fen"])
    assert b_after_human.turn == chess.BLACK

    mt = data["magnus_turn"]
    assert isinstance(mt, dict)
    reply_mv = chess.Move.from_uci(mt["move_uci"])
    assert reply_mv in b_after_human.legal_moves
    assert mt["move_san"] == b_after_human.san(reply_mv)
    assert len(mt["candidates"]) >= 3
    assert 0.0 <= float(mt["tactical_gate"]) <= 1.0
    assert 0.0 <= float(mt["sharpness"]) <= 1.0
    assert len(mt["wdl"]) == 3
    assert float(mt["sampled_think_sec"]) >= 0.0

    w_clk = extract_clock(data["state_after_human"], "white")
    if w_clk is not None:
        assert w_clk == pytest.approx(178.5, abs=0.2)

    b_after_mag = chess.Board(data["state_after_magnus"]["fen"])
    assert b_after_mag.turn == chess.WHITE
    b_after_human.push(reply_mv)
    assert b_after_mag.board_fen() == b_after_human.board_fen()


def test_web_api_undo_resign_and_pgn_export(live_web_server: RunningWebServer) -> None:
    """T1-F8-04: Undo restores prior FEN, PGN export parses via chess.pgn with [%clk], Resign ends game."""
    new_r = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 2, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    gid = new_r.json()["game_id"]

    m1 = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 1.0},
        timeout=25.0,
    )
    assert m1.status_code == 200
    fen_after_t1 = m1.json()["state_after_magnus"]["fen"]

    m2 = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "g1f3", "human_think_sec": 1.2},
        timeout=25.0,
    )
    assert m2.status_code == 200
    assert m2.json()["state_after_magnus"]["fen"] != fen_after_t1

    undo_r = requests.post(f"{live_web_server.base_url}/api/game/undo", json={"game_id": gid}, timeout=15.0)
    assert undo_r.status_code == 200, undo_r.text
    assert extract_state(undo_r.json())["fen"] == fen_after_t1

    pgn_r = requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid}, timeout=15.0)
    assert pgn_r.status_code == 200
    pgn_text = extract_pgn_text(pgn_r)
    _, moves_uci, clocks = parse_pgn_clocks(pgn_text)
    assert len(moves_uci) == 2 and moves_uci[0] == "e2e4"
    assert all(c is not None and c > 0.0 for c in clocks), f"PGN missing [%clk] annotations: {pgn_text}"

    res_r = requests.post(f"{live_web_server.base_url}/api/game/resign", json={"game_id": gid}, timeout=15.0)
    assert res_r.status_code == 200, res_r.text
    st_end = extract_state(res_r.json())
    assert st_end.get("game_over") is True or st_end.get("is_game_over") is True or st_end.get("result") == "0-1"


def test_web_api_counterfactual_endpoint_returns_shifted_decision(live_web_server: RunningWebServer) -> None:
    """T1-F8-05: POST /api/analyze/counterfactual shifts think time & bucket between 180s and 3s."""
    new_r = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    gid = new_r.json()["game_id"]
    for mv in ("e2e4", "g1f3"):
        r = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": mv, "human_think_sec": 1.0},
            timeout=25.0,
        )
        assert r.status_code == 200

    cf_hi = requests.post(
        f"{live_web_server.base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": 180.0, "base_sec": 180.0, "temperature": 0.0},
        timeout=25.0,
    )
    cf_lo = requests.post(
        f"{live_web_server.base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": 3.0, "base_sec": 180.0, "temperature": 0.0},
        timeout=25.0,
    )
    assert cf_hi.status_code == 200 and cf_lo.status_code == 200
    d_hi = extract_decision(cf_hi.json())
    d_lo = extract_decision(cf_lo.json())

    t_hi = float(d_hi.get("median_think_sec", d_hi.get("expected_think_sec")))
    t_lo = float(d_lo.get("median_think_sec", d_lo.get("expected_think_sec")))
    assert math.isfinite(t_hi) and math.isfinite(t_lo)
    assert t_hi > t_lo, f"Counterfactual think time did not drop under critical clock: 180s={t_hi:.3f}s vs 3s={t_lo:.3f}s"
    if "time_pressure_bucket" in d_hi and "time_pressure_bucket" in d_lo:
        assert d_hi["time_pressure_bucket"] == "comfortable"
        assert d_lo["time_pressure_bucket"] == "critical"


def test_web_api_eval_summary_and_4_figure_pngs(live_web_server: RunningWebServer) -> None:
    """T1-F8-06: /api/eval/summary returns all 6 models; all 4 /api/eval/figures/<name>.png return valid PNGs."""
    sr = requests.get(f"{live_web_server.base_url}/api/eval/summary", timeout=15.0)
    assert sr.status_code == 200, sr.text
    data = sr.json()
    models = data.get("models") or (data.get("summary") or {}).get("models") or {}
    for m in MODEL_ORDER:
        assert m in models, f"/api/eval/summary missing locked model {m!r}"
    assert "primary_summary" in data or "primary_summary" in (data.get("summary") or {})

    for fname in FIGURE_NAMES:
        fr = requests.get(f"{live_web_server.base_url}/api/eval/figures/{fname}", timeout=15.0)
        assert fr.status_code == 200, f"Figure {fname} returned HTTP {fr.status_code}"
        assert "image/png" in (fr.headers.get("Content-Type") or "").lower()
        assert_valid_png_bytes(fr.content, min_bytes=5_000, min_width=400, min_height=250, label=fname)
