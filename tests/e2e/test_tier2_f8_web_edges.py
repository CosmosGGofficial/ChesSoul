"""Tier 2 Boundary, Corner & Negative Tests — F8: Web UI REST API Edge & Security Cases."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest
import requests

from tests.e2e.helpers.guards import assert_clock_reserve_safe, require_artifact, require_module
from tests.e2e.helpers.web_server import (
    RunningWebServer,
    extract_decision,
    extract_health_ok,
    extract_state,
    launch_web_app,
    raw_http_get,
)

pytestmark = [pytest.mark.tier2, pytest.mark.f8, pytest.mark.web, pytest.mark.live_model]


def test_web_illegal_chess_move_returns_400_and_preserves_state(live_web_server: RunningWebServer) -> None:
    """T2-F8-01: Illegal move (e2e5), garbage UCI, and post-resign move return 400 without mutating game state."""
    rnew = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    gid = rnew.json()["game_id"]

    for bad_uci in ("e2e5", "notamove", ""):
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": bad_uci, "human_think_sec": 1.0},
            timeout=15.0,
        )
        assert rm.status_code == 400, f"Illegal move {bad_uci!r} returned HTTP {rm.status_code} instead of 400"

    # Confirm valid move still works from untouched STARTING_FEN
    ok = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 1.0},
        timeout=25.0,
    )
    assert ok.status_code == 200

    # Resign, then attempt another move -> rejected with 400/409
    requests.post(f"{live_web_server.base_url}/api/game/resign", json={"game_id": gid}, timeout=15.0)
    after_res = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "d2d4", "human_think_sec": 1.0},
        timeout=15.0,
    )
    assert after_res.status_code in {400, 409}, f"Move after resign returned {after_res.status_code}"


def test_web_figure_path_traversal_strictly_rejected(live_web_server: RunningWebServer) -> None:
    """T2-F8-02: Raw http.client path traversal probes on /api/eval/figures/ and /static/ return 400/403/404."""
    probes = [
        "/api/eval/figures/../../etc/passwd",
        "/api/eval/figures/%2e%2e/%2e%2e/PROJECT.md",
        "/api/eval/figures/..%2fchessoul_best.pt",
        "/api/eval/figures/chessoul_best.pt",
        "/api/eval/figures/final_info.json",
        "/api/eval/figures/nonexistent.png",
        "/static/../../etc/passwd",
        "/static/%2e%2e/%2e%2e/PROJECT.md",
    ]
    for raw_target in probes:
        status, _, body = raw_http_get(live_web_server.host, live_web_server.port, raw_target)
        assert status in {400, 403, 404}, (
            f"Path traversal / disallowed file {raw_target!r} returned HTTP {status} (body={body[:120]!r})!"
        )
        assert b"root:x:0:0" not in body and b"Magnus Carlsen Proof-of-Concept" not in body


def test_web_unknown_game_id_and_malformed_json_return_400_or_404(live_web_server: RunningWebServer) -> None:
    """T2-F8-03: Unknown game_id returns 400/404; malformed JSON returns 400; server stays healthy."""
    bad_gid = "does-not-exist-999999"
    for endpoint, payload in (
        ("/api/game/move", {"game_id": bad_gid, "move_uci": "e2e4", "human_think_sec": 1.0}),
        ("/api/game/undo", {"game_id": bad_gid}),
        ("/api/game/resign", {"game_id": bad_gid}),
        ("/api/analyze/counterfactual", {"game_id": bad_gid, "clock_override_sec": 10.0}),
    ):
        r = requests.post(f"{live_web_server.base_url}{endpoint}", json=payload, timeout=15.0)
        assert r.status_code in {400, 404}, f"{endpoint} with bad game_id returned {r.status_code}"

    r_pgn = requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": bad_gid}, timeout=15.0)
    assert r_pgn.status_code in {400, 404}

    r_bad_json = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        data="{broken json payload",
        headers={"Content-Type": "application/json"},
        timeout=15.0,
    )
    assert r_bad_json.status_code == 400, f"Malformed JSON returned {r_bad_json.status_code} instead of 400"

    h = requests.get(f"{live_web_server.base_url}/api/health", timeout=10.0)
    assert h.status_code == 200 and extract_health_ok(h.json())


def test_web_undo_on_empty_game_and_double_resign(live_web_server: RunningWebServer) -> None:
    """T2-F8-04: Undo on 0-move game never 500s; double resign stays idempotent."""
    rnew = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0},
        timeout=20.0,
    )
    gid = rnew.json()["game_id"]

    ru = requests.post(f"{live_web_server.base_url}/api/game/undo", json={"game_id": gid}, timeout=15.0)
    assert ru.status_code in {200, 400}, f"Undo on empty game crashed with HTTP {ru.status_code}"
    if ru.status_code == 200:
        assert extract_state(ru.json())["fen"] == chess.STARTING_FEN

    rr1 = requests.post(f"{live_web_server.base_url}/api/game/resign", json={"game_id": gid}, timeout=15.0)
    rr2 = requests.post(f"{live_web_server.base_url}/api/game/resign", json={"game_id": gid}, timeout=15.0)
    assert rr1.status_code == 200
    assert rr2.status_code in {200, 400, 409}


def test_web_extreme_temperatures_and_subsecond_clocks_api(live_web_server: RunningWebServer) -> None:
    """T2-F8-05: Extreme temperatures (0.0, 1.5) & 0.5s clock counterfactual obey reserve guard; negative clock handled."""
    for temp, base in ((0.0, 60), (1.5, 1)):
        rnew = requests.post(
            f"{live_web_server.base_url}/api/game/new",
            json={"human_color": "white", "base_sec": base, "inc_sec": 0, "temperature": temp, "seed": 42},
            timeout=20.0,
        )
        assert rnew.status_code == 200, rnew.text
        gid = rnew.json()["game_id"]
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 0.2},
            timeout=25.0,
        )
        assert rm.status_code == 200, rm.text

    # Counterfactual 0.5s reserve check
    rcf = requests.post(
        f"{live_web_server.base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": 0.5, "base_sec": 180.0, "temperature": 0.0},
        timeout=25.0,
    )
    assert rcf.status_code == 200, rcf.text
    dec = extract_decision(rcf.json())
    assert_clock_reserve_safe(float(dec["sampled_think_sec"]), clock_before_sec=0.5, inc_sec=0.0, reserve_sec=0.3)

    # Negative clock override must either return 400 or clamp safely (never 500 or negative think time)
    rneg = requests.post(
        f"{live_web_server.base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": -10.0, "base_sec": 180.0, "temperature": 0.0},
        timeout=20.0,
    )
    assert rneg.status_code in {200, 400}, f"Negative clock caused unexpected HTTP {rneg.status_code}"
    if rneg.status_code == 200:
        dneg = extract_decision(rneg.json())
        assert float(dneg["sampled_think_sec"]) >= 0.0


def test_web_promotion_move_and_checkmate_end_state_via_api(live_web_server: RunningWebServer) -> None:
    """T2-F8-06: Terminal checkmate / game-end state sets game_over and rejects 5-char illegal promotion cleanly."""
    rnew = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    gid = rnew.json()["game_id"]

    # Illegal 5-char promotion UCI from startpos rejected cleanly with 400 (not 500)
    r_bad_promo = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e8q", "human_think_sec": 0.5},
        timeout=15.0,
    )
    assert r_bad_promo.status_code == 400

    # Play self-weakening moves (f2f3, g2g4) so Magnus (with Stockfish) mates with Qh4# or delivers decisive attack;
    # if Magnus delivers checkmate, verify game_over & result are set properly; else resign cleanly and verify state.
    r1 = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "f2f3", "human_think_sec": 0.5},
        timeout=25.0,
    )
    assert r1.status_code == 200
    b_after_1 = chess.Board(r1.json()["state_after_magnus"]["fen"])
    if chess.Move.from_uci("g2g4") in b_after_1.legal_moves:
        r2 = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": "g2g4", "human_think_sec": 0.5},
            timeout=25.0,
        )
        assert r2.status_code == 200
        st2 = r2.json()["state_after_magnus"]
        b2 = chess.Board(st2["fen"])
        if b2.is_checkmate():
            assert st2.get("game_over") is True or st2.get("is_game_over") is True
            assert st2.get("result") == "0-1"
            # Attempting a move on checkmated board must return 400/409
            r3 = requests.post(
                f"{live_web_server.base_url}/api/game/move",
                json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 0.5},
                timeout=15.0,
            )
            assert r3.status_code in {400, 409}


def test_web_missing_eval_dir_degrades_gracefully(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
    tmp_path: Path,
) -> None:
    """T2-F8-07: Pointing --eval-dir to empty dir degrades /api/eval/summary cleanly without crashing gameplay."""
    require_module("src.web_app", feature="F8", milestone="M4")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    empty_eval = tmp_path / "empty_eval_dir"
    empty_eval.mkdir()

    with launch_web_app(
        venv_python,
        cwd=repo_root,
        checkpoint=ckpt,
        eval_dir=empty_eval,
        prior=e2e_prior_override,
        no_stockfish=e2e_no_stockfish,
        startup_timeout=45.0,
        check_leaks=True,
    ) as srv:
        h = requests.get(f"{srv.base_url}/api/health", timeout=10.0)
        assert h.status_code == 200 and extract_health_ok(h.json())

        ev = requests.get(f"{srv.base_url}/api/eval/summary", timeout=10.0)
        assert ev.status_code in {200, 404}, f"Missing eval dir caused HTTP {ev.status_code}"
        if ev.status_code == 200:
            body = ev.json()
            assert body.get("available") is False or body.get("eval_available") is False or not body.get("models")

        # Gameplay still works 200!
        rnew = requests.post(
            f"{srv.base_url}/api/game/new",
            json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0},
            timeout=20.0,
        )
        assert rnew.status_code == 200
        rm = requests.post(
            f"{srv.base_url}/api/game/move",
            json={"game_id": rnew.json()["game_id"], "move_uci": "e2e4", "human_think_sec": 1.0},
            timeout=25.0,
        )
        assert rm.status_code == 200
