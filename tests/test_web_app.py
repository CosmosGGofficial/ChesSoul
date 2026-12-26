"""Unit tests for the zero-CDN ChesSoul Web UI server (src/web_app.py)."""

from __future__ import annotations

import http.client
import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn
import io
import pytest
import requests

from src.engine import ChesSoulEngine
from src.priors import HeuristicPrior
from src.reranker import RerankerConfig, StylePreservingTacticalReranker
from src.web_app import ChesSoulAppState, _make_handler

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture
def web_server(tmp_path: Path):
    eval_dir = tmp_path / "eval"
    fig_dir = eval_dir / "figures"
    fig_dir.mkdir(parents=True)
    models = {
        k: {
            "nll": 1.25,
            "top1_acc": 0.55,
            "top3_acc": 0.80,
            "think_time_mae_sec": 2.0,
            "quiet_kl_from_prior": 0.01,
            "time_trouble_cpl_error": 5.0,
        }
        for k in (
            "base_prior",
            "temp_scaled_prior",
            "linear_tactical_fusion",
            "chessoul_no_clock",
            "chessoul_no_kl",
            "chessoul_full",
        )
    }
    (eval_dir / "final_info.json").write_text(
        json.dumps({"models": models, "primary_summary": {"nll": 1.25}, "dataset_info": {"num_test": 10}}),
        encoding="utf-8",
    )
    for fname in (
        "model_comparison.png",
        "time_trouble_calibration.png",
        "think_time_pacing.png",
        "training_curves.png",
    ):
        (fig_dir / fname).write_bytes(PNG_1X1)

    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    eng = ChesSoulEngine(model=StylePreservingTacticalReranker(cfg), prior=HeuristicPrior(), annotator=None, top_k=16)
    app = ChesSoulAppState(engine=eng, eval_dir=eval_dir, checkpoint_path="memory")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(app))
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{port}", port, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        eng.close()


def test_web_static_zero_cdn_and_js_syntax(web_server) -> None:
    base_url, _, tmp_path = web_server
    node_bin = shutil.which("node")
    for route, mime in (
        ("/", "text/html"),
        ("/static/style.css", "text/css"),
        ("/static/pieces.js", "javascript"),
        ("/static/app.js", "javascript"),
    ):
        r = requests.get(f"{base_url}{route}", timeout=5)
        assert r.status_code == 200
        assert mime in r.headers["Content-Type"].lower()
        cleaned = r.text.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in cleaned and "http://" not in cleaned
        if node_bin and route.endswith(".js"):
            p = tmp_path / Path(route).name
            p.write_text(r.text, encoding="utf-8")
            chk = subprocess.run([node_bin, "--check", str(p)], capture_output=True, text=True, timeout=10)
            assert chk.returncode == 0, chk.stderr


def test_web_game_lifecycle_pgn_and_resign(web_server) -> None:
    base_url, _, _ = web_server
    assert requests.get(f"{base_url}/api/health", timeout=5).json()["status"] == "ok"

    # Play as White
    rw = requests.post(
        f"{base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 2, "temperature": 0.0, "seed": 42},
        timeout=10,
    )
    assert rw.status_code == 200
    gid = rw.json()["game_id"]
    assert rw.json()["magnus_turn"] is None

    # Undo on empty game degrades safely
    ru0 = requests.post(f"{base_url}/api/game/undo", json={"game_id": gid}, timeout=10)
    assert ru0.status_code == 200 and ru0.json()["undone"] is False

    # Illegal move rejected without mutating board
    rbad = requests.post(
        f"{base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e5", "human_think_sec": 1.0},
        timeout=10,
    )
    assert rbad.status_code == 400

    rm = requests.post(
        f"{base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 1.5},
        timeout=10,
    )
    assert rm.status_code == 200
    payload = rm.json()
    assert payload["state_after_human"]["clocks"]["white"] == pytest.approx(180.5, abs=0.1)
    assert payload["magnus_turn"]["move_uci"]

    pgn_r = requests.get(f"{base_url}/api/game/pgn", params={"game_id": gid}, timeout=10)
    assert pgn_r.status_code == 200
    assert "[%clk" in pgn_r.text
    game = chess.pgn.read_game(io.StringIO(pgn_r.text))
    assert game is not None and len(list(game.mainline_moves())) == 2

    # Undo restores startpos
    ru = requests.post(f"{base_url}/api/game/undo", json={"game_id": gid}, timeout=10)
    assert ru.status_code == 200 and ru.json()["state"]["fen"] == chess.STARTING_FEN

    # Resign is idempotent & blocks subsequent moves
    rres1 = requests.post(f"{base_url}/api/game/resign", json={"game_id": gid}, timeout=10)
    rres2 = requests.post(f"{base_url}/api/game/resign", json={"game_id": gid}, timeout=10)
    assert rres1.status_code == 200 and rres2.status_code == 200
    assert rres1.json()["state"]["result"] == "0-1"
    rpost = requests.post(
        f"{base_url}/api/game/move",
        json={"game_id": gid, "move_uci": "e2e4", "human_think_sec": 1.0},
        timeout=10,
    )
    assert rpost.status_code == 409

    # Play as Black auto-plays ply 1
    rb = requests.post(
        f"{base_url}/api/game/new",
        json={"human_color": "black", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=10,
    )
    assert rb.status_code == 200
    assert rb.json()["magnus_turn"] is not None
    assert " b " in rb.json()["state"]["fen"]


def test_web_counterfactual_eval_and_security(web_server) -> None:
    base_url, port, _ = web_server
    rw = requests.post(
        f"{base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0},
        timeout=10,
    )
    gid = rw.json()["game_id"]

    cf = requests.post(
        f"{base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": 0.5, "base_sec": 180.0, "temperature": 0.0},
        timeout=10,
    )
    assert cf.status_code == 200
    assert cf.json()["decision"]["sampled_think_sec"] <= 0.2 + 1e-6

    cf_neg = requests.post(
        f"{base_url}/api/analyze/counterfactual",
        json={"game_id": gid, "clock_override_sec": -5.0},
        timeout=10,
    )
    assert cf_neg.status_code == 400

    ev = requests.get(f"{base_url}/api/eval/summary", timeout=10)
    assert ev.status_code == 200 and ev.json()["available"] is True
    assert "chessoul_full" in ev.json()["models"]

    fr = requests.get(f"{base_url}/api/eval/figures/model_comparison.png", timeout=10)
    assert fr.status_code == 200 and fr.headers["Content-Type"] == "image/png"

    for bad_path in (
        "/api/eval/figures/../../etc/passwd",
        "/api/eval/figures/%2e%2e/secret.png",
        "/api/eval/figures/chessoul_best.pt",
        "/static/../../etc/passwd",
        "/static/%2e%2e/PROJECT.md",
    ):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", bad_path)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status in {400, 403, 404}


def test_web_favicon_no_404(web_server) -> None:
    base_url, _, _ = web_server
    r = requests.get(f"{base_url}/favicon.ico", timeout=5)
    assert r.status_code in {200, 204}


def test_web_missing_eval_dir_degrades_gracefully(tmp_path: Path) -> None:
    empty_dir = tmp_path / "no_eval"
    empty_dir.mkdir()
    cfg = RerankerConfig(top_k=16, d_model=32, n_heads=4, n_layers=1, style_dim=16, num_players=4, dropout=0.0)
    eng = ChesSoulEngine(model=StylePreservingTacticalReranker(cfg), prior=HeuristicPrior(), annotator=None, top_k=16)
    app = ChesSoulAppState(engine=eng, eval_dir=empty_dir, checkpoint_path="memory")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(app))
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        ev = requests.get(f"http://127.0.0.1:{port}/api/eval/summary", timeout=5)
        assert ev.status_code == 200
        assert ev.json()["available"] is False
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
