"""Tier 4 Real-World End-to-End Application Scenarios + /browser (T4-S1 .. T4-S6, >=6 required)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import chess
import chess.engine
import pyarrow.parquet as pq
import pytest
import requests

from tests.e2e.helpers.browser_runner import run_browser_e2e
from tests.e2e.helpers.chess_fixtures import (
    BACK_RANK_MATE_IN_1_FEN,
    RUY_LOPEZ_12_PLIES,
    STANDARD_GM_OPENING_MOVES,
)
from tests.e2e.helpers.guards import (
    assert_clock_reserve_safe,
    assert_valid_png,
    assert_valid_png_bytes,
    parse_pgn_clocks,
    require_artifact,
    require_dir,
    require_module,
)
from tests.e2e.helpers.proc_hygiene import make_tagged_env
from tests.e2e.helpers.uci_client import (
    build_uci_command,
    open_python_chess_uci,
    parse_info_string_kv,
)
from tests.e2e.helpers.web_server import (
    RunningWebServer,
    extract_clock,
    extract_decision,
    extract_pgn_text,
    extract_state,
    raw_http_get,
)

pytestmark = [pytest.mark.tier4]


@pytest.mark.f3
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f6
@pytest.mark.live_model
def test_t4_scenario1_quantitative_magnus_poc_audit(
    magnus_data_dir: Path,
    magnus_features_dir: Path,
    magnus_artifacts_dir: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T4-S1: Complete quantitative audit of Magnus dataset, Allie+SF cache, 6-model gates, bundle & live reload."""
    # 1. Dataset scale & zero-leakage chronology
    dman_path = require_artifact(magnus_data_dir / "magnus_carlsen_manifest.json", feature="F3", milestone="M2")
    dman = json.loads(dman_path.read_text(encoding="utf-8"))
    assert int(dman["total_games"]) >= 300
    assert int(dman["total_rows"]) >= 10_000
    assert float(dman["clock_coverage"]) >= 0.98
    df_te = pq.read_table(
        require_artifact(magnus_data_dir / "magnus_carlsen_test.parquet", feature="F3", milestone="M2"),
        columns=["time_pressure_bucket"],
    ).to_pandas()
    assert int((df_te["time_pressure_bucket"] == "critical").sum()) >= 60

    # 2. Real Allie 2.2 + Stockfish 16 feature manifest
    fman = json.loads(require_artifact(magnus_features_dir / "feature_manifest.json", feature="F4", milestone="M2").read_text(encoding="utf-8"))
    assert str(fman["prior_name"]).startswith("allie-2.2")
    assert fman["stockfish_enabled"] is True

    # 3. Locked 6-model evaluation & ablations
    art_dir = require_dir(magnus_artifacts_dir, feature="F5", milestone="M2")
    info = json.loads(require_artifact(art_dir / "final_info.json", feature="F5", milestone="M2").read_text(encoding="utf-8"))
    models = info["models"]
    full = models["chessoul_full"]["test_metrics"]
    base = models["base_prior"]["test_metrics"]
    no_kl = models["chessoul_no_kl"]["test_metrics"]
    no_clk = models["chessoul_no_clock"]["test_metrics"]

    assert float(full["cross_entropy_nats"]) < float(base["cross_entropy_nats"])
    assert float(full["think_time_mae_sec"]) < float(base["think_time_mae_sec"])
    assert float(full["think_time_spearman_rho"]) > 0.0
    assert float(full["quiet_kl_from_prior"]) < float(no_kl["quiet_kl_from_prior"])
    assert (
        float(full["think_time_mae_sec"]) < float(no_clk["think_time_mae_sec"])
        or float(full["time_trouble_cpl_error"]) < float(no_clk["time_trouble_cpl_error"])
    )
    assert float(info["counterfactual_clock_probe"]["predicted_think_time_shift_sec"]) > 0.0
    assert abs(float(info["counterfactual_clock_probe_no_clock"]["predicted_think_time_shift_sec"])) < 1e-5
    assert float(models["temp_scaled_prior"]["val_metrics"]["cross_entropy_nats"]) <= (
        float(models["base_prior"]["val_metrics"]["cross_entropy_nats"]) + 1e-4
    )

    # 4. Compact bundle (<5 MB), 4 valid PNGs, and live ChesSoulEngine reload
    total_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())
    assert total_bytes < 5 * 1024 * 1024
    for fig in ("model_comparison.png", "time_trouble_calibration.png", "think_time_pacing.png", "training_curves.png"):
        assert_valid_png(art_dir / "figures" / fig, min_bytes=10_000, min_width=800, min_height=400)

    eng_mod = require_module("src.engine", feature="F6", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=50_000)
    with eng_mod.ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name=e2e_prior_override,
        use_stockfish=not e2e_no_stockfish,
        stockfish_threads=1,
        allie_threads=1,
        device="cpu",
    ) as eng:
        dec = eng.analyze_position(moves_uci=[], base_sec=180.0, clock_before_sec=180.0, temperature=0.0)
        assert chess.Move.from_uci(dec.move_uci) in chess.Board().legal_moves


@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.uci
@pytest.mark.live_model
@pytest.mark.slow
def test_t4_scenario2_live_uci_3_0_blitz_match(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
    stockfish_bin: str,
) -> None:
    """T4-S2: Live 12-ply (6 full moves) 3+0 Blitz match via python-chess SimpleEngine with clock deduction & 0 leaks."""
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    uci_cmd = build_uci_command(
        venv_python, checkpoint=ckpt, prior=e2e_prior_override, no_stockfish=e2e_no_stockfish, think_time_mode="instant"
    )

    board = chess.Board()
    w_clk = 180.0
    b_clk = 180.0
    magnus_think_total = 0.0
    magnus_moves: list[str] = []

    opp_sf = chess.engine.SimpleEngine.popen_uci(stockfish_bin, timeout=15.0)
    opp_sf.configure({"Threads": 1, "Hash": 16})
    try:
        with open_python_chess_uci(uci_cmd, cwd=repo_root, timeout=30.0) as (magnus, _, _):
            magnus.configure(
                {
                    "ThinkTimeMode": "instant",
                    "Temperature": "0.0",
                    "Seed": 42,
                    "UCI_ShowWDL": True,
                    "AllieThreads": 1,
                }
            )
            game_tok = object()

            for full_move in range(6):
                if board.is_game_over():
                    break
                # Magnus plays White
                res = magnus.play(
                    board,
                    chess.engine.Limit(white_clock=w_clk, black_clock=b_clk, white_inc=0.0, black_inc=0.0),
                    game=game_tok,
                    info=chess.engine.INFO_ALL,
                )
                assert res.move is not None and res.move in board.legal_moves
                assert "wdl" in res.info
                wdl = res.info["wdl"].pov(chess.WHITE)
                assert wdl.wins + wdl.draws + wdl.losses == 1000
                kv = parse_info_string_kv(str(res.info.get("string") or ""))
                for req_k in ("think_time_sec", "tactical_gate", "sharpness", "expected_cpl", "prior"):
                    assert req_k in kv, f"Move {full_move + 1} missing {req_k} in info string"
                t_spent = float(kv["think_time_sec"])
                assert_clock_reserve_safe(t_spent, clock_before_sec=w_clk, inc_sec=0.0, reserve_sec=0.3)
                w_clk = max(0.5, w_clk - t_spent)
                magnus_think_total += t_spent
                magnus_moves.append(res.move.uci())
                board.push(res.move)

                if board.is_game_over():
                    break
                # Opponent plays Black (fast depth-2 Stockfish)
                opp_res = opp_sf.play(board, chess.engine.Limit(depth=2))
                assert opp_res.move is not None and opp_res.move in board.legal_moves
                b_clk = max(1.0, b_clk - 2.0)
                board.push(opp_res.move)
    finally:
        opp_sf.quit()

    assert len(magnus_moves) == 6
    assert magnus_moves[0] in STANDARD_GM_OPENING_MOVES, (
        f"Unexpected non-GM White move 1 from Magnus: {magnus_moves[0]}"
    )
    assert 0.5 < magnus_think_total < 90.0, f"Implausible 6-move 3+0 blitz total think time: {magnus_think_total:.2f}s"


@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.uci
@pytest.mark.live_model
def test_t4_scenario3_rapid_increment_and_critical_endgame_reserve_checkmate(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T4-S3: 10+5 Rapid vs <4s critical reserve progression (3.5s->1.2s->0.5s) + forced mate-in-1 -> bestmove (none)."""
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    cmd = build_uci_command(
        venv_python, checkpoint=ckpt, prior=e2e_prior_override, no_stockfish=e2e_no_stockfish, think_time_mode="instant"
    )
    mid_board = chess.Board()
    for u in RUY_LOPEZ_12_PLIES:
        mid_board.push_uci(u)

    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1, "ThinkTimeMode": "instant", "Temperature": "0.0", "Seed": 42})

        # (a) 10+5 Rapid comfortable clock (540s)
        r_rapid = eng.play(
            mid_board,
            chess.engine.Limit(white_clock=540.0, black_clock=540.0, white_inc=5.0, black_inc=5.0),
            info=chess.engine.INFO_ALL,
        )
        t_rapid = float(parse_info_string_kv(str(r_rapid.info.get("string") or ""))["think_time_sec"])

        # (b) Critical <4s (0 inc) progression: 3.5s -> 1.2s -> 0.5s
        crit_times: list[float] = []
        for rem in (3.5, 1.2, 0.5):
            r_c = eng.play(
                mid_board,
                chess.engine.Limit(white_clock=rem, black_clock=60.0, white_inc=0.0, black_inc=0.0),
                info=chess.engine.INFO_ALL,
            )
            assert r_c.move in mid_board.legal_moves
            t_c = float(parse_info_string_kv(str(r_c.info.get("string") or ""))["think_time_sec"])
            assert_clock_reserve_safe(t_c, clock_before_sec=rem, inc_sec=0.0, reserve_sec=0.3)
            crit_times.append(t_c)

        assert t_rapid > crit_times[0], (
            f"Rapid 540s think time ({t_rapid:.3f}s) did not exceed critical 3.5s think time ({crit_times[0]:.3f}s)"
        )

        # (c) Forced mate-in-1 -> resulting terminal checkmate emits bestmove (none)
        mate_board = chess.Board(BACK_RANK_MATE_IN_1_FEN)
        r_mate = eng.play(mate_board, chess.engine.Limit(white_clock=60.0, black_clock=60.0), info=chess.engine.INFO_ALL)
        assert r_mate.move is not None and r_mate.move in mate_board.legal_moves
        if not e2e_no_stockfish:
            assert r_mate.move.uci() == "e1e8", f"Expected back-rank mate e1e8, got {r_mate.move.uci()}"
        # Push checkmating move and confirm terminal checkmate -> result.move is None
        mate_board.push_uci("e1e8")
        assert mate_board.is_checkmate()
        r_term = eng.play(mate_board, chess.engine.Limit(time=0.5))
        assert r_term.move is None


@pytest.mark.f6
@pytest.mark.f8
@pytest.mark.web
@pytest.mark.live_model
def test_t4_scenario4_full_web_ui_rest_api_session_white_and_black(live_web_server: RunningWebServer) -> None:
    """T4-S4: Full White (3+2, 5 turns, Undo, Counterfactual, PGN, Resign) + Black (5+0) + Eval + Security session."""
    # (a) White 3+2 session
    rw = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 2, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    assert rw.status_code == 200
    gid_w = rw.json()["game_id"]

    # Play 3 initial turns, undo 1, then play 3 more (5 total active turns? Play 4-5 legal human moves dynamically!)
    for idx in range(3):
        pgn_now = extract_pgn_text(
            requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid_w}, timeout=15.0)
        ) if idx > 0 else ""
        # Use standard safe opening moves or pick legal non-hanging move from current board
        if idx == 0:
            mv = "e2e4"
        elif idx == 1:
            mv = "g1f3"
        else:
            mv = "b1c3"
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid_w, "move_uci": mv, "human_think_sec": 1.2},
            timeout=25.0,
        )
        assert rm.status_code == 200, rm.text
        cur_fen = rm.json()["state_after_magnus"]["fen"]

    # Undo 1 full turn
    ru = requests.post(f"{live_web_server.base_url}/api/game/undo", json={"game_id": gid_w}, timeout=15.0)
    assert ru.status_code == 200
    cur_fen = extract_state(ru.json())["fen"]

    # Play 3 more legal moves (bringing active game to 5 turns)
    for _ in range(3):
        board = chess.Board(cur_fen)
        if board.is_game_over():
            break
        # Pick a clean legal developing/quiet move
        chosen = sorted(board.legal_moves, key=lambda m: m.uci())[0].uci()
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid_w, "move_uci": chosen, "human_think_sec": 1.0},
            timeout=25.0,
        )
        assert rm.status_code == 200, rm.text
        cur_fen = rm.json()["state_after_magnus"]["fen"]

    # Counterfactual probe (non-mutating)
    pgn_pre_cf = extract_pgn_text(
        requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid_w}, timeout=15.0)
    )
    cf180 = extract_decision(
        requests.post(
            f"{live_web_server.base_url}/api/analyze/counterfactual",
            json={"game_id": gid_w, "clock_override_sec": 180.0, "base_sec": 180.0, "temperature": 0.0},
            timeout=25.0,
        ).json()
    )
    cf3 = extract_decision(
        requests.post(
            f"{live_web_server.base_url}/api/analyze/counterfactual",
            json={"game_id": gid_w, "clock_override_sec": 3.0, "base_sec": 180.0, "temperature": 0.0},
            timeout=25.0,
        ).json()
    )
    assert float(cf180["median_think_sec"]) > float(cf3["median_think_sec"])

    pgn_post_cf = extract_pgn_text(
        requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid_w}, timeout=15.0)
    )
    assert pgn_post_cf == pgn_pre_cf
    _, moves_w, clocks_w = parse_pgn_clocks(pgn_post_cf)
    assert len(moves_w) >= 8 and all(c is not None for c in clocks_w)

    # Illegal move -> 400; Resign -> 200
    r_ill = requests.post(
        f"{live_web_server.base_url}/api/game/move",
        json={"game_id": gid_w, "move_uci": "a1h8", "human_think_sec": 0.5},
        timeout=15.0,
    )
    assert r_ill.status_code == 400
    r_res = requests.post(f"{live_web_server.base_url}/api/game/resign", json={"game_id": gid_w}, timeout=15.0)
    assert r_res.status_code == 200

    # (b) Black 5+0 game: Magnus auto-plays move 1, human plays 2 replies
    rb = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "black", "base_sec": 300, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    assert rb.status_code == 200
    gid_b = rb.json()["game_id"]
    fen_b = extract_state(rb.json())["fen"]
    assert " b " in fen_b and rb.json().get("magnus_turn") is not None
    for _ in range(2):
        b = chess.Board(fen_b)
        reply = sorted(b.legal_moves, key=lambda m: m.uci())[0].uci()
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid_b, "move_uci": reply, "human_think_sec": 1.5},
            timeout=25.0,
        )
        assert rm.status_code == 200
        fen_b = rm.json()["state_after_magnus"]["fen"]

    # (c) Eval summary + 4 PNGs + traversal attack rejected
    ev = requests.get(f"{live_web_server.base_url}/api/eval/summary", timeout=15.0)
    assert ev.status_code == 200
    for fig in ("model_comparison.png", "time_trouble_calibration.png", "think_time_pacing.png", "training_curves.png"):
        fr = requests.get(f"{live_web_server.base_url}/api/eval/figures/{fig}", timeout=15.0)
        assert fr.status_code == 200
        assert_valid_png_bytes(fr.content, min_bytes=5_000)

    trav_status, _, _ = raw_http_get(live_web_server.host, live_web_server.port, "/api/eval/figures/../../etc/passwd")
    assert trav_status in {400, 403, 404}


@pytest.mark.f8
@pytest.mark.f9
@pytest.mark.browser
@pytest.mark.web
@pytest.mark.live_model
@pytest.mark.slow
def test_t4_scenario5_browser_full_visual_and_interactive_e2e(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T4-S5 (/browser): Complete headless Chrome E2E across 1440x900 & 1280x800 with verified screenshots."""
    env_shot = os.environ.get("CHESSOUL_SCREENSHOT_DIR")
    shot_dir = Path(env_shot) if env_shot else tmp_path / "t4_s5_browser"
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="full",
        screenshot_dir=shot_dir,
        timeout=150.0,
    )
    rep = res["report"]
    assert rep["passed"] is True, f"Full browser E2E failed: {rep.get('error')}"
    tel = rep["telemetry"]
    assert tel["console_errors"] == []
    assert tel["page_errors"] == []
    assert tel["http_errors"] == []
    assert tel["request_failures"] == []
    assert tel["external_requests"] == []

    shots = rep["details"]["screenshots"]
    for key in ("initial", "board_xray", "counterfactual_shift", "eval_results", "play_as_black"):
        assert key in shots, f"Missing expected screenshot {key!r} in report"
        assert_valid_png(shots[key]["path"], min_bytes=10_000, min_width=1440, min_height=900)


@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f10
def test_t4_scenario6_cli_reproducibility_docs_and_git_hygiene_audit(
    repo_root: Path, venv_python: Path
) -> None:
    """T4-S6: End-to-end audit of scripts, /learn lessons, README, .gitignore, unit suite & clean git branch."""
    # Scripts
    install_sh = require_artifact(repo_root / "scripts" / "install_allie_cpu.sh", feature="F1", milestone="M1", min_bytes=100)
    assert subprocess.run(["bash", "-n", str(install_sh)], capture_output=True, timeout=10).returncode == 0
    train_py = require_artifact(repo_root / "scripts" / "train_magnus_poc.py", feature="F10", milestone="M2", min_bytes=300)
    env, _ = make_tagged_env()
    assert subprocess.run([str(venv_python), str(train_py), "--help"], cwd=str(repo_root), env=env, capture_output=True, timeout=30).returncode == 0

    # Docs
    lessons = require_artifact(repo_root / "docs" / "lessons_learned.md", feature="F10", milestone="M4", min_bytes=2_500).read_text(encoding="utf-8")
    readme = require_artifact(repo_root / "README.md", feature="F10", milestone="M4", min_bytes=1_000).read_text(encoding="utf-8")
    assert "TBD" not in lessons and "TBD" not in readme
    assert "artifacts/magnus_carlsen_v1" in readme and "src.uci" in readme and "src.web_app" in readme

    # Git hygiene
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_root), text=True, timeout=10).strip()
    assert branch in {"main", "alpha"}
    assert subprocess.check_output(["git", "ls-files", ".agents/"], cwd=str(repo_root), text=True, timeout=10).strip() == ""
    assert subprocess.run(["git", "check-ignore", ".agents/test"], cwd=str(repo_root), capture_output=True, timeout=10).returncode == 0

    # Baseline unit suite passes cleanly
    unit_run = subprocess.run(
        [str(venv_python), "-m", "pytest", "tests/test_dataset_prep.py", "tests/test_reranker.py", "-q"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert unit_run.returncode == 0, f"Baseline unit tests failed:\n{unit_run.stdout}\n{unit_run.stderr}"
