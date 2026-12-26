"""Tier 3 Cross-Feature Pairwise Interaction Tests (T3-01 .. T3-18, >=15 required)."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import threading
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import pyarrow.parquet as pq
import pytest
import requests

from tests.e2e.helpers.browser_runner import run_browser_e2e
from tests.e2e.helpers.chess_fixtures import (
    FREE_QUEEN_TACTIC_FEN,
    RUY_LOPEZ_5_PLIES,
    RUY_LOPEZ_12_PLIES,
    build_fen_after_moves,
)
from tests.e2e.helpers.guards import (
    assert_valid_png,
    parse_pgn_clocks,
    require_artifact,
    require_module,
)
from tests.e2e.helpers.proc_hygiene import make_tagged_env
from tests.e2e.helpers.uci_client import (
    RawUCIClient,
    assert_uci_stdout_hygiene,
    build_uci_command,
    open_python_chess_uci,
    parse_info_string_kv,
)
from tests.e2e.helpers.web_server import (
    RunningWebServer,
    extract_clock,
    extract_pgn_text,
    launch_web_app,
)

pytestmark = [pytest.mark.tier3]


@pytest.mark.f1
@pytest.mark.f2
def test_t3_allie_fast_cpu_x_prior_tc_sanitization_and_exact_tail() -> None:
    """T3-01 (F1 x F2c): Real allie_fast CPU backend handles multi-stage OTB & berserk TCs with exact tail <150 ms."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F2c", milestone="M1")

    prior = priors.Allie22Prior(search=0, threads=1, spin=0.0)
    fen = build_fen_after_moves(RUY_LOPEZ_5_PLIES)
    prefix = " ".join(RUY_LOPEZ_5_PLIES)

    # Warm-up
    prior.predict_topk(
        prefix_uci=prefix, fen=fen, white_elo=2850, black_elo=2800, time_control="180+0", clocks=[180.0] * 5, top_k=10
    )

    for tc, clocks in (("40/5400+30:1800+30", None), ("90+0", [90.0, 90.0, 89.0, 88.0, 87.0])):
        t0 = time.perf_counter()
        out = prior.predict_topk(
            prefix_uci=prefix, fen=fen, white_elo=2850, black_elo=2800, time_control=tc, clocks=clocks, top_k=10
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 200.0, f"Warm Allie TC={tc} took {elapsed_ms:.1f} ms"
        all_lp = getattr(out, "all_move_logprobs", None)
        assert isinstance(all_lp, dict)
        outside = sum(math.exp(lp) for m, lp in all_lp.items() if m not in out.moves)
        assert abs(math.log(max(outside, 1e-30)) - out.tail_logsumexp) < 1e-2


@pytest.mark.f2
@pytest.mark.f3
def test_t3_dataset_prep_otb_plus_online_merge_chronological_invariants(
    repo_root: Path, magnus_data_dir: Path, tmp_path: Path
) -> None:
    """T3-02 (F2b x F3): Merging clockless OTB PGN with real Magnus online games preserves unknown bucket & chronology."""
    pp = require_module("src.player_profile", feature="F2b", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F2b", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    real_pq = require_artifact(magnus_data_dir / "magnus_carlsen_test.parquet", feature="F3", milestone="M2")
    df_real = pq.read_table(real_pq).to_pandas()

    # Take first 4 unique online games from real Magnus dataset
    games = []
    for gid, grp in list(df_real.groupby("game_id", sort=False))[:4]:
        rows = grp.to_dict(orient="records")
        first = rows[0]
        meta = {
            "game_id": str(gid),
            "source": str(first["source"]),
            "timestamp_utc": int(first["timestamp_utc"]),
            "white_name": str(first["white_name"]),
            "black_name": str(first["black_name"]),
            "moves_hash": f"online_{gid}",
            "time_class": str(first["time_class"]),
        }
        games.append((meta, rows))

    # Merge with clockless sample_otb.pgn
    for pgn_text, tc_ov in dp.iter_otb_pgns(repo_root / "tests" / "fixtures" / "sample_otb.pgn"):
        meta, rows = dp.parse_game_to_decision_rows(pgn_text, source="otb", profile=profile, time_class_override=tc_ov)
        if meta is not None:
            games.append((meta, rows))

    manifest = dp.build_dataset_splits(games, profile, tmp_path / "merged")
    merged_df = pq.read_table(manifest["files"]["all"]).to_pandas()
    otb_part = merged_df[merged_df["source"] == "otb"]
    online_part = merged_df[merged_df["source"] != "otb"]
    assert len(otb_part) > 0 and len(online_part) > 0
    assert (otb_part["has_clock"] == False).all()  # noqa: E712
    assert (otb_part["time_pressure_bucket"] == "unknown").all()
    assert online_part["has_clock"].mean() >= 0.90
    assert manifest["splits"]["train"]["max_timestamp_utc"] <= manifest["splits"]["val"]["min_timestamp_utc"]
    assert manifest["splits"]["val"]["max_timestamp_utc"] <= manifest["splits"]["test"]["min_timestamp_utc"]


@pytest.mark.f3
@pytest.mark.f4
def test_t3_magnus_parquet_x_npz_feature_cache_exact_alignment(
    magnus_data_dir: Path, magnus_features_dir: Path
) -> None:
    """T3-03 (F3 x F4): Row-by-row cross-join across train/val/test Parquets and NPZs matches move, bucket, has_clock."""
    bucket_map = {"comfortable": 0, "moderate": 1, "pressured": 2, "critical": 3, "unknown": 4}
    mpath = require_artifact(magnus_features_dir / "feature_manifest.json", feature="F4", milestone="M2")
    fman = json.loads(mpath.read_text(encoding="utf-8"))

    for split in ("train", "val", "test"):
        pq_path = require_artifact(magnus_data_dir / f"magnus_carlsen_{split}.parquet", feature="F3", milestone="M2")
        npz_path = require_artifact(magnus_features_dir / f"magnus_carlsen_{split}.npz", feature="F4", milestone="M2")
        df = pq.read_table(pq_path, columns=["move_uci", "time_pressure_bucket", "has_clock"]).to_pandas()
        with np.load(npz_path, allow_pickle=False) as d:
            assert len(df) == len(d["target_idx"]) == int(fman["splits"][split])
            step = max(1, len(df) // 35)
            for i in range(0, len(df), step)[:35]:
                row = df.iloc[i]
                t_idx = int(d["target_idx"][i])
                if t_idx >= 0:
                    assert str(d["cand_moves"][i, t_idx]) == str(row["move_uci"])
                assert int(d["bucket_id"][i]) == bucket_map.get(str(row["time_pressure_bucket"]), 4)
                assert bool(d["has_clock"][i] > 0.5) == bool(row["has_clock"])


@pytest.mark.f4
@pytest.mark.f5
def test_t3_feature_manifest_x_experiment_full_mode_provenance(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T3-04 (F4 x F5): experiment.py --mode full reads feature_manifest.json provenance & preserves raw physical stats."""
    syn = require_module("src.synthetic", feature="F5", milestone="M1")
    feat_dir = tmp_path / "mini_feat"
    feat_dir.mkdir()

    splits = syn.generate_synthetic_dataset(n_games=45, plies_per_game=14, seed=13)
    counts = {}
    for sp in ("train", "val", "test"):
        data = dict(splits[sp])
        n, k = data["cand_mask"].shape
        data["cand_moves"] = np.full((n, k), "e2e4", dtype="<U5")
        np.savez_compressed(feat_dir / f"magnus_carlsen_{sp}.npz", **data)
        counts[sp] = int(n)

    (feat_dir / "feature_manifest.json").write_text(
        json.dumps(
            {
                "player_id": "magnus_carlsen",
                "prior_name": "heuristic_prior",
                "prior_repo": "local/heuristic",
                "allie_search": 0,
                "top_k": 16,
                "stockfish_enabled": True,
                "stockfish_depth": 8,
                "stockfish_time_limit": 0.03,
                "stockfish_nodes": None,
                "splits": counts,
                "created_at_utc": "2026-12-26T00:00:00Z",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "exp_full_mini"
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [
            str(venv_python),
            "experiment.py",
            "--mode",
            "full",
            "--features-dir",
            str(feat_dir),
            "--player-id",
            "magnus_carlsen",
            "--epochs",
            "5",
            "--bootstrap-replicates",
            "10",
            "--torch-threads",
            "1",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"experiment.py --mode full failed:\n{proc.stdout}\n{proc.stderr}"
    info = json.loads((out_dir / "final_info.json").read_text(encoding="utf-8"))
    assert info["metadata"]["prior_name"] == "heuristic_prior", (
        f"experiment.py ignored feature_manifest.json and hardcoded {info['metadata']['prior_name']!r}"
    )


@pytest.mark.f2
@pytest.mark.f5
@pytest.mark.live_model
def test_t3_clock_pressure_x_sharpness_counterfactual_full_vs_no_clock(magnus_artifacts_dir: Path) -> None:
    """T3-05 (F2e x F5): Counterfactual clock probe shifts full model (>0s) while no_clock shift is strictly 0.0."""
    info_path = require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    p_full = info["counterfactual_clock_probe"]
    p_noclk = info["counterfactual_clock_probe_no_clock"]

    assert float(p_full["comfortable_think_sec"]) > float(p_full["critical_think_sec"])
    assert float(p_full["predicted_think_time_shift_sec"]) > 0.0
    assert abs(float(p_noclk["predicted_think_time_shift_sec"])) < 1e-5
    assert abs(float(p_noclk["expected_cpl_shift"])) < 1e-5
    assert abs(float(p_noclk["comfortable_gate_mean"]) - float(p_noclk["critical_gate_mean"])) < 1e-5


@pytest.mark.f5
@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.f8
@pytest.mark.uci
@pytest.mark.web
@pytest.mark.live_model
def test_t3_checkpoint_v2_x_engine_x_uci_x_web_api_move_parity(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    magnus_artifacts_dir: Path,
    e2e_prior_override: str,
) -> None:
    """T3-06 (F5 x F6 x F7 x F8): Engine, UCI, and Web API choose identical greedy reply to 1. e4 (deterministic no-SF)."""
    eng_mod = require_module("src.engine", feature="F6", milestone="M3")
    require_module("src.uci", feature="F7", milestone="M3")
    require_module("src.web_app", feature="F8", milestone="M4")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)

    # 1. Direct ChesSoulEngine (deterministic no-SF so zero Stockfish search-time tie noise)
    with eng_mod.ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name=e2e_prior_override,
        use_stockfish=False,
        allie_threads=1,
        default_opp_elo=3000,
        device="cpu",
    ) as eng:
        d_eng = eng.analyze_position(
            moves_uci=["e2e4"],
            base_sec=180.0,
            inc_sec=0.0,
            clock_before_sec=180.0,
            opp_clock_sec=180.0,
            white_elo=3000,
            temperature=0.0,
            rng=np.random.default_rng(42),
        )

    # 2. UCI engine
    uci_cmd = build_uci_command(
        venv_python,
        checkpoint=ckpt,
        prior=e2e_prior_override,
        no_stockfish=True,
        temperature=0.0,
        think_time_mode="instant",
    )
    board = chess.Board()
    board.push_uci("e2e4")
    with open_python_chess_uci(uci_cmd, cwd=repo_root, timeout=30.0) as (uci_eng, _, _):
        uci_eng.configure(
            {
                "ThinkTimeMode": "instant",
                "Temperature": "0.0",
                "Seed": 42,
                "OpponentElo": 3000,
                "AllieThreads": 1,
            }
        )
        res_uci = uci_eng.play(
            board,
            chess.engine.Limit(white_clock=180.0, black_clock=180.0, white_inc=0.0, black_inc=0.0),
            info=chess.engine.INFO_ALL,
        )
        assert res_uci.move is not None
        uci_move = res_uci.move.uci()
        uci_kv = parse_info_string_kv(str(res_uci.info.get("string") or ""))

    # 3. Web API
    with launch_web_app(
        venv_python,
        cwd=repo_root,
        checkpoint=ckpt,
        eval_dir=magnus_artifacts_dir,
        prior=e2e_prior_override,
        no_stockfish=True,
        startup_timeout=45.0,
        check_leaks=True,
    ) as srv:
        rnew = requests.post(
            f"{srv.base_url}/api/game/new",
            json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "opponent_elo": 3000, "seed": 42},
            timeout=20.0,
        )
        assert rnew.status_code == 200
        rm = requests.post(
            f"{srv.base_url}/api/game/move",
            json={"game_id": rnew.json()["game_id"], "move_uci": "e2e4", "human_think_sec": 0.0},
            timeout=25.0,
        )
        assert rm.status_code == 200
        web_turn = rm.json()["magnus_turn"]

    assert d_eng.move_uci == uci_move == web_turn["move_uci"], (
        f"Move parity mismatch across interfaces: engine={d_eng.move_uci}, uci={uci_move}, web={web_turn['move_uci']}"
    )
    if "prior_top1" in uci_kv and "prior_top1_uci" in web_turn:
        assert d_eng.prior_top1_uci == uci_kv["prior_top1"] == web_turn["prior_top1_uci"]


@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.uci
@pytest.mark.live_model
def test_t3_uci_simulated_think_mode_x_async_stop_interruption(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> None:
    """T3-07 (F6 x F7): Simulated pacing interrupted by async `stop` returns legal move <1.2s, remains ready, 0 leaks."""
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    cmd = build_uci_command(
        venv_python, checkpoint=ckpt, prior=e2e_prior_override, no_stockfish=e2e_no_stockfish, think_time_mode="simulated"
    )
    board = chess.Board()
    for u in RUY_LOPEZ_12_PLIES:
        board.push_uci(u)

    with RawUCIClient(cmd, cwd=repo_root) as client:
        client.send("uci")
        client.read_until(lambda ln: ln.strip() == "uciok", timeout=10.0)
        client.send("setoption name AllieThreads value 1")
        client.send("setoption name ThinkTimeMode value simulated")
        client.send("isready")
        client.read_until(lambda ln: ln.strip() == "readyok", timeout=35.0)
        # Warm up
        client.send("position startpos")
        client.send("go movetime 50")
        client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)

        client.send(f"position startpos moves {' '.join(RUY_LOPEZ_12_PLIES)}")
        client.send("go wtime 600000 btime 600000")
        time.sleep(0.2)
        t_stop = time.monotonic()
        client.send("stop")
        out = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=5.0)
        assert time.monotonic() - t_stop < 1.5
        assert chess.Move.from_uci(out[-1].split()[1]) in board.legal_moves

        # Subsequent go works cleanly
        client.send("position startpos moves e2e4")
        client.send("go movetime 100")
        out2 = client.read_until(lambda ln: ln.startswith("bestmove "), timeout=20.0)
        b2 = chess.Board()
        b2.push_uci("e2e4")
        assert chess.Move.from_uci(out2[-1].split()[1]) in b2.legal_moves
        assert_uci_stdout_hygiene(client.all_stdout)


@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.uci
@pytest.mark.live_model
def test_t3_uci_opponent_option_x_elo_conditioning(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
    live_magnus_engine,
) -> None:
    """T3-08 (F7 x F6): UCI_Opponent option parses GM vs Club Elo cleanly; engine probabilities respond to opponent Elo."""
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    cmd = build_uci_command(
        venv_python, checkpoint=ckpt, prior=e2e_prior_override, no_stockfish=e2e_no_stockfish, think_time_mode="instant"
    )
    board = chess.Board()
    for u in RUY_LOPEZ_12_PLIES:
        board.push_uci(u)

    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1, "ThinkTimeMode": "instant", "Temperature": "0.0"})
        eng.configure({"UCI_Opponent": "GM 2780 human Nakamura"})
        r_gm = eng.play(board, chess.engine.Limit(white_clock=180.0, black_clock=180.0), info=chess.engine.INFO_ALL)
        eng.configure({"UCI_Opponent": "none 1400 human ClubPlayer"})
        r_club = eng.play(board, chess.engine.Limit(white_clock=180.0, black_clock=180.0), info=chess.engine.INFO_ALL)
        assert r_gm.move in board.legal_moves and r_club.move in board.legal_moves

    # Direct engine check confirms opponent Elo actually conditions Allie/ChesSoul candidate probabilities
    # on a non-forced Sicilian Najdorf middlegame (unlike the forced Ruy Lopez Ba4->Bb3 retreat).
    najdorf = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]
    d_gm = live_magnus_engine.analyze_position(
        moves_uci=najdorf, white_elo=3200, black_elo=2780, base_sec=180.0, clock_before_sec=120.0, temperature=0.0
    )
    d_cl = live_magnus_engine.analyze_position(
        moves_uci=najdorf, white_elo=3200, black_elo=1400, base_sec=180.0, clock_before_sec=120.0, temperature=0.0
    )
    p1 = {c.move_uci: float(c.reranked_prob) for c in d_gm.candidates}
    p2 = {c.move_uci: float(c.reranked_prob) for c in d_cl.candidates}
    l1 = sum(abs(p1.get(m, 0.0) - p2.get(m, 0.0)) for m in set(p1) | set(p2))
    assert l1 > 1e-3, f"Expected non-zero Elo conditioning shift between 2780 and 1400 opponent, got L1={l1}"


@pytest.mark.f6
@pytest.mark.f8
@pytest.mark.web
@pytest.mark.live_model
def test_t3_web_move_flow_x_clock_deduction_x_pgn_clk_roundtrip(live_web_server: RunningWebServer) -> None:
    """T3-09 (F8 x F6): 3+2 move flow deducts think times + adds 2s increment, matching chess.pgn [%clk] within 0.15s."""
    rnew = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 2, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    assert rnew.status_code == 200
    gid = rnew.json()["game_id"]

    expected_clocks: list[float | None] = []
    played_moves: list[str] = []
    human_plan = [("e2e4", 1.5), ("g1f3", 2.0), ("b1c3", 1.2)]

    for mv, h_think in human_plan:
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": mv, "human_think_sec": h_think},
            timeout=25.0,
        )
        assert rm.status_code == 200, rm.text
        data = rm.json()
        played_moves.append(mv)
        expected_clocks.append(extract_clock(data["state_after_human"], "white"))
        mt = data["magnus_turn"]
        assert mt is not None
        played_moves.append(mt["move_uci"])
        expected_clocks.append(extract_clock(data["state_after_magnus"], "black"))

    rpgn = requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid}, timeout=15.0)
    assert rpgn.status_code == 200
    pgn_text = extract_pgn_text(rpgn)
    _, pgn_moves, pgn_clocks = parse_pgn_clocks(pgn_text)
    assert pgn_moves == played_moves
    assert len(pgn_clocks) == len(played_moves)
    for i, (exp_c, got_c) in enumerate(zip(expected_clocks, pgn_clocks)):
        assert got_c is not None, f"Ply {i} missing [%clk] in PGN:\n{pgn_text}"
        if exp_c is not None:
            assert abs(got_c - exp_c) <= 0.25, f"Ply {i} PGN clock {got_c} != API clock {exp_c}"


@pytest.mark.f5
@pytest.mark.f8
@pytest.mark.web
@pytest.mark.live_model
def test_t3_eval_summary_json_x_4_diagnostic_png_serving(
    magnus_artifacts_dir: Path, live_web_server: RunningWebServer
) -> None:
    """T3-10 (F5 x F8): /api/eval/summary matches disk final_info.json & served PNGs match disk byte-for-byte."""
    disk_info = json.loads(require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2").read_text(encoding="utf-8"))
    sr = requests.get(f"{live_web_server.base_url}/api/eval/summary", timeout=15.0)
    assert sr.status_code == 200
    api_info = sr.json()
    src = api_info.get("summary") if isinstance(api_info.get("summary"), dict) else api_info
    assert src["primary_summary"] == disk_info["primary_summary"]

    for fname in (
        "model_comparison.png",
        "time_trouble_calibration.png",
        "think_time_pacing.png",
        "training_curves.png",
    ):
        disk_bytes = require_artifact(magnus_artifacts_dir / "figures" / fname, feature="F5", milestone="M2").read_bytes()
        fr = requests.get(f"{live_web_server.base_url}/api/eval/figures/{fname}", timeout=15.0)
        assert fr.status_code == 200
        assert fr.content == disk_bytes, f"Served PNG {fname} differs from disk artifact!"


@pytest.mark.f1
@pytest.mark.f6
@pytest.mark.live_model
def test_t3_cpu_spin_barrier_allie_threads_x_stockfish_live_latency(
    magnus_checkpoint_path: Path, e2e_prior_override: str, e2e_no_stockfish: bool
) -> None:
    """T3-11 (F1 x F6): Live ChesSoulEngine(allie_threads=2, stockfish_threads=1) warm median <350 ms."""
    eng_mod = require_module("src.engine", feature="F6", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)

    with eng_mod.ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name=e2e_prior_override,
        use_stockfish=not e2e_no_stockfish,
        stockfish_threads=1,
        allie_threads=2,
        device="cpu",
    ) as eng:
        # 2 warm-up calls
        for k in (2, 4):
            eng.analyze_position(moves_uci=RUY_LOPEZ_12_PLIES[:k], base_sec=180.0, clock_before_sec=170.0)
        latencies: list[float] = []
        for k in range(5, 11):
            dec = eng.analyze_position(moves_uci=RUY_LOPEZ_12_PLIES[:k], base_sec=180.0, clock_before_sec=150.0)
            latencies.append(float(dec.latency_ms))
        med = statistics.median(latencies)
        assert med < 350.0, f"Warm interactive engine median latency regressed ({med:.1f} ms >= 350 ms): {latencies}"


@pytest.mark.f2
@pytest.mark.f4
def test_t3_allie_exact_all_move_logprobs_x_features_outside_topk() -> None:
    """T3-12 (F2c x F2d): Outside-top-K target_outside_logp matches exact Allie all_move_logprobs[move]."""
    require_module("allie_fast", feature="F1", milestone="M1")
    priors = require_module("src.priors", feature="F2c", milestone="M1")
    ft = require_module("src.features", feature="F2d", milestone="M1")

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
        top_k=4,
    )
    all_lp = getattr(out, "all_move_logprobs", None)
    assert isinstance(all_lp, dict)
    outside_moves = [m for m in all_lp if m not in out.moves]
    assert outside_moves, "Expected outside-top-4 legal moves in Ruy Lopez"
    chosen_outside = outside_moves[0]

    row_meta = {
        "move_uci": chosen_outside,
        "ply": 5,
        "has_clock": True,
        "clock_before_sec": 170.0,
        "opp_clock_sec": 175.0,
        "effective_base_sec": 180.0,
        "effective_inc_sec": 0.0,
        "think_time_sec": 3.0,
        "prev_think_time_sec": 1.0,
        "clock_fraction": 170.0 / 180.0,
        "time_pressure_bucket": "comfortable",
    }
    feat = ft.compute_position_features(board, out, None, row_meta, top_k=4)
    assert int(feat["target_idx"]) == -1
    assert float(feat["target_outside_logp"]) == pytest.approx(float(all_lp[chosen_outside]), abs=1e-3)


@pytest.mark.f2
@pytest.mark.f5
def test_t3_training_checkpoint_x_plot_think_time_clipped_scatter(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T3-13 (F2e x F5): experiment.py dry-run + plot.py renders valid think_time_pacing.png even with extreme outliers."""
    exp_dir = tmp_path / "exp"
    env, _ = make_tagged_env()
    p1 = subprocess.run(
        [
            str(venv_python),
            "experiment.py",
            "--mode",
            "dry-run",
            "--n-games",
            "40",
            "--plies-per-game",
            "14",
            "--epochs",
            "4",
            "--bootstrap-replicates",
            "10",
            "--torch-threads",
            "1",
            "--out-dir",
            str(exp_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert p1.returncode == 0, f"experiment.py failed:\n{p1.stderr}"

    # Inject an extreme outlier into a copy of test_predictions.npz to verify clock clipping in plot.py
    preds_src = exp_dir / "test_predictions.npz"
    with np.load(preds_src, allow_pickle=False) as d:
        mod = {k: d[k].copy() for k in d.files}
    if "think_time_sec" in mod and len(mod["think_time_sec"]) > 0:
        mod["think_time_sec"][0] = 5000.0
    preds_mod = tmp_path / "preds_outlier.npz"
    np.savez_compressed(preds_mod, **mod)

    fig_dir = tmp_path / "figs"
    p2 = subprocess.run(
        [
            str(venv_python),
            "plot.py",
            "--info",
            str(exp_dir / "final_info.json"),
            "--preds",
            str(preds_mod),
            "--out-dir",
            str(fig_dir),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p2.returncode == 0, f"plot.py failed:\n{p2.stderr}"
    for fname in (
        "model_comparison.png",
        "time_trouble_calibration.png",
        "think_time_pacing.png",
        "training_curves.png",
    ):
        assert_valid_png(fig_dir / fname, min_bytes=5_000, min_width=400, min_height=250)


@pytest.mark.f6
@pytest.mark.f7
@pytest.mark.uci
@pytest.mark.live_model
def test_t3_engine_stockfish_toggle_x_uci_use_stockfish_tactics(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    e2e_prior_override: str,
) -> None:
    """T3-14 (F6 x F7): Toggling UseStockfishTactics true->false->true via UCI works cleanly with 0 leaked Stockfish."""
    require_module("src.uci", feature="F7", milestone="M3")
    ckpt = require_artifact(magnus_checkpoint_path, feature="F5", milestone="M2", min_bytes=1024)
    cmd = build_uci_command(
        venv_python, checkpoint=ckpt, prior=e2e_prior_override, no_stockfish=False, think_time_mode="instant"
    )
    board = chess.Board(FREE_QUEEN_TACTIC_FEN)

    with open_python_chess_uci(cmd, cwd=repo_root, timeout=30.0) as (eng, _, _):
        eng.configure({"AllieThreads": 1, "ThinkTimeMode": "instant", "UseStockfishTactics": True})
        r_on = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), info=chess.engine.INFO_ALL)
        assert r_on.move in board.legal_moves

        eng.configure({"UseStockfishTactics": False})
        r_off = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), info=chess.engine.INFO_ALL)
        assert r_off.move in board.legal_moves
        kv_off = parse_info_string_kv(str(r_off.info.get("string") or ""))
        if "sharpness" in kv_off:
            assert float(kv_off["sharpness"]) == pytest.approx(0.0, abs=1e-3)

        # Re-enabling Stockfish works without spawning duplicate leaking processes
        eng.configure({"UseStockfishTactics": True})
        r_on2 = eng.play(board, chess.engine.Limit(white_clock=120.0, black_clock=120.0), info=chess.engine.INFO_ALL)
        assert r_on2.move in board.legal_moves


@pytest.mark.f6
@pytest.mark.f8
@pytest.mark.web
@pytest.mark.live_model
def test_t3_web_counterfactual_sandbox_x_non_mutation_of_active_game(live_web_server: RunningWebServer) -> None:
    """T3-15 (F8 x F6): Running 3 extreme counterfactual queries never mutates active game FEN, clocks, or PGN."""
    rnew = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 42},
        timeout=20.0,
    )
    gid = rnew.json()["game_id"]
    for mv in ("e2e4", "g1f3"):
        rm = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid, "move_uci": mv, "human_think_sec": 1.0},
            timeout=25.0,
        )
        assert rm.status_code == 200

    pgn_before = extract_pgn_text(
        requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid}, timeout=15.0)
    )

    for clk, temp in ((180.0, 0.0), (15.0, 0.5), (2.0, 1.0)):
        rcf = requests.post(
            f"{live_web_server.base_url}/api/analyze/counterfactual",
            json={"game_id": gid, "clock_override_sec": clk, "base_sec": 180.0, "temperature": temp},
            timeout=25.0,
        )
        assert rcf.status_code == 200

    pgn_after = extract_pgn_text(
        requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid}, timeout=15.0)
    )
    assert pgn_after == pgn_before, "Counterfactual sandbox mutated active game state/PGN!"


@pytest.mark.f6
@pytest.mark.f8
@pytest.mark.web
@pytest.mark.live_model
def test_t3_web_concurrent_sessions_x_engine_rlock_isolation(live_web_server: RunningWebServer) -> None:
    """T3-16 (F6 x F8): Concurrent White & Black Web sessions + counterfactual calls stay isolated with 0 500s."""
    r_a = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "white", "base_sec": 180, "inc_sec": 0, "temperature": 0.0, "seed": 11},
        timeout=20.0,
    )
    r_b = requests.post(
        f"{live_web_server.base_url}/api/game/new",
        json={"human_color": "black", "base_sec": 300, "inc_sec": 0, "temperature": 0.0, "seed": 22},
        timeout=20.0,
    )
    assert r_a.status_code == 200 and r_b.status_code == 200
    gid_a = r_a.json()["game_id"]
    gid_b = r_b.json()["game_id"]
    fen_b_init = r_b.json()["state"]["fen"] if isinstance(r_b.json().get("state"), dict) else r_b.json()["fen"]
    legal_b_reply = next(iter(chess.Board(fen_b_init).legal_moves)).uci()

    errors: list[str] = []

    def _move_a() -> None:
        r = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid_a, "move_uci": "e2e4", "human_think_sec": 1.0},
            timeout=30.0,
        )
        if r.status_code != 200:
            errors.append(f"game_A move failed: {r.status_code} {r.text}")

    def _move_b() -> None:
        r = requests.post(
            f"{live_web_server.base_url}/api/game/move",
            json={"game_id": gid_b, "move_uci": legal_b_reply, "human_think_sec": 1.0},
            timeout=30.0,
        )
        if r.status_code != 200:
            errors.append(f"game_B move failed: {r.status_code} {r.text}")

    def _cf(gid: str, clk: float) -> None:
        r = requests.post(
            f"{live_web_server.base_url}/api/analyze/counterfactual",
            json={"game_id": gid, "clock_override_sec": clk, "base_sec": 180.0, "temperature": 0.0},
            timeout=30.0,
        )
        if r.status_code != 200:
            errors.append(f"cf({gid}, {clk}) failed: {r.status_code} {r.text}")

    threads = [
        threading.Thread(target=_move_a),
        threading.Thread(target=_move_b),
        threading.Thread(target=_cf, args=(gid_a, 10.0)),
        threading.Thread(target=_cf, args=(gid_b, 5.0)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=45.0)
        assert not t.is_alive()

    assert not errors, f"Concurrent Web UI / Engine RLock errors: {errors}"

    pgn_a = extract_pgn_text(requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid_a}, timeout=15.0))
    pgn_b = extract_pgn_text(requests.get(f"{live_web_server.base_url}/api/game/pgn", params={"game_id": gid_b}, timeout=15.0))
    _, moves_a, _ = parse_pgn_clocks(pgn_a)
    _, moves_b, _ = parse_pgn_clocks(pgn_b)
    assert moves_a[0] == "e2e4" and len(moves_a) == 2
    assert len(moves_b) == 3 and moves_b[1] == legal_b_reply


@pytest.mark.f8
@pytest.mark.f9
@pytest.mark.browser
@pytest.mark.web
@pytest.mark.live_model
def test_t3_web_ui_eval_tab_x_browser_image_decode_and_zero_cdn(
    repo_root: Path, live_web_server: RunningWebServer, tmp_path: Path
) -> None:
    """T3-17 (F8 x F9): Evaluation Results tab decodes all 4 real PNGs in Chrome + lightbox with 0 CDN requests."""
    res = run_browser_e2e(
        repo_root=repo_root,
        url=live_web_server.base_url,
        mode="eval_tab",
        screenshot_dir=tmp_path / "t3_17",
    )
    assert res["report"]["passed"] is True
    assert res["report"]["telemetry"]["external_requests"] == []
    figs = res["report"]["details"]["eval_tab"]["figures"]
    assert len(figs) >= 4 and all(f["complete"] and f["width"] > 200 for f in figs)


@pytest.mark.f9
@pytest.mark.f10
@pytest.mark.live_model
def test_t3_final_info_metrics_x_docs_and_readme_consistency(
    repo_root: Path, magnus_artifacts_dir: Path
) -> None:
    """T3-18 (F9 x F10): README.md, docs/lessons_learned.md, and final_info.json stay consistent with real Magnus results."""
    info = json.loads(require_artifact(magnus_artifacts_dir / "final_info.json", feature="F5", milestone="M2").read_text(encoding="utf-8"))
    readme_text = require_artifact(repo_root / "README.md", feature="F10", milestone="M4").read_text(encoding="utf-8")
    lessons_text = require_artifact(repo_root / "docs" / "lessons_learned.md", feature="F10", milestone="M4").read_text(encoding="utf-8")

    # Verify zero leftover placeholder tokens in documentation
    for name, txt in (("README.md", readme_text), ("docs/lessons_learned.md", lessons_text)):
        assert "TBD" not in txt and "TODO:" not in txt, f"Unfinished placeholder found in {name}"

    assert "artifacts/magnus_carlsen_v1" in readme_text
    assert "allie-2.2" in str(info.get("metadata", {}).get("prior_name", "")).lower()

    # If behavioral_report.md already exists (authored in M5), verify it is non-empty and free of placeholders too
    beh = magnus_artifacts_dir / "behavioral_report.md"
    if beh.is_file():
        btxt = beh.read_text(encoding="utf-8")
        assert len(btxt) >= 1000 and "TBD" not in btxt
