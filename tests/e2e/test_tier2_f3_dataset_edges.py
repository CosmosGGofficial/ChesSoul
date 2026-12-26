"""Tier 2 Boundary, Corner & Negative Tests — F3: Dataset Ingestion & Splitting Edge Cases."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from unittest import mock

import pytest
import requests

from tests.e2e.helpers.chess_fixtures import CHESSCOM_SLOW_MOVE1_PGN
from tests.e2e.helpers.guards import require_module

pytestmark = [pytest.mark.tier2, pytest.mark.f3]


def test_dataset_deduplication_identical_and_fallback_hash(repo_root: Path, tmp_path: Path) -> None:
    """T2-F3-01: build_dataset_splits drops BOTH exact game_id duplicates AND fallback-hash duplicates."""
    pp = require_module("src.player_profile", feature="F3", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F3", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    games = []
    for pgn_text, tc_ov in dp.iter_otb_pgns(repo_root / "tests" / "fixtures" / "sample_otb.pgn"):
        meta, rows = dp.parse_game_to_decision_rows(pgn_text, source="otb", profile=profile, time_class_override=tc_ov)
        if meta is not None:
            games.append((meta, rows))
    assert len(games) == 3

    # Duplicate 1: identical game_id
    dup_same_id = (copy.deepcopy(games[0][0]), copy.deepcopy(games[0][1]))
    # Duplicate 2: distinct game_id but identical (timestamp, white, black, moves_hash)
    dup_diff_id_meta = copy.deepcopy(games[1][0])
    dup_diff_id_meta["game_id"] = "different_synthetic_id_999"
    dup_diff_id_rows = copy.deepcopy(games[1][1])
    for r in dup_diff_id_rows:
        r["game_id"] = "different_synthetic_id_999"

    manifest = dp.build_dataset_splits([*games, dup_same_id, (dup_diff_id_meta, dup_diff_id_rows)], profile, tmp_path)
    assert manifest["total_games"] == 3
    assert manifest["duplicates_dropped"] == 2


def test_dataset_empty_games_raises_value_error(repo_root: Path, tmp_path: Path) -> None:
    """T2-F3-02: build_dataset_splits([]) raises ValueError loudly instead of writing corrupt manifest."""
    pp = require_module("src.player_profile", feature="F3", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F3", milestone="M1")
    profile = pp.load_player_profile(repo_root / "configs" / "players" / "magnus_carlsen.json")

    with pytest.raises(ValueError):
        dp.build_dataset_splits([], profile, tmp_path)


def test_dataset_partial_otb_dates_and_boundary_clock_fractions() -> None:
    """T2-F3-03: Partial OTB dates set date_estimated=True; exact clock bucket thresholds hold."""
    dp = require_module("src.dataset_prep", feature="F3", milestone="M1")

    ts, iso, est = dp.parse_utc_timestamp({"Date": "2023.??.??"})
    assert est is True and iso == "2023-01-01T00:00:00Z" and ts > 0

    assert dp.time_pressure_bucket(0.5001) == "comfortable"
    assert dp.time_pressure_bucket(0.50) == "moderate"
    assert dp.time_pressure_bucket(0.2001) == "moderate"
    assert dp.time_pressure_bucket(0.20) == "pressured"
    assert dp.time_pressure_bucket(0.0501) == "pressured"
    assert dp.time_pressure_bucket(0.05) == "critical"
    assert dp.time_pressure_bucket(0.0) == "critical"
    assert dp.time_pressure_bucket(None) == "unknown"


def test_dataset_strict_otb_missing_file_fails_loudly(tmp_path: Path) -> None:
    """T2-F3-04: run_dataset_prep(..., skip_missing_otb=False) raises FileNotFoundError for missing OTB PGN."""
    pp = require_module("src.player_profile", feature="F3", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F3", milestone="M1")

    profile = pp.PlayerProfile(
        player_id="missing_otb_test",
        display_name="Magnus Carlsen",
        otb_pgn_paths=[str(tmp_path / "does_not_exist.pgn")],
        otb_name_aliases=["Carlsen, Magnus"],
    )
    with pytest.raises(FileNotFoundError):
        dp.run_dataset_prep(profile, out_dir=tmp_path / "out", skip_missing_otb=False)


def test_dataset_source_resilience_when_lichess_429_mocked(repo_root: Path, tmp_path: Path) -> None:
    """T2-F3-05: Per-source resilience survives mocked Lichess HTTP 429 and builds valid splits from OTB."""
    pp = require_module("src.player_profile", feature="F3", milestone="M1")
    dp = require_module("src.dataset_prep", feature="F3", milestone="M1")

    profile = pp.PlayerProfile(
        player_id="magnus_resilience",
        display_name="Magnus Carlsen",
        lichess_usernames=["DrNykterstein"],
        otb_pgn_paths=[str(repo_root / "tests" / "fixtures" / "sample_otb.pgn")],
        otb_name_aliases=["Carlsen, Magnus", "Carlsen,M", "Magnus Carlsen"],
    )

    err_resp = requests.Response()
    err_resp.status_code = 429
    http_429 = requests.HTTPError("429 Too Many Requests", response=err_resp)

    kwargs = {"out_dir": tmp_path / "out", "max_lichess": 5, "max_chesscom": 0, "skip_missing_otb": False}
    sig = inspect.signature(dp.run_dataset_prep)
    if "continue_on_error" in sig.parameters:
        kwargs["continue_on_error"] = True

    with mock.patch.object(dp, "fetch_lichess_pgns", side_effect=http_429):
        manifest = dp.run_dataset_prep(profile, **kwargs)

    assert manifest["total_games"] == 3, f"Expected 3 surviving OTB games despite Lichess 429, got {manifest}"
    assert manifest["sources"].get("otb") == 3
