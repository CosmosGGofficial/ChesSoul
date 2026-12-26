"""Unit tests for player profiles and the Lichess/Chess.com/OTB dataset pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.dataset_prep import (
    DECISION_SCHEMA,
    build_dataset_splits,
    iter_otb_pgns,
    parse_game_to_decision_rows,
    parse_time_control,
    parse_utc_timestamp,
    time_pressure_bucket,
)
from src.player_profile import PlayerProfile, load_player_profile, matches_player

FIXTURE_OTB = Path(__file__).parent / "fixtures" / "sample_otb.pgn"

LICHESS_SAMPLE_PGN = """[Event "Titled Arena"]
[Site "https://lichess.org/game/ABC12345"]
[Date "2026.11.20"]
[UTCDate "2026.11.20"]
[UTCTime "19:00:00"]
[White "DrNykterstein"]
[Black "StrongGM"]
[Result "1-0"]
[GameId "ABC12345"]
[WhiteElo "3200"]
[BlackElo "2950"]
[Variant "Standard"]
[TimeControl "180+0"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:55] } 2... Nc6 { [%clk 0:02:56] } 3. Bb5 { [%clk 0:02:40] } 3... a6 { [%clk 0:02:50] } 4. Ba4 { [%clk 0:02:30] } 4... Nf6 { [%clk 0:02:48] } 1-0
"""

CHESSCOM_DECIMAL_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.01"]
[UTCDate "2026.12.01"]
[UTCTime "18:56:32"]
[White "Tenergy19"]
[Black "MagnusCarlsen"]
[Result "0-1"]
[WhiteElo "2974"]
[BlackElo "3335"]
[TimeControl "180+1"]
[Link "https://www.chess.com/game/live/999888777"]

1. d4 {[%clk 0:02:59.9]} 1... Nf6 {[%clk 0:02:59.5]} 2. c4 {[%clk 0:02:58.0]} 2... g6 {[%clk 0:02:55.5]} 3. Nc3 {[%clk 0:02:56.0]} 3... Bg7 {[%clk 0:02:54.0]} 4. e4 {[%clk 0:02:52.0]} 4... d6 {[%clk 0:02:45.0]} 0-1
"""

BERSERK_PGN = """[Event "Bullet Arena"]
[Site "https://lichess.org/game/BERSERK1"]
[UTCDate "2026.11.21"]
[UTCTime "20:00:00"]
[White "DrNykterstein"]
[Black "Opponent"]
[Result "1-0"]
[GameId "BERSERK1"]
[WhiteElo "3210"]
[BlackElo "2800"]
[Variant "Standard"]
[TimeControl "180+2"]

1. e4 { [%clk 0:01:30] } 1... c5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:01:28] } 2... d6 { [%clk 0:02:58] } 3. d4 { [%clk 0:01:20] } 3... cxd4 { [%clk 0:02:56] } 1-0
"""


def _magnus_profile() -> PlayerProfile:
    return load_player_profile(Path(__file__).parents[1] / "configs" / "players" / "magnus_carlsen.json")


def test_time_control_parsing() -> None:
    assert parse_time_control("180+0") == (180.0, 0.0, "blitz")
    assert parse_time_control("180+2") == (180.0, 2.0, "blitz")
    assert parse_time_control("60+0") == (60.0, 0.0, "bullet")
    assert parse_time_control("900+10") == (900.0, 10.0, "rapid")
    assert parse_time_control("40/5400+30:1800+30") == (5400.0, 30.0, "classical")
    assert parse_time_control("1/86400")[2] == "correspondence"
    assert parse_time_control("-")[2] == "unknown"


def test_timestamp_and_pressure_buckets() -> None:
    ts, iso, est = parse_utc_timestamp({"Date": "2023.??.??"})
    assert est is True
    assert iso == "2023-01-01T00:00:00Z"
    assert ts > 0
    assert time_pressure_bucket(0.75) == "comfortable"
    assert time_pressure_bucket(0.35) == "moderate"
    assert time_pressure_bucket(0.10) == "pressured"
    assert time_pressure_bucket(0.03) == "critical"
    assert time_pressure_bucket(None) == "unknown"


def test_player_matching_online_and_otb() -> None:
    profile = _magnus_profile()
    assert matches_player("drnykterstein", "lichess", profile)
    assert not matches_player("magnuscarlsen", "lichess", profile)
    assert matches_player("MagnusCarlsen", "chesscom", profile)
    assert matches_player("Carlsen, Magnus", "otb", profile)
    assert matches_player("Carlsen,M", "otb", profile)
    assert matches_player("Magnus Carlsen", "otb", profile)
    assert not matches_player("Nakamura, Hikaru", "otb", profile)


def test_lichess_and_chesscom_decimal_clocks() -> None:
    profile = _magnus_profile()
    meta_l, rows_l = parse_game_to_decision_rows(LICHESS_SAMPLE_PGN, source="lichess", profile=profile)
    assert meta_l is not None
    assert len(rows_l) == 3  # plies 2, 4, 6 (ply 0 skipped since min_ply=2)
    assert rows_l[0]["ply"] == 2
    assert rows_l[0]["think_time_sec"] == pytest.approx(5.0)
    assert rows_l[1]["think_time_sec"] == pytest.approx(15.0)
    assert rows_l[0]["has_clock"] is True

    meta_c, rows_c = parse_game_to_decision_rows(CHESSCOM_DECIMAL_PGN, source="chesscom", profile=profile)
    assert meta_c is not None
    assert len(rows_c) == 3  # Black plies 3, 5, 7
    assert rows_c[0]["player_color"] == "black"
    # Before move 2...g6: 179.5s; inc=1.0s; after: 175.5s -> think = 5.0s
    assert rows_c[0]["think_time_sec"] == pytest.approx(5.0)
    clocks_prefix = json.loads(rows_c[0]["prefix_clocks_json"])
    assert len(clocks_prefix) == 3


def test_berserk_detection() -> None:
    profile = _magnus_profile()
    meta, rows = parse_game_to_decision_rows(BERSERK_PGN, source="lichess", profile=profile)
    assert meta is not None
    assert rows[0]["is_berserk"] is True
    assert rows[0]["effective_base_sec"] == pytest.approx(90.0)
    assert rows[0]["effective_inc_sec"] == pytest.approx(0.0)
    # 90 -> 88 with 0 inc -> 2.0s think (NOT 94s!)
    assert rows[0]["think_time_sec"] == pytest.approx(2.0)


def test_otb_fixture_ingestion_and_parquet_splits(tmp_path: Path) -> None:
    profile = _magnus_profile()
    games = []
    for pgn_text, tc_ov in iter_otb_pgns(FIXTURE_OTB):
        meta, rows = parse_game_to_decision_rows(pgn_text, source="otb", profile=profile, time_class_override=tc_ov)
        if meta is not None:
            games.append((meta, rows))

    # 3 valid standard games; custom-FEN game must be filtered out.
    assert len(games) == 3
    # Include a duplicate game to verify deduplication.
    games.append(games[0])
    # Also mix in online clocked games to verify nullable clock schema works seamlessly.
    l_meta, l_rows = parse_game_to_decision_rows(LICHESS_SAMPLE_PGN, source="lichess", profile=profile)
    c_meta, c_rows = parse_game_to_decision_rows(CHESSCOM_DECIMAL_PGN, source="chesscom", profile=profile)
    assert l_meta is not None and c_meta is not None
    games.extend([(l_meta, l_rows), (c_meta, c_rows)])

    manifest = build_dataset_splits(games, profile, tmp_path)
    assert manifest["total_games"] == 5
    assert manifest["duplicates_dropped"] == 1
    assert manifest["splits"]["train"]["games"] >= 1
    assert manifest["splits"]["val"]["games"] >= 1
    assert manifest["splits"]["test"]["games"] >= 1
    assert manifest["splits"]["train"]["max_timestamp_utc"] <= manifest["splits"]["val"]["min_timestamp_utc"]
    assert manifest["splits"]["val"]["max_timestamp_utc"] <= manifest["splits"]["test"]["min_timestamp_utc"]

    # Round-trip Parquet schema check.
    table = pq.read_table(manifest["files"]["all"])
    assert table.schema.equals(DECISION_SCHEMA)
    assert table.num_rows == manifest["total_rows"]
