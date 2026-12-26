"""Tier 1 Feature Coverage — F3: Real-Scale Chronological Magnus Carlsen Dataset."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tests.e2e.helpers.guards import require_artifact, require_module

pytestmark = [pytest.mark.tier1, pytest.mark.f3]


def _resolve_manifest(magnus_data_dir: Path, magnus_artifacts_dir: Path) -> Path:
    cand1 = magnus_data_dir / "magnus_carlsen_manifest.json"
    if cand1.is_file():
        return cand1
    return require_artifact(
        magnus_artifacts_dir / "dataset_manifest.json",
        feature="F3",
        milestone="M2",
        hint="Collect real Magnus Carlsen dataset into data/processed/magnus_carlsen/ in M2.",
    )


def test_magnus_dataset_manifest_and_scale_gates(magnus_data_dir: Path, magnus_artifacts_dir: Path) -> None:
    """T1-F3-01: Real Magnus dataset meets >=300 games, >=10,000 rows, >=98% clock coverage, >=250 Chess.com."""
    manifest_path = _resolve_manifest(magnus_data_dir, magnus_artifacts_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["player_id"] == "magnus_carlsen"
    assert int(manifest["total_games"]) >= 300, f"Dataset too small: {manifest['total_games']} < 300 games"
    assert int(manifest["total_rows"]) >= 10_000, f"Dataset too small: {manifest['total_rows']} < 10,000 decisions"
    assert float(manifest["clock_coverage"]) >= 0.98, f"Clock coverage {manifest['clock_coverage']:.4f} < 0.98"
    sources = manifest.get("sources") or {}
    assert int(sources.get("chesscom", 0)) >= 250, f"Expected >=250 Chess.com games, got sources={sources}"


def test_magnus_parquet_schema_and_split_row_consistency(magnus_data_dir: Path) -> None:
    """T1-F3-02: All 4 Magnus Parquets conform to DECISION_SCHEMA with exact split row sums & ply >= 2."""
    dp = require_module("src.dataset_prep", feature="F3", milestone="M2")
    manifest_path = require_artifact(
        magnus_data_dir / "magnus_carlsen_manifest.json",
        feature="F3",
        milestone="M2",
        hint="Run M2 Magnus dataset collection into data/processed/magnus_carlsen/.",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    tables = {}
    for split in ("all", "train", "val", "test"):
        pq_path = require_artifact(
            magnus_data_dir / f"magnus_carlsen_{split}.parquet",
            feature="F3",
            milestone="M2",
        )
        tbl = pq.read_table(pq_path)
        assert tbl.schema.equals(dp.DECISION_SCHEMA), f"Schema mismatch in {pq_path.name}"
        tables[split] = tbl

    assert tables["train"].num_rows + tables["val"].num_rows + tables["test"].num_rows == tables["all"].num_rows
    assert tables["all"].num_rows == int(manifest["total_rows"])

    df_all = tables["all"].to_pandas()
    assert (df_all["ply"] >= 2).all(), "Found decision rows with ply < 2"
    assert df_all["fen"].notna().all() and df_all["move_uci"].notna().all() and df_all["game_id"].notna().all()


def test_magnus_chronological_split_zero_leakage(magnus_data_dir: Path) -> None:
    """T1-F3-03: Zero game_id overlap across splits, monotone UTC timestamps, ~70/15/15 split ratios."""
    dfs = {}
    for split in ("train", "val", "test"):
        pq_path = require_artifact(
            magnus_data_dir / f"magnus_carlsen_{split}.parquet",
            feature="F3",
            milestone="M2",
        )
        dfs[split] = pq.read_table(pq_path, columns=["game_id", "timestamp_utc"]).to_pandas()

    g_tr = set(dfs["train"]["game_id"])
    g_va = set(dfs["val"]["game_id"])
    g_te = set(dfs["test"]["game_id"])
    assert g_tr.isdisjoint(g_va), f"Train/Val game leakage: {len(g_tr & g_va)} shared games"
    assert g_tr.isdisjoint(g_te), f"Train/Test game leakage: {len(g_tr & g_te)} shared games"
    assert g_va.isdisjoint(g_te), f"Val/Test game leakage: {len(g_va & g_te)} shared games"

    max_tr = int(dfs["train"]["timestamp_utc"].max())
    min_va = int(dfs["val"]["timestamp_utc"].min())
    max_va = int(dfs["val"]["timestamp_utc"].max())
    min_te = int(dfs["test"]["timestamp_utc"].min())
    assert max_tr <= min_va <= max_va <= min_te, (
        f"Chronological ordering violated: train_max={max_tr}, val=[{min_va},{max_va}], test_min={min_te}"
    )

    total_g = len(g_tr) + len(g_va) + len(g_te)
    assert 0.60 <= len(g_tr) / total_g <= 0.80
    assert 0.10 <= len(g_va) / total_g <= 0.20
    assert 0.10 <= len(g_te) / total_g <= 0.20


def test_magnus_clock_buckets_and_critical_test_support(magnus_data_dir: Path) -> None:
    """T1-F3-04: Test split has >=60 critical-clock decisions, all 4 buckets populated, valid clock ranges."""
    pq_path = require_artifact(
        magnus_data_dir / "magnus_carlsen_test.parquet",
        feature="F3",
        milestone="M2",
    )
    df = pq.read_table(
        pq_path,
        columns=["has_clock", "time_pressure_bucket", "clock_fraction", "think_time_sec"],
    ).to_pandas()

    counts = df["time_pressure_bucket"].value_counts().to_dict()
    for b in ("comfortable", "moderate", "pressured", "critical"):
        assert counts.get(b, 0) > 0, f"Test split missing clock bucket {b!r}: {counts}"
    assert counts.get("critical", 0) >= 60, (
        f"Test split has only {counts.get('critical', 0)} critical-clock rows (need >=60)"
    )

    clocked = df[df["has_clock"] == True]  # noqa: E712
    assert (clocked["think_time_sec"] >= 0.0).all()
    assert ((clocked["clock_fraction"] >= 0.0) & (clocked["clock_fraction"] <= 1.5)).all()

    unclocked = df[df["has_clock"] == False]  # noqa: E712
    if len(unclocked) > 0:
        assert (unclocked["time_pressure_bucket"] == "unknown").all(), (
            "Unclocked rows leaked outside 'unknown' bucket!"
        )


def test_magnus_time_class_diversity_and_legal_moves_sample(magnus_data_dir: Path) -> None:
    """T1-F3-05: >=2 time classes present; 100 sampled rows replay prefix_uci->fen and play legal moves."""
    pq_path = require_artifact(
        magnus_data_dir / "magnus_carlsen_all.parquet",
        feature="F3",
        milestone="M2",
    )
    df = pq.read_table(
        pq_path,
        columns=["time_class", "prefix_uci", "fen", "move_uci"],
    ).to_pandas()

    time_classes = set(df["time_class"].dropna().unique())
    assert len(time_classes) >= 2, f"Expected >=2 time classes for diversity, found {time_classes}"

    step = max(1, len(df) // 100)
    sample = df.iloc[::step].head(100)
    for idx, row in sample.iterrows():
        board = chess.Board()
        for u in str(row["prefix_uci"] or "").split():
            mv = chess.Move.from_uci(u)
            assert mv in board.legal_moves, f"Illegal prefix move {u} on row {idx}"
            board.push(mv)
        expected_board = chess.Board(str(row["fen"]))
        assert board.board_fen() == expected_board.board_fen() and board.turn == expected_board.turn, (
            f"prefix_uci did not replay to row fen at row {idx}"
        )
        played = chess.Move.from_uci(str(row["move_uci"]))
        assert played in expected_board.legal_moves, f"Illegal move_uci {played} on row {idx}"
