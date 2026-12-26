#!/usr/bin/env python3
"""Reproducible end-to-end Magnus Carlsen ChesSoul PoC pipeline.

Steps:
  1. Fetch ~350–450 real games across blitz, bullet, and rapid from Chess.com
     (`MagnusCarlsen`) and Lichess (`DrNykterstein`, merging existing Parquet
     games if present), deduplicate, and write strict chronological 70/15/15
     Parquet splits to `data/processed/magnus_carlsen/`.
  2. Run a 200-position canary throughput check with real Allie 2.2 (Rust
     `allie-fast`, threads=1, spin=0.0) + Stockfish 16 MultiPV, then featurize
     all 3 splits in parallel (4 game-sharded workers) into
     `data/processed/magnus_carlsen/features/`.
  3. Train and evaluate all 6 locked models (`experiment.py --mode full`) and
     generate 4 diagnostic PNG plots (`plot.py`) in `results/magnus_allie22/`.
  4. Package the compact (<2 MB) portable PoC bundle at
     `artifacts/magnus_carlsen_v1/` with a generated model card `README.md`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_prep import run_dataset_prep
from src.player_profile import load_player_profile


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _write_bundle_readme(bundle_dir: Path, info: dict, ds_manifest: dict) -> None:
    lines = [
        "# ChesSoul — Magnus Carlsen PoC Bundle (`magnus_carlsen_v1`)",
        "",
        f"- **Prior backbone:** `{info['metadata'].get('prior_name')}` (`{info.get('prior_config', {}).get('repo')}`)",
        f"- **Tactical engine:** Stockfish 16 MultiPV (`depth={info.get('stockfish_config', {}).get('depth')}`, `time_limit={info.get('stockfish_config', {}).get('time_limit')}s`)",
        f"- **Dataset:** {ds_manifest['total_games']} unique games / {ds_manifest['total_rows']} decisions (clock coverage {ds_manifest['clock_coverage']:.1%})",
        f"- **Sources:** `{ds_manifest['sources']}` | **Time classes:** `{ds_manifest['time_classes']}`",
        f"- **Chronological splits (rows):** train `{info['split_sizes']['train']}`, val `{info['split_sizes']['val']}`, test `{info['split_sizes']['test']}`",
        "",
        "## Held-Out Chronological Test Metrics",
        "",
        "| Model | Params | NLL (nats) | Top-1 | Top-3 | CPL Gap | Quiet KL | Think MAE (s) | Think Spearman |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, payload in info["models"].items():
        m = payload["test_metrics"]
        lines.append(
            f"| `{name}` | {payload['num_params']:,} | {m['cross_entropy_nats']:.4f} | "
            f"{100.0 * m['top1_acc']:.2f}% | {100.0 * m['top3_acc']:.2f}% | "
            f"{m['cpl_gap']:+.2f} | {m['quiet_kl_from_prior']:.4f} | "
            f"{m['think_time_mae_sec']:.3f} | {m['think_time_spearman_rho']:.3f} |"
        )
    probe = info.get("counterfactual_clock_probe", {})
    if probe:
        lines.extend(
            [
                "",
                "## Counterfactual Clock Probe (`chessoul_full`)",
                "",
                f"- **Expected CPL shift (critical 3% − comfortable 80%):** `{probe['expected_cpl_shift']:+.2f} cp`",
                f"- **Predicted think-time shift (comfortable − critical):** `{probe['predicted_think_time_shift_sec']:+.2f} s`",
            ]
        )
    lines.extend(
        [
            "",
            "## Files",
            "- `chessoul_best.pt`: Schema v2.0 PyTorch checkpoint (`StylePreservingTacticalReranker`)",
            "- `final_info.json`: Locked 6-model evaluation metrics & 95% game-clustered bootstrap CIs",
            "- `dataset_manifest.json` & `feature_manifest.json`: Provenance & split manifests",
            "- `figures/*.png`: 4 diagnostic plots",
            "",
        ]
    )
    (bundle_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build, featurize, train, and bundle Magnus Carlsen PoC")
    parser.add_argument("--profile", type=str, default="configs/players/magnus_carlsen.json")
    parser.add_argument("--data-dir", type=str, default="data/processed/magnus_carlsen")
    parser.add_argument("--out-dir", type=str, default="results/magnus_allie22")
    parser.add_argument("--bundle-dir", type=str, default="artifacts/magnus_carlsen_v1")
    parser.add_argument("--max-chesscom", type=int, default=360)
    parser.add_argument("--max-lichess", type=int, default=60)
    parser.add_argument("--merge-parquet", nargs="*", default=["data/smoke_magnus/magnus_carlsen_all.parquet"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--time-limit", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--lambda-kl", type=float, default=0.15)
    parser.add_argument("--lambda-time", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-canary", action="store_true")
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--canary-rows", type=int, default=200)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    data_dir = Path(args.data_dir)
    feat_dir = data_dir / "features"
    out_dir = Path(args.out_dir)
    bundle_dir = Path(args.bundle_dir)
    profile = load_player_profile(args.profile)

    # Ensure we only merge existing Parquet files that belong to the target player and have no OTB fixtures
    # from tests/fixtures (filter by keeping only online games from smoke_magnus if present).
    merge_paths: list[Path] = []
    for mp_str in args.merge_parquet or []:
        mp = Path(mp_str)
        if not mp.exists():
            continue
        if "smoke_magnus" in mp_str:
            # Keep only real online games (exclude the 3 synthetic test-fixture OTB games).
            filtered_tmp = data_dir / "_smoke_online_seed.parquet"
            filtered_tmp.parent.mkdir(parents=True, exist_ok=True)
            tbl = pq.read_table(mp)
            df = tbl.to_pandas()
            df = df[df["source"].isin(["lichess", "chesscom"])].reset_index(drop=True)
            if not df.empty:
                import pyarrow as pa
                pq.write_table(pa.Table.from_pandas(df, schema=tbl.schema, preserve_index=False), filtered_tmp)
                merge_paths.append(filtered_tmp)
                print(f"[poc] Extracted {df['game_id'].nunique()} real online seed games from {mp}")
        else:
            merge_paths.append(mp)

    # Step 1: Data collection
    manifest_path = data_dir / f"{profile.player_id}_manifest.json"
    if args.skip_fetch and manifest_path.exists():
        ds_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[poc] Reusing dataset ({ds_manifest['total_games']} games, {ds_manifest['total_rows']} rows)")
    else:
        ds_manifest = run_dataset_prep(
            profile,
            out_dir=data_dir,
            max_lichess=args.max_lichess,
            max_chesscom=args.max_chesscom,
            skip_missing_otb=True,
            merge_parquet_paths=merge_paths,
        )

    # Check critical clock coverage in test split.
    test_df = pq.read_table(data_dir / f"{profile.player_id}_test.parquet", columns=["time_pressure_bucket"]).to_pandas()
    crit_count = int((test_df["time_pressure_bucket"] == "critical").sum())
    print(f"[poc] Test split critical-clock count: {crit_count}")

    # Step 2a: 200-position canary check
    if not args.skip_canary and not args.skip_features:
        canary_dir = data_dir / "_canary"
        t_c = time.perf_counter()
        subprocess.run(
            [
                sys.executable, "-m", "src.features",
                "--data-dir", str(data_dir),
                "--player-id", profile.player_id,
                "--out-dir", str(canary_dir),
                "--prior", "allie22",
                "--allie-search", "0",
                "--depth", str(args.depth),
                "--time-limit", str(args.time_limit),
                "--workers", str(args.workers),
                "--top-k", str(args.top_k),
                "--max-rows", str(args.canary_rows),
            ],
            check=True,
        )
        c_sec = time.perf_counter() - t_c
        print(f"[poc] Canary ({args.canary_rows} rows/split) finished in {c_sec:.1f}s")
        shutil.rmtree(canary_dir, ignore_errors=True)

    # Step 2b: Full 4-worker resumable featurization per split (--skip-existing)
    if not args.skip_features:
        t_f = time.perf_counter()
        for split in ("val", "test", "train"):
            subprocess.run(
                [
                    sys.executable, "-m", "src.features",
                    "--data-dir", str(data_dir),
                    "--player-id", profile.player_id,
                    "--out-dir", str(feat_dir),
                    "--prior", "allie22",
                    "--allie-search", "0",
                    "--depth", str(args.depth),
                    "--time-limit", str(args.time_limit),
                    "--workers", str(args.workers),
                    "--top-k", str(args.top_k),
                    "--splits", split,
                    "--skip-existing",
                ],
                check=True,
            )
        print(f"[poc] Full featurization completed in {time.perf_counter() - t_f:.1f}s")

    # Step 3: Full 6-model training + plots
    if not args.skip_train:
        subprocess.run(
            [
                sys.executable, "experiment.py",
                "--mode", "full",
                "--features-dir", str(feat_dir),
                "--player-id", profile.player_id,
                "--profile", str(args.profile),
                "--out-dir", str(out_dir),
                "--torch-threads", str(args.torch_threads),
                "--batch-size", str(args.batch_size),
                "--epochs", str(args.epochs),
                "--early-stop-patience", str(args.early_stop_patience),
                "--lambda-kl", str(args.lambda_kl),
                "--lambda-time", str(args.lambda_time),
                "--lr", str(args.lr),
                "--bootstrap-replicates", str(args.bootstrap_replicates),
            ],
            check=True,
        )
    else:
        print(f"[poc] Reusing trained results in {out_dir}")
    subprocess.run(
        [
            sys.executable, "plot.py",
            "--info", str(out_dir / "final_info.json"),
            "--preds", str(out_dir / "test_predictions.npz"),
            "--out-dir", str(out_dir / "figures"),
        ],
        check=True,
    )

    # Step 4: Package compact PoC release bundle
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_dir / "chessoul_best.pt", bundle_dir / "chessoul_best.pt")
    shutil.copy2(out_dir / "final_info.json", bundle_dir / "final_info.json")
    shutil.copy2(manifest_path, bundle_dir / "dataset_manifest.json")
    if (feat_dir / "feature_manifest.json").is_file():
        shutil.copy2(feat_dir / "feature_manifest.json", bundle_dir / "feature_manifest.json")
    for png in (out_dir / "figures").glob("*.png"):
        shutil.copy2(png, bundle_dir / "figures" / png.name)

    info = json.loads((bundle_dir / "final_info.json").read_text(encoding="utf-8"))
    _write_bundle_readme(bundle_dir, info, ds_manifest)
    size_mb = _dir_size_bytes(bundle_dir) / (1024.0 * 1024.0)
    print(f"[poc] Packaged {bundle_dir} ({size_mb:.2f} MiB) in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
