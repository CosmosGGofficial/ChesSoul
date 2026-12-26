"""Locked evaluation and training harness for ChesSoul.

Runs 6 models on identical chronological train/val/test splits:
  1. base_prior              — Frozen base prior (zero-shot)
  2. temp_scaled_prior       — Scalar temperature calibration baseline
  3. linear_tactical_fusion  — Linear residual (prior + beta * delta_eval)
  4. chessoul_no_clock       — Clock-blind ChesSoul ablation
  5. chessoul_no_kl          — Unregularized ChesSoul (lambda_kl = 0)
  6. chessoul_full           — Full clock-gated, sharpness-KL-preserved ChesSoul

Outputs ``final_info.json``, v2.0 ``chessoul_best.pt``, and ``test_predictions.npz``.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.features import (
    CAND_FEAT_DIM,
    CAND_FEAT_NAMES,
    CTX_FEAT_DIM,
    CTX_FEAT_NAMES,
    StockfishAnnotator,
    featurize_parquet,
    find_stockfish_binary,
    load_npz_dataset,
)
from src.metrics import evaluate_predictions, run_counterfactual_clock_probe
from src.player_profile import load_player_profile
from src.priors import HeuristicPrior
from src.reranker import (
    ChesSoulLoss,
    LinearTacticalFusion,
    RerankerConfig,
    StylePreservingTacticalReranker,
    TemperatureScaler,
)
from src.synthetic import generate_synthetic_dataset

MODEL_ORDER = (
    "base_prior",
    "temp_scaled_prior",
    "linear_tactical_fusion",
    "chessoul_no_clock",
    "chessoul_no_kl",
    "chessoul_full",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def _to_tensors(data: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in data.items():
        if v.dtype.kind in ("U", "S", "O"):
            continue  # Skip string metadata arrays such as cand_moves.
        if v.dtype in (np.int64, np.int32):
            out[k] = torch.as_tensor(v, dtype=torch.long, device=device)
        else:
            out[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
    return out


def _slice_batch(tensors: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in tensors.items()}


@torch.no_grad()
def _predict_all(model: nn.Module, tensors: dict[str, torch.Tensor], batch_size: int = 512) -> dict[str, np.ndarray]:
    model.eval()
    n = tensors["target_idx"].shape[0]
    chunks: dict[str, list[np.ndarray]] = {}
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out = model(
            tensors["cand_features"][start:end],
            tensors["context_features"][start:end],
            tensors["prior_logits"][start:end],
            tensors["tail_logsumexp"][start:end],
            tensors["cand_mask"][start:end],
            tensors["player_id"][start:end],
        )
        for k, v in out.items():
            chunks.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(vs, axis=0) for k, vs in chunks.items()}


@torch.no_grad()
def _eval_loss_chunked(
    model: nn.Module,
    criterion: ChesSoulLoss,
    val_t: dict[str, torch.Tensor],
    batch_size: int = 512,
) -> tuple[float, float, float]:
    model.eval()
    n = val_t["target_idx"].shape[0]
    tot_loss = tot_nll = tot_time = 0.0
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        idx = torch.arange(start, end, device=val_t["target_idx"].device)
        batch = _slice_batch(val_t, idx)
        out = model(
            batch["cand_features"],
            batch["context_features"],
            batch["prior_logits"],
            batch["tail_logsumexp"],
            batch["cand_mask"],
            batch["player_id"],
        )
        losses = criterion(out, batch)
        w = float(end - start)
        tot_loss += float(losses["total"].item()) * w
        tot_nll += float(losses["move_nll"].item()) * w
        tot_time += float(losses["time_loss"].item()) * w
    denom = max(1.0, float(n))
    return tot_loss / denom, tot_nll / denom, tot_time / denom


def _train_model(
    model: nn.Module,
    criterion: ChesSoulLoss,
    train_t: dict[str, torch.Tensor],
    val_t: dict[str, torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    seed: int,
    early_stop_patience: int = 6,
) -> tuple[nn.Module, list[dict[str, float]], float]:
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    n_train = train_t["target_idx"].shape[0]

    # Epoch-0 validation baseline guarantees zero-init / base prior is always eligible!
    v0_total, v0_nll, v0_time = _eval_loss_chunked(model, criterion, val_t)
    best_val_loss = v0_total
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[dict[str, float]] = [
        {
            "epoch": 0.0,
            "train_loss": v0_total,
            "train_move_nll": v0_nll,
            "train_time_loss": v0_time,
            "val_loss": v0_total,
            "val_move_nll": v0_nll,
            "val_time_loss": v0_time,
        }
    ]

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=train_t["target_idx"].device)
        tr_total = tr_nll = tr_time = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = _slice_batch(train_t, idx)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                batch["cand_features"],
                batch["context_features"],
                batch["prior_logits"],
                batch["tail_logsumexp"],
                batch["cand_mask"],
                batch["player_id"],
            )
            losses = criterion(out, batch)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_total += float(losses["total"].item())
            tr_nll += float(losses["move_nll"].item())
            tr_time += float(losses["time_loss"].item())
            steps += 1

        scheduler.step()
        v_total, v_nll, v_time = _eval_loss_chunked(model, criterion, val_t)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": tr_total / max(1, steps),
                "train_move_nll": tr_nll / max(1, steps),
                "train_time_loss": tr_time / max(1, steps),
                "val_loss": v_total,
                "val_move_nll": v_nll,
                "val_time_loss": v_time,
            }
        )
        if v_total < best_val_loss - 1e-6:
            best_val_loss = v_total
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if early_stop_patience > 0 and stale_epochs >= early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_val_loss


def _compute_feature_stats(train_data: dict[str, np.ndarray]) -> dict[str, Any]:
    cf = np.asarray(train_data["cand_features"], dtype=np.float64)
    cm = np.asarray(train_data["cand_mask"], dtype=np.float64) > 0.5
    xf = np.asarray(train_data["context_features"], dtype=np.float64)
    valid_cf = cf[cm] if np.any(cm) else cf.reshape(-1, cf.shape[-1])
    return {
        "cand_names": list(CAND_FEAT_NAMES),
        "ctx_names": list(CTX_FEAT_NAMES),
        "cand_mean": np.mean(valid_cf, axis=0).tolist(),
        "cand_std": np.maximum(np.std(valid_cf, axis=0), 1e-6).tolist(),
        "ctx_mean": np.mean(xf, axis=0).tolist(),
        "ctx_std": np.maximum(np.std(xf, axis=0), 1e-6).tolist(),
        "n_train_rows": int(xf.shape[0]),
    }


def _load_config(config_path: str | Path | None) -> dict[str, Any]:
    default_cfg = {
        "top_k": 16,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 2,
        "style_dim": 32,
        "dropout": 0.1,
        "max_logit_delta": 6.0,
        "lambda_kl": 0.15,
        "lambda_time": 0.5,
        "lambda_delta": 1e-3,
        "lr": 3e-3,
        "weight_decay": 1e-4,
        "batch_size": 128,
        "epochs": 25,
        "seed": 42,
        "bootstrap_replicates": 200,
    }
    if config_path is not None and Path(config_path).exists():
        loaded = json.loads(Path(config_path).read_text(encoding="utf-8"))
        default_cfg.update(loaded)
    return default_cfg


def _load_splits(
    args: argparse.Namespace, cfg: dict[str, Any]
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    top_k = int(cfg["top_k"])
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.mode == "dry-run":
        splits = generate_synthetic_dataset(
            n_games=args.n_games,
            plies_per_game=args.plies_per_game,
            top_k=top_k,
            seed=int(cfg["seed"]),
        )
        meta = {
            "mode": "dry-run",
            "data_source": "synthetic_super_gm",
            "prior_name": "synthetic_population_prior",
            "stockfish_used": True,
            "git_sha": _git_sha(),
            "trained_at_utc": now_iso,
        }
        prior_cfg = {"backend": "synthetic", "repo": None, "search": 0, "top_k": top_k}
        sf_cfg = {"enabled": True, "depth": None, "time_limit": None, "nodes": None}
        return splits, meta, prior_cfg, sf_cfg

    if args.mode == "sample":
        data_dir = Path(args.data_dir)
        prior = HeuristicPrior()
        annotator: StockfishAnnotator | None = None
        sf_bin = find_stockfish_binary()
        if sf_bin and not args.no_stockfish:
            annotator = StockfishAnnotator(sf_bin, depth=args.depth, time_limit=0.02, threads=1)
        splits = {}
        try:
            for sp in ("train", "val", "test"):
                pq_path = data_dir / f"{args.player_id}_{sp}.parquet"
                splits[sp] = featurize_parquet(
                    pq_path,
                    prior,
                    annotator,
                    top_k=top_k,
                    max_rows=args.max_rows,
                )
        finally:
            if annotator is not None:
                annotator.close()
        meta = {
            "mode": "sample",
            "data_source": str(data_dir),
            "player_id": args.player_id,
            "prior_name": prior.name,
            "stockfish_used": annotator is not None,
            "git_sha": _git_sha(),
            "trained_at_utc": now_iso,
        }
        prior_cfg = {"backend": "heuristic", "repo": None, "search": 0, "top_k": top_k}
        sf_cfg = {
            "enabled": annotator is not None,
            "depth": int(args.depth) if annotator is not None else None,
            "time_limit": 0.02 if annotator is not None else None,
            "nodes": None,
        }
        return splits, meta, prior_cfg, sf_cfg

    # mode == "full": load precomputed NPZ caches produced by src/features.py
    feat_dir = Path(args.features_dir or args.data_dir)
    splits = {}
    for sp in ("train", "val", "test"):
        npz_path = feat_dir / f"{args.player_id}_{sp}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Expected precomputed feature shard not found: {npz_path}. "
                "Run `python -m src.features` first."
            )
        splits[sp] = load_npz_dataset(npz_path)

    fm_path = feat_dir / "feature_manifest.json"
    if fm_path.is_file():
        fm = json.loads(fm_path.read_text(encoding="utf-8"))
        prior_name = str(fm.get("prior_name", "unknown"))
        prior_repo = fm.get("prior_repo")
        allie_search = int(fm.get("allie_search", 0))
        fm_top_k = int(fm.get("top_k", splits["train"]["cand_features"].shape[1]))
        sf_enabled = bool(fm.get("stockfish_enabled", False))
        prior_cfg = {
            "backend": "allie22" if "allie" in prior_name.lower() else prior_name,
            "repo": prior_repo,
            "search": allie_search,
            "top_k": fm_top_k,
        }
        sf_cfg = {
            "enabled": sf_enabled,
            "depth": fm.get("stockfish_depth"),
            "time_limit": fm.get("stockfish_time_limit"),
            "nodes": fm.get("stockfish_nodes"),
        }
    else:
        has_eng = bool(np.any(splits["train"]["cand_features"][:, :, 6] > 0.5))
        prior_name = "unknown"
        prior_cfg = {
            "backend": "unknown",
            "repo": None,
            "search": 0,
            "top_k": int(splits["train"]["cand_features"].shape[1]),
        }
        sf_cfg = {"enabled": has_eng, "depth": None, "time_limit": None, "nodes": None}

    meta = {
        "mode": "full",
        "data_source": str(feat_dir),
        "player_id": args.player_id,
        "prior_name": prior_name,
        "stockfish_used": bool(sf_cfg["enabled"]),
        "git_sha": _git_sha(),
        "trained_at_utc": now_iso,
    }
    return splits, meta, prior_cfg, sf_cfg


def _print_summary(final_info: dict[str, Any]) -> None:
    print("\n=== ChesSoul Locked Evaluation Summary ===")
    header = (
        f"{'Model':<24} {'NLL':>7} {'Top1':>7} {'Top3':>7} "
        f"{'CPLGap':>8} {'Q-KL':>7} {'T-MAE(s)':>9} {'T-Spear':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in MODEL_ORDER:
        m = final_info["models"][name]["test_metrics"]
        print(
            f"{name:<24} {m['cross_entropy_nats']:>7.4f} {m['top1_acc']:>6.2%} {m['top3_acc']:>6.2%} "
            f"{m['cpl_gap']:>+8.2f} {m['quiet_kl_from_prior']:>7.4f} "
            f"{m['think_time_mae_sec']:>9.3f} {m['think_time_spearman_rho']:>8.3f}"
        )
    probe = final_info.get("counterfactual_clock_probe", {})
    if probe:
        print(
            f"\nCounterfactual clock probe (chessoul_full): "
            f"CPL shift (crit - comf) = {probe['expected_cpl_shift']:+.2f} cp | "
            f"Think shift (comf - crit) = {probe['predicted_think_time_shift_sec']:+.2f} s"
        )


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = _load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.bootstrap_replicates is not None:
        cfg["bootstrap_replicates"] = int(args.bootstrap_replicates)
    if getattr(args, "lambda_kl", None) is not None:
        cfg["lambda_kl"] = float(args.lambda_kl)
    if getattr(args, "lambda_time", None) is not None:
        cfg["lambda_time"] = float(args.lambda_time)
    if getattr(args, "lr", None) is not None:
        cfg["lr"] = float(args.lr)

    torch_threads = getattr(args, "torch_threads", 2)
    if torch_threads is not None and int(torch_threads) > 0:
        torch.set_num_threads(int(torch_threads))

    set_seed(int(cfg["seed"]))
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits, data_meta, prior_cfg, sf_cfg = _load_splits(args, cfg)
    train_t = _to_tensors(splits["train"], device)
    val_t = _to_tensors(splits["val"], device)
    test_t = _to_tensors(splits["test"], device)

    has_engine = bool(np.any(splits["train"]["cand_features"][:, :, 6] > 0.5))
    top_k = int(splits["train"]["cand_features"].shape[1])
    max_pid = int(
        max(
            splits["train"]["player_id"].max(),
            splits["val"]["player_id"].max(),
            splits["test"]["player_id"].max(),
        )
    )
    num_players = max(8, max_pid + 2)
    patience = int(getattr(args, "early_stop_patience", 6))

    base_rcfg = RerankerConfig(
        top_k=top_k,
        cand_dim=CAND_FEAT_DIM,
        ctx_dim=CTX_FEAT_DIM,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        style_dim=int(cfg["style_dim"]),
        num_players=num_players,
        dropout=float(cfg["dropout"]),
        max_logit_delta=float(cfg["max_logit_delta"]),
        use_clock_features=True,
        use_engine_features=has_engine,
    )

    models_info: dict[str, Any] = {}
    training_curves: dict[str, list[dict[str, float]]] = {}
    saved_preds: dict[str, np.ndarray] = {
        "target_idx": splits["test"]["target_idx"],
        "target_cpl": splits["test"]["target_cpl"],
        "think_time_sec": splits["test"]["think_time_sec"],
        "has_clock": splits["test"]["has_clock"],
        "bucket_id": splits["test"]["bucket_id"],
        "clock_fraction": splits["test"]["clock_fraction"],
        "sharpness": splits["test"]["sharpness"],
    }

    full_model: StylePreservingTacticalReranker | None = None
    no_clock_model: StylePreservingTacticalReranker | None = None

    for name in MODEL_ORDER:
        print(f"[experiment] Running {name} on {device}...")
        if name == "base_prior":
            model: nn.Module = StylePreservingTacticalReranker(base_rcfg).to(device)
            history: list[dict[str, float]] = []
            best_val = float("nan")
        elif name == "temp_scaled_prior":
            model = TemperatureScaler().to(device)
            crit = ChesSoulLoss(lambda_kl=0.0, lambda_time=0.0, lambda_delta=0.0)
            model, history, best_val = _train_model(
                model, crit, train_t, val_t,
                lr=0.05, weight_decay=0.0, batch_size=int(cfg["batch_size"]),
                epochs=max(10, int(cfg["epochs"])), seed=int(cfg["seed"]),
                early_stop_patience=patience,
            )
        elif name == "linear_tactical_fusion":
            model = LinearTacticalFusion().to(device)
            crit = ChesSoulLoss(lambda_kl=0.0, lambda_time=0.0, lambda_delta=1e-4)
            model, history, best_val = _train_model(
                model, crit, train_t, val_t,
                lr=0.05, weight_decay=0.0, batch_size=int(cfg["batch_size"]),
                epochs=max(10, int(cfg["epochs"])), seed=int(cfg["seed"]),
                early_stop_patience=patience,
            )
        elif name == "chessoul_no_clock":
            rcfg = copy.deepcopy(base_rcfg)
            rcfg.use_clock_features = False
            model = StylePreservingTacticalReranker(rcfg).to(device)
            crit = ChesSoulLoss(
                lambda_kl=float(cfg["lambda_kl"]),
                lambda_time=float(cfg["lambda_time"]),
                lambda_delta=float(cfg["lambda_delta"]),
            )
            model, history, best_val = _train_model(
                model, crit, train_t, val_t,
                lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                batch_size=int(cfg["batch_size"]), epochs=int(cfg["epochs"]),
                seed=int(cfg["seed"]), early_stop_patience=patience,
            )
            no_clock_model = model
        elif name == "chessoul_no_kl":
            model = StylePreservingTacticalReranker(copy.deepcopy(base_rcfg)).to(device)
            crit = ChesSoulLoss(
                lambda_kl=0.0,
                lambda_time=float(cfg["lambda_time"]),
                lambda_delta=float(cfg["lambda_delta"]),
            )
            model, history, best_val = _train_model(
                model, crit, train_t, val_t,
                lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                batch_size=int(cfg["batch_size"]), epochs=int(cfg["epochs"]),
                seed=int(cfg["seed"]), early_stop_patience=patience,
            )
        else:  # chessoul_full
            model = StylePreservingTacticalReranker(copy.deepcopy(base_rcfg)).to(device)
            crit = ChesSoulLoss(
                lambda_kl=float(cfg["lambda_kl"]),
                lambda_time=float(cfg["lambda_time"]),
                lambda_delta=float(cfg["lambda_delta"]),
            )
            model, history, best_val = _train_model(
                model, crit, train_t, val_t,
                lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                batch_size=int(cfg["batch_size"]), epochs=int(cfg["epochs"]),
                seed=int(cfg["seed"]), early_stop_patience=patience,
            )
            full_model = model

        val_preds = _predict_all(model, val_t)
        test_preds = _predict_all(model, test_t)
        val_metrics = evaluate_predictions(
            val_preds, splits["val"],
            bootstrap_replicates=int(cfg["bootstrap_replicates"]), seed=int(cfg["seed"]),
        )
        test_metrics = evaluate_predictions(
            test_preds, splits["test"],
            bootstrap_replicates=int(cfg["bootstrap_replicates"]), seed=int(cfg["seed"]),
        )
        n_params = sum(p.numel() for p in model.parameters())
        models_info[name] = {
            "num_params": int(n_params),
            "best_val_loss": None if np.isnan(best_val) else float(best_val),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        if history:
            training_curves[name] = history

        saved_preds[f"{name}_time_mu"] = test_preds["time_mu"]
        saved_preds[f"{name}_time_log_sigma"] = test_preds["time_log_sigma"]
        saved_preds[f"{name}_gate"] = test_preds["gate"]

    assert full_model is not None and no_clock_model is not None
    probe_full = run_counterfactual_clock_probe(full_model, splits["test"], device=device)
    probe_no_clk = run_counterfactual_clock_probe(no_clock_model, splits["test"], device=device)

    profile_path = getattr(args, "profile", None)
    if profile_path and Path(profile_path).is_file():
        prof_dict = load_player_profile(profile_path).to_dict()
        prof_dict.setdefault("default_elo", 3200)
    else:
        prof_dict = {
            "player_id": args.player_id,
            "display_name": args.player_id.replace("_", " ").title(),
            "default_elo": 3200,
        }

    full_m = models_info["chessoul_full"]["test_metrics"]
    base_m = models_info["base_prior"]["test_metrics"]
    primary_summary = {
        "means": {
            "chessoul_ce": full_m["cross_entropy_nats"],
            "base_ce": base_m["cross_entropy_nats"],
            "ce_gain_vs_base": base_m["cross_entropy_nats"] - full_m["cross_entropy_nats"],
            "chessoul_top1": full_m["top1_acc"],
            "base_top1": base_m["top1_acc"],
            "chessoul_think_mae_sec": full_m["think_time_mae_sec"],
            "base_think_mae_sec": base_m["think_time_mae_sec"],
            "chessoul_quiet_kl": full_m["quiet_kl_from_prior"],
            "chessoul_time_trouble_cpl_error": full_m["time_trouble_cpl_error"],
            "chessoul_val_ce": models_info["chessoul_full"]["val_metrics"]["cross_entropy_nats"],
            "base_val_ce": models_info["base_prior"]["val_metrics"]["cross_entropy_nats"],
        }
    }
    split_sizes = {sp: int(len(splits[sp]["target_idx"])) for sp in ("train", "val", "test")}

    ckpt_path = out_dir / "chessoul_best.pt"
    torch.save(
        {
            "schema_version": "2.0",
            "config": base_rcfg.to_dict(),
            "state_dict": full_model.state_dict(),
            "metadata": data_meta,
            "player_profile": prof_dict,
            "prior_config": prior_cfg,
            "stockfish_config": sf_cfg,
            "feature_stats": _compute_feature_stats(splits["train"]),
            "eval_summary": {
                "primary_summary": primary_summary,
                "counterfactual_clock_probe": probe_full,
                "split_sizes": split_sizes,
            },
        },
        ckpt_path,
    )
    preds_path = out_dir / "test_predictions.npz"
    np.savez_compressed(preds_path, **saved_preds)

    final_info = {
        "schema_version": "2.0",
        "experiment": "chessoul_locked_eval",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "device": str(device),
        "metadata": data_meta,
        "config": cfg,
        "model_config": base_rcfg.to_dict(),
        "prior_config": prior_cfg,
        "stockfish_config": sf_cfg,
        "split_sizes": split_sizes,
        "primary_summary": primary_summary,
        "models": models_info,
        "counterfactual_clock_probe": probe_full,
        "counterfactual_clock_probe_no_clock": probe_no_clk,
        "training_curves": training_curves,
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "test_predictions": str(preds_path),
        },
    }

    info_path = out_dir / "final_info.json"
    info_path.write_text(json.dumps(final_info, indent=2) + "\n", encoding="utf-8")
    _print_summary(final_info)
    print(f"\n[experiment] Wrote {info_path} in {final_info['elapsed_sec']:.2f}s")
    return final_info


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ChesSoul locked evaluation and training harness")
    p.add_argument("--mode", choices=["dry-run", "sample", "full"], default="dry-run")
    p.add_argument("--config", type=str, default="configs/default_experiment.json")
    p.add_argument("--profile", type=str, default=None, help="Optional player profile JSON for v2.0 checkpoint")
    p.add_argument("--data-dir", type=str, default="data/smoke_magnus")
    p.add_argument("--features-dir", type=str, default=None)
    p.add_argument("--player-id", type=str, default="magnus_carlsen")
    p.add_argument("--out-dir", type=str, default="results/dry_run")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--torch-threads", type=int, default=2, help="PyTorch CPU intra-op threads")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--early-stop-patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--lambda-kl", type=float, default=None)
    p.add_argument("--lambda-time", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--bootstrap-replicates", type=int, default=None)
    p.add_argument("--n-games", type=int, default=140, help="Synthetic games for dry-run")
    p.add_argument("--plies-per-game", type=int, default=24, help="Target plies/game for dry-run")
    p.add_argument("--max-rows", type=int, default=250, help="Max rows per split in sample mode")
    p.add_argument("--depth", type=int, default=8, help="Stockfish depth in sample mode")
    p.add_argument("--no-stockfish", action="store_true", help="Disable Stockfish in sample mode")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
