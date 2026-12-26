"""Generate publication-quality diagnostic plots from ChesSoul final_info.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import MODEL_ORDER
from src.metrics import BUCKET_NAMES

SHORT_LABELS = {
    "base_prior": "Base\nPrior",
    "temp_scaled_prior": "Temp\nScaled",
    "linear_tactical_fusion": "Linear\nFusion",
    "chessoul_no_clock": "No Clock\n(Ablation)",
    "chessoul_no_kl": "No KL\n(Ablation)",
    "chessoul_full": "ChesSoul\n(Full)",
}

COLORS = {
    "base_prior": "#6c757d",
    "temp_scaled_prior": "#8d99ae",
    "linear_tactical_fusion": "#457b9d",
    "chessoul_no_clock": "#e9c46a",
    "chessoul_no_kl": "#f4a261",
    "chessoul_full": "#2a9d8f",
}


def _plot_model_comparison(info: dict, out_path: Path) -> None:
    names = [n for n in MODEL_ORDER if n in info["models"]]
    labels = [SHORT_LABELS.get(n, n) for n in names]
    colors = [COLORS.get(n, "#457b9d") for n in names]
    ces = [info["models"][n]["test_metrics"]["cross_entropy_nats"] for n in names]
    top1 = [100.0 * info["models"][n]["test_metrics"]["top1_acc"] for n in names]
    tmae = [info["models"][n]["test_metrics"]["think_time_mae_sec"] for n in names]
    qkl = [info["models"][n]["test_metrics"]["quiet_kl_from_prior"] for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("ChesSoul Locked Evaluation — Model Comparison", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], ces, "Full-Vocab Cross-Entropy (nats) ↓", "{:.3f}"),
        (axes[0, 1], top1, "Top-1 Move Match (%) ↑", "{:.1f}%"),
        (axes[1, 0], tmae, "Think-Time MAE (s) ↓", "{:.2f}s"),
        (axes[1, 1], qkl, "Quiet-Position KL vs Prior ↓", "{:.3f}"),
    ]
    for ax, vals, title, fmt in panels:
        bars = ax.bar(labels, vals, color=colors, edgecolor="#222222", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        vmax = max(vals) if vals else 1.0
        ax.set_ylim(0, max(vmax * 1.22, 0.05))
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max(vmax * 0.025, 0.002),
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_time_trouble(info: dict, out_path: Path) -> None:
    models_to_show = [m for m in ("base_prior", "chessoul_no_clock", "chessoul_full") if m in info["models"]]
    x = np.arange(len(BUCKET_NAMES))
    width = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Time-Trouble Calibration Across Clock Pressure Regimes", fontsize=14, fontweight="bold")

    # Left panel: Human CPL vs Model Expected CPL per bucket.
    base_b = info["models"][models_to_show[0]]["test_metrics"]["time_trouble_buckets"]
    human_cpls = [base_b[b]["human_mean_cpl"] or 0.0 for b in BUCKET_NAMES]
    ax1.bar(x - 1.5 * width, human_cpls, width=width, label="Target Human", color="#264653", edgecolor="#111")
    for idx, m in enumerate(models_to_show):
        bm = info["models"][m]["test_metrics"]["time_trouble_buckets"]
        vals = [bm[b]["model_expected_cpl"] or 0.0 for b in BUCKET_NAMES]
        ax1.bar(
            x + (idx - 0.5) * width,
            vals,
            width=width,
            label=SHORT_LABELS[m].replace("\n", " "),
            color=COLORS[m],
            edgecolor="#111",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([b.title() for b in BUCKET_NAMES])
    ax1.set_ylabel("Mean Centipawn Loss (cp)")
    ax1.set_title("Expected CPL vs Target Human CPL")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Top-1 accuracy by clock bucket.
    for m in models_to_show:
        bm = info["models"][m]["test_metrics"]["time_trouble_buckets"]
        accs = [100.0 * (bm[b]["top1_acc"] or 0.0) for b in BUCKET_NAMES]
        ax2.plot(x, accs, marker="o", linewidth=2.2, label=SHORT_LABELS[m].replace("\n", " "), color=COLORS[m])
    ax2.set_xticks(x)
    ax2.set_xticklabels([b.title() for b in BUCKET_NAMES])
    ax2.set_ylabel("Top-1 Move Match (%)")
    ax2.set_title("Top-1 Match by Clock Pressure Bucket")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_think_time(info: dict, preds_path: Path | None, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
    fig.suptitle("Personalized Think-Time Pacing Diagnostics", fontsize=14, fontweight="bold")

    if preds_path is not None and preds_path.exists():
        with np.load(preds_path) as d:
            mask = d["has_clock"] > 0.5
            if np.any(mask):
                t_true = d["think_time_sec"][mask]
                t_base = np.expm1(np.clip(d["base_prior_time_mu"][mask], 0.0, 7.0))
                t_full = np.expm1(np.clip(d["chessoul_full_time_mu"][mask], 0.0, 7.0))
                p99 = float(np.percentile(np.concatenate([t_true, t_full]), 99))
                max_t = float(max(min(p99 * 1.15, 180.0), 5.0))
                t_true_c = np.clip(t_true, 0.0, max_t)
                t_base_c = np.clip(t_base, 0.0, max_t)
                t_full_c = np.clip(t_full, 0.0, max_t)

                ax1.scatter(t_true_c, t_base_c, alpha=0.25, s=12, color=COLORS["base_prior"], label="Base Prior")
                ax1.scatter(t_true_c, t_full_c, alpha=0.35, s=14, color=COLORS["chessoul_full"], label="ChesSoul Full")
                ax1.plot([0, max_t], [0, max_t], "k--", linewidth=1.2, label="Ideal y=x")
                ax1.set_xlim(0, max_t)
                ax1.set_ylim(0, max_t)
                ax1.set_xlabel("Actual Think Time (s, clipped @ p99)")
                ax1.set_ylabel("Predicted Think Time (s)")
                ax1.set_title("Predicted vs Actual Think Time")
                ax1.legend(fontsize=8.5)
                ax1.grid(alpha=0.25, linestyle="--")

                # Right panel: Think-time error vs remaining clock fraction.
                cf = d["clock_fraction"][mask]
                err_base = np.abs(t_base - t_true)
                err_full = np.abs(t_full - t_true)
                bins = np.array([0.0, 0.05, 0.20, 0.50, 1.50])
                lbls = ["Critical\n(≤5%)", "Pressured\n(5–20%)", "Moderate\n(20–50%)", "Comfortable\n(>50%)"]
                b_base, b_full = [], []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    bm = (cf > lo) & (cf <= hi) if lo > 0 else (cf >= lo) & (cf <= hi)
                    b_base.append(float(np.mean(err_base[bm])) if np.any(bm) else 0.0)
                    b_full.append(float(np.mean(err_full[bm])) if np.any(bm) else 0.0)
                xp = np.arange(4)
                ax2.bar(xp - 0.18, b_base, width=0.35, color=COLORS["base_prior"], label="Base Prior", edgecolor="#111")
                ax2.bar(xp + 0.18, b_full, width=0.35, color=COLORS["chessoul_full"], label="ChesSoul Full", edgecolor="#111")
                ax2.set_xticks(xp)
                ax2.set_xticklabels(lbls)
                ax2.set_ylabel("Mean Absolute Error (s)")
                ax2.set_title("Think-Time MAE by Clock Fraction")
                ax2.legend(fontsize=8.5)
                ax2.grid(axis="y", alpha=0.25, linestyle="--")
    else:
        names = [n for n in ("base_prior", "chessoul_no_clock", "chessoul_full") if n in info["models"]]
        maes = [info["models"][n]["test_metrics"]["think_time_mae_sec"] for n in names]
        rhos = [info["models"][n]["test_metrics"]["think_time_spearman_rho"] for n in names]
        ax1.bar([SHORT_LABELS[n] for n in names], maes, color=[COLORS[n] for n in names])
        ax1.set_title("Think-Time MAE (s)")
        ax2.bar([SHORT_LABELS[n] for n in names], rhos, color=[COLORS[n] for n in names])
        ax2.set_title("Think-Time Spearman ρ")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_training_curves(info: dict, out_path: Path) -> None:
    curves = info.get("training_curves", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("ChesSoul Training & Validation Curves", fontsize=14, fontweight="bold")

    plotted = False
    for name in ("chessoul_no_clock", "chessoul_no_kl", "chessoul_full"):
        if name not in curves or not curves[name]:
            continue
        hist = curves[name]
        ep = [h["epoch"] for h in hist]
        ax1.plot(ep, [h["val_move_nll"] for h in hist], linewidth=2.0, color=COLORS[name], label=f"{name} (val)")
        ax1.plot(ep, [h["train_move_nll"] for h in hist], linewidth=1.2, linestyle="--", alpha=0.65, color=COLORS[name])
        ax2.plot(ep, [h["val_time_loss"] for h in hist], linewidth=2.0, color=COLORS[name], label=f"{name} (val)")
        plotted = True

    if plotted:
        ax1.legend(fontsize=8)
        ax2.legend(fontsize=8)
    else:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No training curves recorded", ha="center", va="center", transform=ax.transAxes, color="#666")

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Move NLL (nats)")
    ax1.set_title("Move Cross-Entropy (solid=val, dashed=train)")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Think-Time Loss")
    ax2.set_title("Personalized Think-Time Loss (val)")
    ax2.grid(alpha=0.25, linestyle="--")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(info_path: str | Path, out_dir: str | Path, preds_path: str | Path | None = None) -> list[Path]:
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_path = Path(preds_path) if preds_path else None
    if p_path is None and info.get("artifacts", {}).get("test_predictions"):
        candidate = Path(info["artifacts"]["test_predictions"])
        if candidate.exists():
            p_path = candidate

    outputs = [
        out / "model_comparison.png",
        out / "time_trouble_calibration.png",
        out / "think_time_pacing.png",
        out / "training_curves.png",
    ]
    _plot_model_comparison(info, outputs[0])
    _plot_time_trouble(info, outputs[1])
    _plot_think_time(info, p_path, outputs[2])
    _plot_training_curves(info, outputs[3])
    print(f"[plot] Generated {len(outputs)} figures in {out}")
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate diagnostic plots from ChesSoul final_info.json")
    parser.add_argument("--info", type=str, required=True, help="Path to final_info.json")
    parser.add_argument("--preds", type=str, default=None, help="Optional path to test_predictions.npz")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for PNG figures")
    args = parser.parse_args(argv)
    out_dir = args.out_dir or str(Path(args.info).parent / "figures")
    generate_all_plots(args.info, out_dir, args.preds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
