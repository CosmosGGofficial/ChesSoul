"""Locked evaluation metrics and counterfactual clock-injection probe for ChesSoul."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats

BUCKET_NAMES = ("comfortable", "moderate", "pressured", "critical")


def _safe_jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 1e-12
        return float(np.sum(a[mask] * np.log(a[mask] / np.maximum(b[mask], 1e-12))))

    return 0.5 * (_kl(p, m) + _kl(q, m))


def _expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(conf))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _cpl_histogram_4bin(cpls: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """4-bin CPL distribution: [0-10), [10-50), [50-150), [150, inf)."""
    edges = [0.0, 10.0, 50.0, 150.0, float("inf")]
    hist = np.zeros(4, dtype=np.float64)
    w = np.ones_like(cpls, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    for b in range(4):
        if b < 3:
            mask = (cpls >= edges[b]) & (cpls < edges[b + 1])
        else:
            mask = cpls >= edges[b]
        hist[b] = float(np.sum(w[mask]))
    return hist / max(hist.sum(), 1e-12)


def _game_clustered_bootstrap_ci(
    values: np.ndarray,
    game_ids: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    replicates: int = 200,
    seed: int = 42,
) -> list[float]:
    if mask is not None:
        values = values[mask]
        game_ids = game_ids[mask]
    if len(values) == 0:
        return [0.0, 0.0]
    unique_games = np.unique(game_ids)
    if len(unique_games) < 2 or replicates <= 0:
        m = float(np.mean(values))
        return [m, m]

    # Precompute per-game sums and counts for fast vectorized resampling.
    g_sum = np.zeros(len(unique_games), dtype=np.float64)
    g_cnt = np.zeros(len(unique_games), dtype=np.float64)
    idx_map = np.searchsorted(unique_games, game_ids)
    np.add.at(g_sum, idx_map, values)
    np.add.at(g_cnt, idx_map, 1.0)

    rng = np.random.default_rng(seed)
    n_g = len(unique_games)
    boot_means = np.empty(replicates, dtype=np.float64)
    for r in range(replicates):
        draws = rng.integers(0, n_g, size=n_g)
        boot_means[r] = g_sum[draws].sum() / max(g_cnt[draws].sum(), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate_predictions(
    preds: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    *,
    bootstrap_replicates: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all 5 ChesSoul evaluation metric families on a held-out split."""
    cand_probs = np.asarray(preds["cand_probs"], dtype=np.float64)
    cand_log_probs = np.asarray(preds["cand_log_probs"], dtype=np.float64)
    base_probs = np.asarray(preds["base_probs"], dtype=np.float64)
    base_log_probs = np.asarray(preds["base_log_probs"], dtype=np.float64)
    log_z = np.asarray(preds["log_z"], dtype=np.float64)
    base_log_z = np.asarray(preds["base_log_z"], dtype=np.float64)
    time_mu = np.asarray(preds["time_mu"], dtype=np.float64)
    time_log_sigma = np.asarray(preds["time_log_sigma"], dtype=np.float64)

    cand_mask = np.asarray(data["cand_mask"], dtype=np.float64)
    cand_cpl = np.asarray(data["cand_cpl"], dtype=np.float64)
    cand_mc = np.asarray(data["cand_move_classes"], dtype=np.int64)
    tail_lse = np.asarray(data["tail_logsumexp"], dtype=np.float64)
    sharpness = np.asarray(data["sharpness"], dtype=np.float64)
    target_idx = np.asarray(data["target_idx"], dtype=np.int64)
    target_outside_logp = np.asarray(data["target_outside_logp"], dtype=np.float64)
    target_cpl = np.asarray(data["target_cpl"], dtype=np.float64)
    target_mc = np.asarray(data["target_move_class"], dtype=np.int64)
    think_true = np.asarray(data["think_time_sec"], dtype=np.float64)
    has_clock = np.asarray(data["has_clock"], dtype=np.float64) > 0.5
    clock_before = np.asarray(
        data.get("clock_before_sec", np.full(len(target_idx), 180.0)), dtype=np.float64
    )
    bucket_id = np.asarray(data["bucket_id"], dtype=np.int64)
    game_id = np.asarray(data["game_id"], dtype=np.int64)
    out_scale = np.asarray(preds.get("outside_logit_scale", 1.0), dtype=np.float64)

    n = len(target_idx)
    ar = np.arange(n)

    # 1. Move prediction & calibration.
    in_topk = target_idx >= 0
    safe_idx = np.maximum(target_idx, 0)
    chosen_logp = np.where(
        in_topk,
        cand_log_probs[ar, safe_idx],
        target_outside_logp * out_scale - log_z,
    )
    nll_per_pos = -chosen_logp
    ce = float(np.mean(nll_per_pos))
    ppl = float(math.exp(min(ce, 20.0)))

    masked_probs = np.where(cand_mask > 0.5, cand_probs, -1.0)
    order = np.argsort(-masked_probs, axis=1, kind="stable")
    top1_hit = (in_topk & (order[:, 0] == target_idx)).astype(np.float64)
    top3_hit = (in_topk & np.any(order[:, : min(3, order.shape[1])] == target_idx[:, None], axis=1)).astype(np.float64)
    top1_conf = np.max(np.where(cand_mask > 0.5, cand_probs, 0.0), axis=1)
    ece = _expected_calibration_error(top1_conf, top1_hit)

    # 2. Blunder profile fidelity.
    norm_w = cand_probs * cand_mask
    norm_w_sum = np.maximum(norm_w.sum(axis=1, keepdims=True), 1e-12)
    norm_w_renorm = norm_w / norm_w_sum

    model_exp_cpl = np.sum(norm_w_renorm * cand_cpl, axis=1)
    human_mean_cpl = float(np.mean(target_cpl))
    model_mean_cpl = float(np.mean(model_exp_cpl))
    cpl_gap = model_mean_cpl - human_mean_cpl

    human_b100 = float(np.mean(target_cpl >= 100.0))
    model_b100 = float(np.mean(np.sum(norm_w_renorm * (cand_cpl >= 100.0), axis=1)))
    human_b200 = float(np.mean(target_cpl >= 200.0))
    model_b200 = float(np.mean(np.sum(norm_w_renorm * (cand_cpl >= 200.0), axis=1)))

    human_hist = _cpl_histogram_4bin(target_cpl)
    model_hist = _cpl_histogram_4bin(cand_cpl.ravel(), norm_w_renorm.ravel())
    blunder_profile_l1 = float(np.sum(np.abs(human_hist - model_hist)))

    # 3. Stylometric fidelity.
    tail_prob = np.exp(np.clip(tail_lse - log_z, -40.0, 0.0))
    kl_top = np.sum(
        cand_probs * np.clip(cand_log_probs - base_log_probs, -40.0, 40.0) * cand_mask,
        axis=1,
    )
    kl_full = np.maximum(0.0, kl_top + tail_prob * (base_log_z - log_z))
    quiet_mask = sharpness < 0.30
    quiet_kl = float(np.mean(kl_full[quiet_mask])) if np.any(quiet_mask) else float(np.mean(kl_full))

    base_top1 = np.argmax(np.where(cand_mask > 0.5, base_probs, -1.0), axis=1)
    base_top1_cpl = cand_cpl[ar, base_top1]
    override_mask = (base_top1_cpl >= 50.0) & (target_cpl < base_top1_cpl - 10.0)
    override_count = int(np.sum(override_mask))
    override_acc = float(np.mean(top1_hit[override_mask])) if override_count > 0 else 0.0

    human_mc_dist = np.bincount(target_mc, minlength=4).astype(np.float64)
    model_mc_dist = np.zeros(4, dtype=np.float64)
    for c in range(4):
        model_mc_dist[c] = float(np.sum(norm_w_renorm * (cand_mc == c)))
    mc_jsd = _safe_jsd(human_mc_dist, model_mc_dist)

    # 4. Time-trouble calibration across 4 clock buckets.
    buckets: dict[str, dict[str, Any]] = {}
    tt_cpl_errors: list[float] = []
    for bid, bname in enumerate(BUCKET_NAMES):
        bmask = bucket_id == bid
        cnt = int(np.sum(bmask))
        if cnt == 0:
            buckets[bname] = {
                "count": 0,
                "top1_acc": None,
                "cross_entropy_nats": None,
                "human_mean_cpl": None,
                "model_expected_cpl": None,
                "cpl_gap": None,
                "blunder_rate_100cp": None,
                "model_blunder_rate_100cp": None,
            }
            continue
        b_h_cpl = float(np.mean(target_cpl[bmask]))
        b_m_cpl = float(np.mean(model_exp_cpl[bmask]))
        b_gap = b_m_cpl - b_h_cpl
        tt_cpl_errors.append(abs(b_gap))
        buckets[bname] = {
            "count": cnt,
            "top1_acc": float(np.mean(top1_hit[bmask])),
            "cross_entropy_nats": float(np.mean(nll_per_pos[bmask])),
            "human_mean_cpl": b_h_cpl,
            "model_expected_cpl": b_m_cpl,
            "cpl_gap": b_gap,
            "blunder_rate_100cp": float(np.mean(target_cpl[bmask] >= 100.0)),
            "model_blunder_rate_100cp": float(np.mean(np.sum(norm_w_renorm[bmask] * (cand_cpl[bmask] >= 100.0), axis=1))),
        }
    time_trouble_cpl_error = float(np.mean(tt_cpl_errors)) if tt_cpl_errors else abs(cpl_gap)

    # 5. Clock pacing fidelity (computed on decisions with observed clocks).
    sigma = np.exp(np.clip(time_log_sigma, -2.5, 1.5))
    # Median of Log-Normal on (1+t) avoids extreme tail explosions for MAE comparison.
    pred_sec_med = np.clip(np.expm1(time_mu), 0.0, np.maximum(0.0, clock_before))
    if np.any(has_clock):
        t_true = think_true[has_clock]
        t_pred = pred_sec_med[has_clock]
        abs_err = np.abs(t_pred - t_true)
        tt_mae = float(np.mean(abs_err))
        tt_medae = float(np.median(abs_err))
        tt_log_mae = float(np.mean(np.abs(np.log1p(t_pred) - np.log1p(t_true))))
        y_log = np.log1p(np.maximum(0.0, t_true))
        tt_nll = float(
            np.mean(
                0.5
                * (
                    ((y_log - time_mu[has_clock]) / sigma[has_clock]) ** 2
                    + 2.0 * np.log(sigma[has_clock])
                    + math.log(2.0 * math.pi)
                )
            )
        )
        if len(t_true) > 2 and np.std(t_true) > 1e-8 and np.std(t_pred) > 1e-8:
            pearson_r = float(stats.pearsonr(t_true, t_pred)[0])
            spearman_rho = float(stats.spearmanr(t_true, t_pred)[0])
        else:
            pearson_r = 0.0
            spearman_rho = 0.0
        time_budget_ratio = float(np.sum(t_pred) / max(np.sum(t_true), 1e-6))
        tt_mae_ci = _game_clustered_bootstrap_ci(
            abs_err, game_id[has_clock], replicates=bootstrap_replicates, seed=seed
        )
    else:
        tt_mae = tt_medae = tt_log_mae = tt_nll = pearson_r = spearman_rho = 0.0
        time_budget_ratio = 1.0
        tt_mae_ci = [0.0, 0.0]

    # Game-clustered 95% bootstrap CIs.
    ce_ci = _game_clustered_bootstrap_ci(nll_per_pos, game_id, replicates=bootstrap_replicates, seed=seed)
    top1_ci = _game_clustered_bootstrap_ci(top1_hit, game_id, replicates=bootstrap_replicates, seed=seed)
    cpl_gap_ci = _game_clustered_bootstrap_ci(
        model_exp_cpl - target_cpl, game_id, replicates=bootstrap_replicates, seed=seed
    )

    return {
        "n_positions": int(n),
        "n_games": int(len(np.unique(game_id))),
        "top1_acc": float(np.mean(top1_hit)),
        "top3_acc": float(np.mean(top3_hit)),
        "cross_entropy_nats": ce,
        "perplexity": ppl,
        "ece": ece,
        "human_mean_cpl": human_mean_cpl,
        "model_expected_cpl": model_mean_cpl,
        "cpl_gap": cpl_gap,
        "human_blunder_rate_100cp": human_b100,
        "model_blunder_rate_100cp": model_b100,
        "blunder_rate_ratio_100cp": (
            float(model_b100 / human_b100)
            if human_b100 > 0
            else (None if model_b100 > 0 else 1.0)
        ),
        "human_blunder_rate_200cp": human_b200,
        "model_blunder_rate_200cp": model_b200,
        "blunder_rate_ratio_200cp": (
            float(model_b200 / human_b200)
            if human_b200 > 0
            else (None if model_b200 > 0 else 1.0)
        ),
        "blunder_profile_l1": blunder_profile_l1,
        "quiet_kl_from_prior": quiet_kl,
        "tactical_override_acc": override_acc,
        "tactical_override_count": override_count,
        "move_class_jsd": mc_jsd,
        "time_trouble_buckets": buckets,
        "time_trouble_cpl_error": time_trouble_cpl_error,
        "think_time_mae_sec": tt_mae,
        "think_time_medae_sec": tt_medae,
        "think_time_log_mae": tt_log_mae,
        "think_time_pearson_r": pearson_r,
        "think_time_spearman_rho": spearman_rho,
        "think_time_nll": tt_nll,
        "time_budget_ratio": time_budget_ratio,
        "bootstrap_ci_95": {
            "cross_entropy_nats": ce_ci,
            "top1_acc": top1_ci,
            "think_time_mae_sec": tt_mae_ci,
            "cpl_gap": cpl_gap_ci,
        },
    }


@torch.no_grad()
def run_counterfactual_clock_probe(
    model: torch.nn.Module,
    data: dict[str, np.ndarray],
    *,
    device: torch.device | str = "cpu",
    comfortable_frac: float = 0.80,
    comfortable_sec: float = 144.0,
    critical_frac: float = 0.03,
    critical_sec: float = 5.0,
) -> dict[str, float]:
    """Hold boards fixed and inject comfortable vs critical clocks to isolate clock sensitivity."""
    was_training = model.training
    model.eval()

    cf = torch.as_tensor(data["cand_features"], dtype=torch.float32, device=device)
    xf_hi = torch.as_tensor(data["context_features"], dtype=torch.float32, device=device).clone()
    xf_lo = xf_hi.clone()
    pl = torch.as_tensor(data["prior_logits"], dtype=torch.float32, device=device)
    tlse = torch.as_tensor(data["tail_logsumexp"], dtype=torch.float32, device=device)
    cm = torch.as_tensor(data["cand_mask"], dtype=torch.float32, device=device)
    pid = torch.as_tensor(data["player_id"], dtype=torch.long, device=device)
    cand_cpl = np.asarray(data["cand_cpl"], dtype=np.float64)

    # Indices: clock_fraction=2, log_clock_sec=3, log_opp_clock_sec=4, clock_diff_norm=5.
    implied_base = max(1.0, float(comfortable_sec) / max(float(comfortable_frac), 1e-3))
    opp_sec = torch.expm1(xf_hi[:, 4].clamp(0.0, 12.0))
    xf_hi[:, 2] = float(comfortable_frac)
    xf_hi[:, 3] = math.log1p(comfortable_sec)
    xf_hi[:, 5] = ((float(comfortable_sec) - opp_sec) / implied_base).clamp(-1.0, 1.0)
    xf_lo[:, 2] = float(critical_frac)
    xf_lo[:, 3] = math.log1p(critical_sec)
    xf_lo[:, 5] = ((float(critical_sec) - opp_sec) / implied_base).clamp(-1.0, 1.0)

    out_hi = model(cf, xf_hi, pl, tlse, cm, pid)
    out_lo = model(cf, xf_lo, pl, tlse, cm, pid)

    def _exp_cpl(probs_t: torch.Tensor) -> float:
        p = probs_t.cpu().numpy() * data["cand_mask"]
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return float(np.mean(np.sum(p * cand_cpl, axis=1)))

    cpl_hi = _exp_cpl(out_hi["cand_probs"])
    cpl_lo = _exp_cpl(out_lo["cand_probs"])
    t_hi = float(np.mean(np.expm1(out_hi["time_mu"].cpu().numpy())))
    t_lo = float(np.mean(np.expm1(out_lo["time_mu"].cpu().numpy())))
    g_hi = float(out_hi["gate"].mean().cpu().item())
    g_lo = float(out_lo["gate"].mean().cpu().item())

    if was_training:
        model.train()

    return {
        "comfortable_expected_cpl": cpl_hi,
        "critical_expected_cpl": cpl_lo,
        "expected_cpl_shift": cpl_lo - cpl_hi,
        "comfortable_think_sec": t_hi,
        "critical_think_sec": t_lo,
        "predicted_think_time_shift_sec": t_hi - t_lo,
        "comfortable_gate_mean": g_hi,
        "critical_gate_mean": g_lo,
    }
