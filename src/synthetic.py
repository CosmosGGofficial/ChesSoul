"""Deterministic synthetic dataset generator mimicking a super-GM profile.

Produces the exact same NPZ tensor schema as ``src/features.py:featurize_parquet``
for fast CPU dry-runs and unit tests. The simulated target player (Carlsen-like):
1. Agrees with the population prior on quiet positions (preserving style).
2. Strongly penalizes tactical blunders in sharp positions when clock is ample.
3. Degrades smoothly toward the noisy prior in critical time trouble (<10% clock).
4. Thinks systematically longer in sharp / high-entropy positions and faster when
   low on clock, differing from the population prior's baseline think-time proxy.
"""

from __future__ import annotations

import math

import numpy as np

from src.features import CAND_FEAT_DIM, CTX_FEAT_DIM, cp_to_win_prob


def _bucket_id(clk_frac: float) -> int:
    if clk_frac > 0.50:
        return 0
    if clk_frac > 0.20:
        return 1
    if clk_frac > 0.05:
        return 2
    return 3


def _build_split(
    rng: np.random.Generator,
    game_indices: list[int],
    *,
    plies_per_game: int,
    top_k: int,
    player_index: int,
) -> dict[str, np.ndarray]:
    records_cf: list[np.ndarray] = []
    records_xf: list[np.ndarray] = []
    records_pl: list[np.ndarray] = []
    records_tlse: list[float] = []
    records_cm: list[np.ndarray] = []
    records_cpl: list[np.ndarray] = []
    records_mc: list[np.ndarray] = []
    records_sharp: list[float] = []
    records_tidx: list[int] = []
    records_outlp: list[float] = []
    records_tcpl: list[float] = []
    records_tmc: list[int] = []
    records_think: list[float] = []
    records_hasclk: list[float] = []
    records_clk_bef: list[float] = []
    records_clk_frac: list[float] = []
    records_base_t: list[float] = []
    records_bucket: list[int] = []
    records_gid: list[int] = []
    records_pid: list[int] = []

    for gid in game_indices:
        eff_base = float(rng.choice([60.0, 180.0, 300.0, 600.0]))
        eff_inc = float(rng.choice([0.0, 0.0, 1.0, 2.0, 3.0]))
        clk = eff_base
        opp_clk = eff_base
        prev_think = 1.5

        for step in range(plies_per_game):
            ply = 2 + 2 * step
            # Sample clock fraction across all 4 pressure buckets over the game.
            progress = step / max(1, plies_per_game - 1)
            if step == plies_per_game - 1 and rng.random() < 0.6:
                clk_frac = float(rng.uniform(0.01, 0.05))
            else:
                clk_frac = float(np.clip(1.0 - 0.96 * progress + rng.normal(0.0, 0.12), 0.01, 1.0))
            clk = clk_frac * eff_base
            opp_clk = float(np.clip(clk_frac + rng.normal(0.0, 0.15), 0.02, 1.0)) * eff_base

            m = int(rng.integers(max(6, top_k - 4), top_k + 1))
            is_sharp_pos = rng.random() < 0.45

            # Simulate candidate centipawn scores from mover perspective.
            base_cp = rng.normal(0.0, 60.0)
            if is_sharp_pos:
                # 1-2 good moves, several sharp blunders.
                gaps = np.abs(rng.exponential(scale=120.0, size=m))
                gaps[0] = 0.0
                if m > 1 and rng.random() < 0.4:
                    gaps[1] = rng.uniform(5.0, 25.0)
                else:
                    gaps[1:] = np.maximum(gaps[1:], 35.0)
            else:
                # Quiet position: clustered candidate evaluations.
                gaps = np.abs(rng.exponential(scale=18.0, size=m))
                gaps[0] = 0.0

            cp_scores = base_cp - gaps
            best_cp = float(cp_scores.max())
            wps = np.array([cp_to_win_prob(float(c)) for c in cp_scores], dtype=np.float32)
            best_wp = float(wps.max())
            wp_losses = np.clip(best_wp - wps, 0.0, 1.0)
            eval_std = float(np.std(wps))
            sorted_wps = np.sort(wps)[::-1]
            sharpness = float(np.clip(2.0 * float(sorted_wps[0] - sorted_wps[1]) + 1.5 * eval_std, 0.0, 1.0))

            # Population prior logits: noisy — occasionally prefers a tactical blunder!
            prior_raw = -0.008 * gaps + rng.normal(0.0, 1.15, size=m)
            if is_sharp_pos and m > 2 and rng.random() < 0.55:
                # Inject a tempting human trap move rated highly by the population prior.
                trap_idx = int(rng.integers(1, min(m, 5)))
                prior_raw[trap_idx] = float(prior_raw.max()) + rng.uniform(0.6, 1.4)

            order_prior = np.argsort(-prior_raw, kind="stable")
            prior_raw = prior_raw[order_prior]
            cp_scores = cp_scores[order_prior]
            gaps = gaps[order_prior]
            wps = wps[order_prior]
            wp_losses = wp_losses[order_prior]

            # Add small tail probability outside top-K (~1.5% mass).
            prior_exp = np.exp(prior_raw - prior_raw.max())
            prior_probs_top = prior_exp / prior_exp.sum()
            tail_mass = 0.015 if m == top_k else 1e-6
            prior_probs_full = prior_probs_top * (1.0 - tail_mass)
            prior_logits_m = np.log(np.maximum(prior_probs_full, 1e-12))
            tail_lse = float(math.log(max(tail_mass, 1e-12)))

            entropy = float(-np.sum(prior_probs_top * np.log(np.maximum(prior_probs_top, 1e-12))))
            margin_12 = float(prior_probs_full[0] - (prior_probs_full[1] if m > 1 else 0.0))

            # Engine rank normalized.
            eng_order = np.argsort(-cp_scores, kind="stable")
            eng_rank = np.zeros(m, dtype=np.float32)
            for r, idx in enumerate(eng_order):
                eng_rank[idx] = float(r) / max(1.0, float(m - 1))

            is_cap = (rng.random(m) < 0.25).astype(np.float32)
            is_chk = (rng.random(m) < 0.10).astype(np.float32)
            mc_arr = np.where(is_chk > 0.5, 2, np.where(is_cap > 0.5, 1, 0)).astype(np.int64)
            if ply < 18 and rng.random() < 0.15:
                mc_arr[min(1, m - 1)] = 3

            cf = np.zeros((top_k, CAND_FEAT_DIM), dtype=np.float32)
            pl = np.full((top_k,), -1e9, dtype=np.float32)
            cm = np.zeros((top_k,), dtype=np.float32)
            ccpl = np.zeros((top_k,), dtype=np.float32)
            cmc = np.zeros((top_k,), dtype=np.int64)
            for i in range(m):
                cf[i] = np.array(
                    [
                        prior_probs_full[i],
                        max(float(prior_logits_m[i]), -12.0),
                        float(i) / max(1.0, float(m - 1)),
                        max(float(prior_logits_m[i] - prior_logits_m[0]), -12.0),
                        float(np.clip(-gaps[i] / 100.0, -10.0, 0.0)),
                        float(wp_losses[i]),
                        1.0,
                        float(eng_rank[i]),
                        float(is_cap[i]),
                        float(is_chk[i]),
                    ],
                    dtype=np.float32,
                )
                pl[i] = float(prior_logits_m[i])
                cm[i] = 1.0
                ccpl[i] = float(min(gaps[i], 1000.0))
                cmc[i] = int(mc_arr[i])

            # Population baseline think-time proxy (noisy / under-reactive to sharpness & pressure).
            base_think = float(np.clip(0.03 * clk + 1.0 + rng.normal(0.0, 0.4), 0.3, max(0.5, clk)))
            xf = np.array(
                [
                    sharpness,
                    eval_std,
                    clk_frac,
                    math.log1p(clk),
                    math.log1p(opp_clk),
                    float(np.clip((clk - opp_clk) / eff_base, -1.0, 1.0)),
                    math.log1p(eff_inc),
                    entropy,
                    margin_12,
                    float(min(ply, 120)) / 120.0,
                    math.log1p(prev_think),
                    math.log1p(base_think),
                ],
                dtype=np.float32,
            )

            # True target player policy:
            # - Strong tactical aversion when clock is ample (scales with clock_frac & sharpness).
            # - Decays sharply under critical time trouble (<10% clock).
            # - Anchors closely to prior in quiet positions.
            calc_strength = (1.0 / (1.0 + math.exp(-16.0 * (clk_frac - 0.14)))) * (0.25 + 0.75 * sharpness)
            true_delta = -6.5 * calc_strength * wp_losses - 0.45 * calc_strength * np.clip(gaps / 100.0, 0.0, 5.0)
            true_logits = prior_logits_m + true_delta
            true_p = np.exp(true_logits - true_logits.max())
            true_p /= true_p.sum()
            target_idx = int(rng.choice(m, p=true_p))
            target_cpl = float(ccpl[target_idx])
            target_mc = int(cmc[target_idx])

            # True target player think time: depends nonlinearly on sharpness, entropy, and clock!
            true_log_t = (
                0.70 * math.log1p(base_think)
                + 1.35 * sharpness * clk_frac
                + 0.40 * entropy
                + 0.55 * math.log1p(clk_frac * 6.0)
                - 0.65 * (1.0 if clk_frac <= 0.08 else 0.0)
                + rng.normal(0.0, 0.28)
            )
            true_think = float(np.clip(math.expm1(max(0.05, true_log_t)), 0.1, max(0.5, clk * 0.6)))
            prev_think = true_think

            records_cf.append(cf)
            records_xf.append(xf)
            records_pl.append(pl)
            records_tlse.append(tail_lse)
            records_cm.append(cm)
            records_cpl.append(ccpl)
            records_mc.append(cmc)
            records_sharp.append(sharpness)
            records_tidx.append(target_idx)
            records_outlp.append(-1e9)
            records_tcpl.append(target_cpl)
            records_tmc.append(target_mc)
            records_think.append(true_think)
            records_hasclk.append(1.0)
            records_clk_bef.append(clk)
            records_clk_frac.append(clk_frac)
            records_base_t.append(base_think)
            records_bucket.append(_bucket_id(clk_frac))
            records_gid.append(gid)
            records_pid.append(player_index)

    return {
        "cand_features": np.stack(records_cf, axis=0),
        "context_features": np.stack(records_xf, axis=0),
        "prior_logits": np.stack(records_pl, axis=0),
        "tail_logsumexp": np.array(records_tlse, dtype=np.float32),
        "cand_mask": np.stack(records_cm, axis=0),
        "cand_cpl": np.stack(records_cpl, axis=0),
        "cand_move_classes": np.stack(records_mc, axis=0),
        "sharpness": np.array(records_sharp, dtype=np.float32),
        "target_idx": np.array(records_tidx, dtype=np.int64),
        "target_outside_logp": np.array(records_outlp, dtype=np.float32),
        "target_cpl": np.array(records_tcpl, dtype=np.float32),
        "target_move_class": np.array(records_tmc, dtype=np.int64),
        "think_time_sec": np.array(records_think, dtype=np.float32),
        "has_clock": np.array(records_hasclk, dtype=np.float32),
        "clock_before_sec": np.array(records_clk_bef, dtype=np.float32),
        "clock_fraction": np.array(records_clk_frac, dtype=np.float32),
        "base_think_sec": np.array(records_base_t, dtype=np.float32),
        "bucket_id": np.array(records_bucket, dtype=np.int64),
        "game_id": np.array(records_gid, dtype=np.int64),
        "player_id": np.array(records_pid, dtype=np.int64),
    }


def generate_synthetic_dataset(
    n_games: int = 140,
    plies_per_game: int = 24,
    *,
    top_k: int = 16,
    seed: int = 42,
    player_index: int = 1,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate chronologically split synthetic train/val/test tensor dicts."""
    if n_games < 6:
        raise ValueError("n_games must be >= 6")
    rng = np.random.default_rng(seed)
    n_train = max(2, int(round(n_games * 0.70)))
    n_val = max(2, int(round(n_games * 0.15)))
    n_test = max(2, n_games - n_train - n_val)
    n_train = n_games - n_val - n_test

    train_ids = list(range(0, n_train))
    val_ids = list(range(n_train, n_train + n_val))
    test_ids = list(range(n_train + n_val, n_games))

    return {
        "train": _build_split(rng, train_ids, plies_per_game=plies_per_game, top_k=top_k, player_index=player_index),
        "val": _build_split(rng, val_ids, plies_per_game=plies_per_game, top_k=top_k, player_index=player_index),
        "test": _build_split(rng, test_ids, plies_per_game=plies_per_game, top_k=top_k, player_index=player_index),
    }
