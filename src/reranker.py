"""Style-Preserving Tactical Reranker and Personalized Clock-Pacing model in PyTorch.

Key architectural guarantees:
1. Exact zero-initialization: untrained reranker recovers the frozen base prior
   logit-for-logit over the full legal vocabulary.
2. Strict permutation equivariance over top-K candidate moves (no positional encoding).
3. Full-vocabulary log-normalization using cached tail log-sum-exp outside top-K.
4. Explicit tactical-clock gating and sharpness-weighted KL style preservation.
5. Residual Log-Normal think-time head anchored at the base prior's think time.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features import (
    CAND_FEAT_DIM,
    CAND_FEAT_NAMES,
    CLOCK_CTX_INDICES,
    CTX_FEAT_DIM,
    CTX_FEAT_NAMES,
    ENGINE_CAND_INDICES,
    ENGINE_CTX_INDICES,
)

__all__ = [
    "CAND_FEAT_DIM",
    "CTX_FEAT_DIM",
    "CAND_FEAT_NAMES",
    "CTX_FEAT_NAMES",
    "RerankerConfig",
    "StylePreservingTacticalReranker",
    "ChesSoulLoss",
    "TemperatureScaler",
    "LinearTacticalFusion",
]

# Context indices feeding the interpretable tactical-clock gate:
# [sharpness(0), eval_std(1), clock_fraction(2), log_clock_sec(3), policy_entropy(7)]
_GATE_CTX_INDICES = (0, 1, 2, 3, 7)


@dataclass
class RerankerConfig:
    top_k: int = 16
    cand_dim: int = CAND_FEAT_DIM
    ctx_dim: int = CTX_FEAT_DIM
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    style_dim: int = 32
    num_players: int = 64
    dropout: float = 0.1
    max_logit_delta: float = 6.0
    use_clock_features: bool = True
    use_engine_features: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _full_vocab_log_norm(
    adj_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    tail_logsumexp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-vocab log_Z and normalized top-K log-probabilities."""
    masked = adj_logits.masked_fill(cand_mask <= 0.5, -1e9)
    top_lse = torch.logsumexp(masked, dim=-1)
    log_z = torch.logaddexp(top_lse, tail_logsumexp)
    cand_log_probs = masked - log_z.unsqueeze(-1)
    return cand_log_probs, log_z


class StylePreservingTacticalReranker(nn.Module):
    """Clock-gated, permutation-equivariant Set Transformer reranker + think-time head."""

    def __init__(self, config: RerankerConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or RerankerConfig()
        d = self.cfg.d_model

        # Player style embedding (row 0 reserved as generic fallback).
        self.style_emb = nn.Embedding(self.cfg.num_players, self.cfg.style_dim)
        nn.init.normal_(self.style_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.style_emb.weight[0].zero_()
        self.style_proj = nn.Linear(self.cfg.style_dim, d, bias=False)
        nn.init.zeros_(self.style_proj.weight)

        # Candidate and context encoders.
        self.cand_enc = nn.Sequential(
            nn.Linear(self.cfg.cand_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.ctx_enc = nn.Sequential(
            nn.Linear(self.cfg.ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )

        # Interpretable tactical-clock gate gamma(s, c) in (0, 1).
        self.tactical_clock_gate = nn.Sequential(
            nn.Linear(len(_GATE_CTX_INDICES) + self.cfg.style_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.tactical_clock_gate[-1].weight)
        nn.init.zeros_(self.tactical_clock_gate[-1].bias)

        # Permutation-equivariant Pre-LN Set Transformer (no positional encoding).
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=2 * d,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.cfg.n_layers,
            enable_nested_tensor=False,
        )

        # Zero-initialized residual move head + direct interpretable linear tactical skip.
        self.out_head = nn.Linear(d, 1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

        self.linear_skip = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.linear_skip.weight)

        # Personalized residual Log-Normal think-time head anchored at base_think_log.
        self.time_head = nn.Sequential(
            nn.Linear(d + self.cfg.ctx_dim + 2, 64),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.time_head[-1].weight)
        # Initialize log_sigma bias around log(0.55) so initial uncertainty is realistic.
        with torch.no_grad():
            self.time_head[-1].bias[0] = 0.0
            self.time_head[-1].bias[1] = -0.6

    def _apply_ablation_masks(
        self,
        cand_features: torch.Tensor,
        context_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cf = cand_features
        xf = context_features
        if not self.cfg.use_clock_features:
            xf = xf.clone()
            for idx in CLOCK_CTX_INDICES:
                xf[:, idx] = 0.0
        if not self.cfg.use_engine_features:
            cf = cf.clone()
            xf = xf.clone()
            for idx in ENGINE_CAND_INDICES:
                cf[:, :, idx] = 0.0
            for idx in ENGINE_CTX_INDICES:
                xf[:, idx] = 0.0
        return cf, xf

    def forward(
        self,
        cand_features: torch.Tensor,
        context_features: torch.Tensor,
        prior_logits: torch.Tensor,
        tail_logsumexp: torch.Tensor,
        cand_mask: torch.Tensor,
        player_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning reranked logits, full-vocab log-probs, gate, and think-time."""
        bsz, k, _ = cand_features.shape
        device = cand_features.device

        if player_id is None:
            pid = torch.zeros((bsz,), dtype=torch.long, device=device)
        else:
            pid = player_id.long().clamp(0, self.cfg.num_players - 1)

        cf, xf = self._apply_ablation_masks(cand_features, context_features)
        style = self.style_emb(pid)  # [B, style_dim]

        z_0 = self.ctx_enc(xf) + self.style_proj(style)  # [B, d]
        z_c = self.cand_enc(cf)  # [B, K, d]
        tokens = torch.cat([z_0.unsqueeze(1), z_c], dim=1)  # [B, 1+K, d]

        ctx_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=device)
        cand_pad = cand_mask <= 0.5
        pad_mask = torch.cat([ctx_pad, cand_pad], dim=1)  # True = ignore

        hidden = self.set_transformer(tokens, src_key_padding_mask=pad_mask)
        h_0 = hidden[:, 0, :]
        h_c = hidden[:, 1:, :]

        # Interpretable tactical-clock gate gamma in (0, 1).
        gate_in = torch.cat([xf[:, list(_GATE_CTX_INDICES)], style], dim=-1)
        gate = torch.sigmoid(self.tactical_clock_gate(gate_in))  # [B, 1]

        # Direct tactical interaction skip: [delta_eval, wp_loss, wp_loss*clk_frac, wp_loss*sharpness].
        delta_eval = cf[:, :, 4]
        wp_loss = cf[:, :, 5]
        clk_frac = xf[:, 2].unsqueeze(-1)
        sharpness = xf[:, 0].unsqueeze(-1)
        skip_feats = torch.stack(
            [delta_eval, wp_loss, wp_loss * clk_frac, wp_loss * sharpness],
            dim=-1,
        )
        raw_delta = self.out_head(h_c).squeeze(-1) + self.linear_skip(skip_feats).squeeze(-1)
        raw_delta = gate * raw_delta

        bound = float(self.cfg.max_logit_delta)
        delta = bound * torch.tanh(raw_delta / bound)
        delta = delta * cand_mask

        adj_logits = prior_logits + delta
        cand_log_probs, log_z = _full_vocab_log_norm(adj_logits, cand_mask, tail_logsumexp)
        cand_probs = torch.exp(cand_log_probs.clamp_min(-40.0)) * cand_mask

        # Compute base normalized probabilities (over full vocabulary) for KL & entropy.
        base_log_probs, base_log_z = _full_vocab_log_norm(prior_logits, cand_mask, tail_logsumexp)
        base_probs = torch.exp(base_log_probs.clamp_min(-40.0)) * cand_mask

        # Reranked top-K entropy and expected win-probability loss feed the think-time head.
        rerank_entropy = -(cand_probs * cand_log_probs.clamp_min(-40.0)).sum(dim=-1, keepdim=True)
        expected_wp_loss = (cand_probs * wp_loss).sum(dim=-1, keepdim=True)

        time_in = torch.cat([h_0, xf, rerank_entropy.detach(), expected_wp_loss.detach()], dim=-1)
        time_out = self.time_head(time_in)
        base_think_log = xf[:, 11]  # log1p(base_think_sec)
        time_mu = base_think_log + time_out[:, 0]
        time_log_sigma = time_out[:, 1].clamp(-2.5, 1.5)

        return {
            "delta": delta,
            "adj_logits": adj_logits,
            "cand_log_probs": cand_log_probs,
            "cand_probs": cand_probs,
            "log_z": log_z,
            "base_log_probs": base_log_probs,
            "base_probs": base_probs,
            "base_log_z": base_log_z,
            "gate": gate.squeeze(-1),
            "time_mu": time_mu,
            "time_log_sigma": time_log_sigma,
        }

    @torch.no_grad()
    def simulate_turn(
        self,
        *,
        cand_moves: list[str],
        cand_features: np.ndarray | torch.Tensor,
        context_features: np.ndarray | torch.Tensor,
        prior_logits: np.ndarray | torch.Tensor,
        tail_logsumexp: float,
        cand_mask: np.ndarray | torch.Tensor | None = None,
        cand_cpl: np.ndarray | None = None,
        clock_before_sec: float = 180.0,
        inc_sec: float = 0.0,
        reserve_sec: float = 0.3,
        allowed_moves: set[str] | list[str] | None = None,
        player_id: int = 1,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Simulate both the player's move and reserve-guarded thinking duration on one position."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        cf = torch.as_tensor(cand_features, dtype=torch.float32, device=device)
        if cf.ndim == 2:
            cf = cf.unsqueeze(0)
        xf = torch.as_tensor(context_features, dtype=torch.float32, device=device)
        if xf.ndim == 1:
            xf = xf.unsqueeze(0)
        pl = torch.as_tensor(prior_logits, dtype=torch.float32, device=device)
        if pl.ndim == 1:
            pl = pl.unsqueeze(0)
        k = cf.shape[1]
        if cand_mask is None:
            cm = torch.zeros((1, k), dtype=torch.float32, device=device)
            cm[0, : len(cand_moves)] = 1.0
        else:
            cm = torch.as_tensor(cand_mask, dtype=torch.float32, device=device)
            if cm.ndim == 1:
                cm = cm.unsqueeze(0)
        tlse = torch.tensor([float(tail_logsumexp)], dtype=torch.float32, device=device)
        pid = torch.tensor([int(player_id)], dtype=torch.long, device=device)

        out = self.forward(cf, xf, pl, tlse, cm, pid)
        m = len(cand_moves)
        logits_m = out["adj_logits"][0, :m].cpu().numpy().astype(np.float64)
        probs_m = out["cand_probs"][0, :m].cpu().numpy().astype(np.float64)
        probs_renorm = probs_m / max(probs_m.sum(), 1e-12)

        eligible = list(range(m))
        if allowed_moves is not None:
            allowed_set = set(allowed_moves)
            filtered = [i for i in range(m) if cand_moves[i] in allowed_set]
            if filtered:
                eligible = filtered

        elig_logits = logits_m[eligible]
        if temperature <= 0.0:
            chosen_idx = eligible[int(np.argmax(elig_logits))]
        else:
            scaled = (elig_logits - elig_logits.max()) / float(temperature)
            w = np.exp(scaled)
            w /= w.sum()
            gen = rng or np.random.default_rng()
            chosen_idx = eligible[int(gen.choice(len(eligible), p=w))]

        mu = float(out["time_mu"][0].cpu().item())
        sigma = float(torch.exp(out["time_log_sigma"][0]).cpu().item())

        clk = max(0.0, float(clock_before_sec))
        if clk <= 0.05:
            cap = clk
            floor_s = 0.0
        else:
            raw_cap = min(clk - float(reserve_sec), clk * 0.45 + max(0.0, float(inc_sec)))
            cap = min(clk, max(0.05, raw_cap))
            floor_s = min(0.05, cap)

        median_sec = float(np.clip(math.expm1(mu), floor_s, cap))
        expected_sec = float(np.clip(math.expm1(mu + 0.5 * sigma * sigma), floor_s, cap))
        gen = rng or np.random.default_rng()
        sampled_sec = float(np.clip(math.expm1(gen.normal(mu, sigma)), floor_s, cap))
        expected_cpl = (
            float(np.sum(probs_renorm * np.asarray(cand_cpl[:m], dtype=np.float64)))
            if cand_cpl is not None
            else None
        )

        if was_training:
            self.train()

        return {
            "move_uci": cand_moves[chosen_idx],
            "move_probs": {cand_moves[i]: float(probs_m[i]) for i in range(m)},
            "median_think_sec": median_sec,
            "expected_think_sec": expected_sec,
            "sampled_think_sec": sampled_sec,
            "time_mu": mu,
            "time_sigma": sigma,
            "tactical_gate": float(out["gate"][0].cpu().item()),
            "expected_cpl": expected_cpl,
        }


class ChesSoulLoss(nn.Module):
    """Full-vocab NLL + sharpness-weighted KL style anchor + masked Log-Normal time loss."""

    def __init__(
        self,
        *,
        lambda_kl: float = 0.15,
        lambda_time: float = 0.5,
        lambda_delta: float = 1e-3,
    ) -> None:
        super().__init__()
        self.lambda_kl = float(lambda_kl)
        self.lambda_time = float(lambda_time)
        self.lambda_delta = float(lambda_delta)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        target_idx = batch["target_idx"].long()
        target_outside_logp = batch["target_outside_logp"]
        cand_mask = batch["cand_mask"]
        sharpness = batch["sharpness"]
        think_sec = batch["think_time_sec"]
        has_clock = batch["has_clock"]

        # Exact full-vocab NLL (handles targets both inside and outside top-K).
        in_topk = target_idx >= 0
        safe_idx = target_idx.clamp_min(0)
        gathered_logp = out["cand_log_probs"].gather(1, safe_idx.unsqueeze(1)).squeeze(1)
        out_scale = out.get("outside_logit_scale", 1.0)
        outside_logp = target_outside_logp * out_scale - out["log_z"]
        chosen_logp = torch.where(in_topk, gathered_logp, outside_logp)
        move_nll = -chosen_logp.mean()

        # Exact full-vocab KL(pi_theta || pi_base) weighted by (1 - sharpness).
        tail_lse_eff = out.get("tail_logsumexp", batch["tail_logsumexp"])
        tail_prob = torch.exp((tail_lse_eff - out["log_z"]).clamp_min(-40.0))
        tail_kl_term = tail_prob * (out["base_log_z"] - out["log_z"])
        top_kl_term = (
            out["cand_probs"] * (out["cand_log_probs"] - out["base_log_probs"]).clamp(-40.0, 40.0) * cand_mask
        ).sum(dim=-1)
        kl_per_pos = (top_kl_term + tail_kl_term).clamp_min(0.0)
        quiet_weight = (1.0 - sharpness).clamp(0.0, 1.0)
        kl_loss = (quiet_weight * kl_per_pos).mean()

        # Masked Log-Normal NLL + SmoothL1 on log1p(think_time_sec).
        clock_denom = has_clock.sum()
        if clock_denom > 0:
            y_log = torch.log1p(think_sec.clamp_min(0.0))
            log_sigma = out["time_log_sigma"]
            inv_var = torch.exp(-2.0 * log_sigma)
            gnll = 0.5 * ((y_log - out["time_mu"]) ** 2 * inv_var + 2.0 * log_sigma + math.log(2.0 * math.pi))
            sl1 = F.smooth_l1_loss(out["time_mu"], y_log, reduction="none")
            time_loss = ((gnll + 0.25 * sl1) * has_clock).sum() / clock_denom
        else:
            time_loss = move_nll.new_tensor(0.0)

        # Residual L2 shrinkage.
        mask_denom = cand_mask.sum().clamp_min(1.0)
        delta_reg = (out["delta"] ** 2 * cand_mask).sum() / mask_denom

        total = move_nll + self.lambda_kl * kl_loss + self.lambda_time * time_loss + self.lambda_delta * delta_reg
        return {
            "total": total,
            "move_nll": move_nll,
            "kl": kl_loss,
            "time_loss": time_loss,
            "delta_reg": delta_reg,
        }


class TemperatureScaler(nn.Module):
    """Simple scalar temperature calibration baseline over frozen prior logits."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        cand_features: torch.Tensor,
        context_features: torch.Tensor,
        prior_logits: torch.Tensor,
        tail_logsumexp: torch.Tensor,
        cand_mask: torch.Tensor,
        player_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        temp = torch.exp(self.log_temp).clamp(0.2, 5.0)
        inv_temp = 1.0 / temp
        adj_logits = prior_logits * inv_temp
        scaled_tail = tail_logsumexp * inv_temp
        cand_log_probs, log_z = _full_vocab_log_norm(adj_logits, cand_mask, scaled_tail)
        base_log_probs, base_log_z = _full_vocab_log_norm(prior_logits, cand_mask, tail_logsumexp)
        base_think_log = context_features[:, 11]
        return {
            "delta": (adj_logits - prior_logits) * cand_mask,
            "adj_logits": adj_logits,
            "cand_log_probs": cand_log_probs,
            "cand_probs": torch.exp(cand_log_probs.clamp_min(-40.0)) * cand_mask,
            "log_z": log_z,
            "tail_logsumexp": scaled_tail,
            "tail_log_probs": scaled_tail - log_z,
            "outside_logit_scale": inv_temp.expand(prior_logits.shape[0]),
            "base_log_probs": base_log_probs,
            "base_probs": torch.exp(base_log_probs.clamp_min(-40.0)) * cand_mask,
            "base_log_z": base_log_z,
            "gate": torch.ones((prior_logits.shape[0],), device=prior_logits.device),
            "time_mu": base_think_log,
            "time_log_sigma": torch.full_like(base_think_log, -0.6),
        }


class LinearTacticalFusion(nn.Module):
    """Linear residual baseline: adj_logit = prior_logit + beta * delta_eval."""

    def __init__(self) -> None:
        super().__init__()
        self.beta_eval = nn.Parameter(torch.zeros(1))
        self.beta_wpl = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        cand_features: torch.Tensor,
        context_features: torch.Tensor,
        prior_logits: torch.Tensor,
        tail_logsumexp: torch.Tensor,
        cand_mask: torch.Tensor,
        player_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        delta_eval = cand_features[:, :, 4]
        wp_loss = cand_features[:, :, 5]
        delta = (self.beta_eval * delta_eval + self.beta_wpl * wp_loss) * cand_mask
        adj_logits = prior_logits + delta
        cand_log_probs, log_z = _full_vocab_log_norm(adj_logits, cand_mask, tail_logsumexp)
        base_log_probs, base_log_z = _full_vocab_log_norm(prior_logits, cand_mask, tail_logsumexp)
        base_think_log = context_features[:, 11]
        return {
            "delta": delta,
            "adj_logits": adj_logits,
            "cand_log_probs": cand_log_probs,
            "cand_probs": torch.exp(cand_log_probs.clamp_min(-40.0)) * cand_mask,
            "log_z": log_z,
            "base_log_probs": base_log_probs,
            "base_probs": torch.exp(base_log_probs.clamp_min(-40.0)) * cand_mask,
            "base_log_z": base_log_z,
            "gate": torch.ones((prior_logits.shape[0],), device=prior_logits.device),
            "time_mu": base_think_log,
            "time_log_sigma": torch.full_like(base_think_log, -0.6),
        }
