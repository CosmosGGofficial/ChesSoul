"""Unit tests for StylePreservingTacticalReranker and ChesSoulLoss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.features import CAND_FEAT_DIM, CTX_FEAT_DIM
from src.reranker import ChesSoulLoss, RerankerConfig, StylePreservingTacticalReranker


def _make_batch(bsz: int = 8, k: int = 16, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    cf = torch.randn(bsz, k, CAND_FEAT_DIM, generator=g)
    xf = torch.randn(bsz, CTX_FEAT_DIM, generator=g)
    xf[:, 0] = torch.rand(bsz, generator=g)  # sharpness in [0, 1]
    xf[:, 2] = torch.rand(bsz, generator=g)  # clock_fraction
    xf[:, 11] = torch.rand(bsz, generator=g) * 2.0  # base_think_log
    cm = torch.ones(bsz, k)
    cm[:, -3:] = 0.0  # test padded candidates
    cm[0, -5:] = 0.0
    pl = torch.randn(bsz, k, generator=g)
    pl = pl.masked_fill(cm <= 0.5, -1e9)
    tlse = torch.full((bsz,), -3.2)  # non-trivial tail mass outside top-K
    target_idx = torch.randint(0, k - 5, (bsz,), generator=g)
    target_idx[-1] = -1  # test target outside top-K
    target_outside_logp = torch.full((bsz,), -5.5)
    has_clock = torch.ones(bsz)
    has_clock[1] = 0.0  # mixed clocked / clockless OTB batch
    return {
        "cand_features": cf,
        "context_features": xf,
        "prior_logits": pl,
        "tail_logsumexp": tlse,
        "cand_mask": cm,
        "sharpness": xf[:, 0],
        "target_idx": target_idx,
        "target_outside_logp": target_outside_logp,
        "think_time_sec": torch.rand(bsz, generator=g) * 10.0,
        "has_clock": has_clock,
        "player_id": torch.ones(bsz, dtype=torch.long),
    }


def test_zero_init_exact_prior_recovery() -> None:
    model = StylePreservingTacticalReranker(RerankerConfig())
    model.eval()
    batch = _make_batch()
    out = model(
        batch["cand_features"],
        batch["context_features"],
        batch["prior_logits"],
        batch["tail_logsumexp"],
        batch["cand_mask"],
        batch["player_id"],
    )
    assert torch.allclose(out["delta"], torch.zeros_like(out["delta"]), atol=1e-6)
    assert torch.allclose(out["cand_probs"], out["base_probs"], atol=1e-5)
    assert torch.allclose(out["log_z"], out["base_log_z"], atol=1e-5)
    assert torch.allclose(out["time_mu"], batch["context_features"][:, 11], atol=1e-5)


def test_full_vocab_probabilities_sum_to_one_with_tail() -> None:
    model = StylePreservingTacticalReranker(RerankerConfig())
    with torch.no_grad():
        torch.nn.init.normal_(model.out_head.weight, std=0.1)
    model.eval()
    batch = _make_batch()
    out = model(
        batch["cand_features"],
        batch["context_features"],
        batch["prior_logits"],
        batch["tail_logsumexp"],
        batch["cand_mask"],
        batch["player_id"],
    )
    top_mass = (out["cand_probs"] * batch["cand_mask"]).sum(dim=-1)
    tail_mass = torch.exp(batch["tail_logsumexp"] - out["log_z"])
    assert torch.allclose(top_mass + tail_mass, torch.ones_like(top_mass), atol=1e-5)
    # Padded entries must have strictly zero probability and zero delta.
    padded = batch["cand_mask"] <= 0.5
    assert torch.all(out["delta"][padded] == 0.0)
    assert torch.all(out["cand_probs"][padded] == 0.0)


def test_permutation_equivariance() -> None:
    model = StylePreservingTacticalReranker(RerankerConfig(dropout=0.0))
    with torch.no_grad():
        torch.nn.init.normal_(model.out_head.weight, std=0.2)
        torch.nn.init.normal_(model.tactical_clock_gate[-1].weight, std=0.2)
    model.eval()
    batch = _make_batch(bsz=4, k=16, seed=7)
    perm = torch.tensor([3, 0, 7, 2, 1, 5, 4, 6, 9, 8, 10, 11, 12, 13, 14, 15])

    out1 = model(
        batch["cand_features"],
        batch["context_features"],
        batch["prior_logits"],
        batch["tail_logsumexp"],
        batch["cand_mask"],
        batch["player_id"],
    )
    out2 = model(
        batch["cand_features"][:, perm, :],
        batch["context_features"],
        batch["prior_logits"][:, perm],
        batch["tail_logsumexp"],
        batch["cand_mask"][:, perm],
        batch["player_id"],
    )
    assert torch.allclose(out1["delta"][:, perm], out2["delta"], atol=1e-5)
    assert torch.allclose(out1["cand_probs"][:, perm], out2["cand_probs"], atol=1e-5)
    assert torch.allclose(out1["time_mu"], out2["time_mu"], atol=1e-5)


def test_clock_ablation_mask_removes_clock_dependence() -> None:
    cfg = RerankerConfig(use_clock_features=False, dropout=0.0)
    model = StylePreservingTacticalReranker(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(model.out_head.weight, std=0.2)
    model.eval()
    batch = _make_batch(bsz=4)
    xf_alt = batch["context_features"].clone()
    xf_alt[:, 2] = 0.01  # critical clock fraction
    xf_alt[:, 3] = 1.0  # low log clock

    out1 = model(batch["cand_features"], batch["context_features"], batch["prior_logits"], batch["tail_logsumexp"], batch["cand_mask"], batch["player_id"])
    out2 = model(batch["cand_features"], xf_alt, batch["prior_logits"], batch["tail_logsumexp"], batch["cand_mask"], batch["player_id"])
    assert torch.allclose(out1["delta"], out2["delta"], atol=1e-6)
    assert torch.allclose(out1["time_mu"], out2["time_mu"], atol=1e-6)


def test_loss_mixed_clocks_gradients_and_simulate_turn() -> None:
    model = StylePreservingTacticalReranker(RerankerConfig())
    criterion = ChesSoulLoss(lambda_kl=0.15, lambda_time=0.5, lambda_delta=1e-3)
    batch = _make_batch(bsz=8)
    out = model(
        batch["cand_features"],
        batch["context_features"],
        batch["prior_logits"],
        batch["tail_logsumexp"],
        batch["cand_mask"],
        batch["player_id"],
    )
    losses = criterion(out, batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    assert model.out_head.weight.grad is not None
    assert model.linear_skip.weight.grad is not None
    assert model.time_head[-1].weight.grad is not None
    assert float(model.time_head[-1].weight.grad.abs().sum()) > 0.0

    # Also test purely clockless batch (e.g. OTB-only mini-batch).
    batch_noclk = dict(batch)
    batch_noclk["has_clock"] = torch.zeros_like(batch["has_clock"])
    out2 = model(
        batch_noclk["cand_features"],
        batch_noclk["context_features"],
        batch_noclk["prior_logits"],
        batch_noclk["tail_logsumexp"],
        batch_noclk["cand_mask"],
        batch_noclk["player_id"],
    )
    losses_noclk = criterion(out2, batch_noclk)
    assert torch.isfinite(losses_noclk["total"])
    assert float(losses_noclk["time_loss"].item()) == 0.0

    # Verify simulate_turn output structure.
    sim = model.simulate_turn(
        cand_moves=[f"m{i}" for i in range(10)],
        cand_features=batch["cand_features"][0].numpy(),
        context_features=batch["context_features"][0].numpy(),
        prior_logits=batch["prior_logits"][0].numpy(),
        tail_logsumexp=float(batch["tail_logsumexp"][0].item()),
        cand_mask=batch["cand_mask"][0].numpy(),
        cand_cpl=np.linspace(0.0, 200.0, 16),
        clock_before_sec=12.0,
        player_id=1,
        temperature=0.0,
    )
    assert sim["move_uci"] in {f"m{i}" for i in range(10)}
    assert 0.0 <= sim["expected_think_sec"] <= 12.0
    assert 0.0 <= sim["sampled_think_sec"] <= 12.0
    assert 0.0 <= sim["tactical_gate"] <= 1.0
