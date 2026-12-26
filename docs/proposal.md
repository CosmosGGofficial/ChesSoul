# ChesSoul: Style-Preserving Tactical Reranking and Personalized Clock Pacing

**1-Page Research Proposal** · *Target testbed: Magnus Carlsen (`DrNykterstein`, `MagnusCarlsen`, OTB)*

## 1. Core Thesis & Research Gap
Modern human chess models accurately imitate *population-average* play, yet fail to replicate a *specific* player's full behavioral profile: **what move they play and how long they spend thinking**. As documented in `docs/related_work.md`, every 2026 frontier system leaves a key piece missing: **Allie 2.2 / 2.2S** (694M total / 140M active MoE, 1.1681 / 1.1618 NLL on Lichess blitz) is clock-aware across all time controls, but its `strength.json` calibration caps at 2800 Elo and models no individual style. **Maia-3** (79M Chessformer) and **Maia4All** (Maia-2 prototype personalization) are clock-blind and blitz-only. **Matilda** validates frozen-prior + UCI-search Set Transformer reranking (+21.9% NLL at 3000+ Elo), yet relies on clock-blind Maia-3 and omits time-trouble gating and think-time modeling. **Temporal Chessformer** proves clock tokens yield +2.45–4.9 pp under critical time pressure (<5% clock), yet remains population-level and search-free.

**ChesSoul** bridges these threads in a single lightweight residual module (<1M params) on top of frozen **Allie 2.2**, cloning any individual player's *decision quality, tactical blind spots, stylistic quirks, and clock pacing* from public online + OTB game logs.

## 2. Method
Given position state $s$, game history, Elo pair, time control $(b, \iota)$, and live clock vector $c$, frozen Allie 2.2 yields top-$K$ ($K=16$) legal candidates $\mathcal{C}(s)$ with base logits $\ell_i$, tail log-mass $\log\sum_{a \notin \mathcal{C}} e^{\ell_a}$, policy entropy $H(\pi_{\text{base}})$, WDL, and population expected think time $\hat{t}_{\text{base}}$. A pluggable UCI engine (Stockfish MultiPV restricted to $\mathcal{C}(s)$) supplies per-candidate centipawn loss $\Delta\text{eval}_i \in [-10, 0]$, win-probability loss $\Delta W_i$, and positional **sharpness** $\sigma(s) \in [0, 1]$ (normalized spread/gap of candidate win probabilities).

1. **Clock-Gated Set Transformer Reranker ($f_\theta$):** Candidate tokens encode `[prior_prob, prior_logp, rank, gap_to_best, delta_eval, win_prob_loss, eval_scored, engine_rank, is_capture, is_check]`. A global context token encodes `[sharpness, eval_std, clock_fraction, log_clock, log_opp_clock, clock_diff, log_inc, H(pi_base), margin_12, ply_norm, prev_think_log, base_think_log]` plus a zero-projected 32-d player style embedding $e_p$. An interpretable **tactical-clock gate** $\gamma(s, c) \in (0, 1)$ modulates a 2-layer Pre-LN permutation-equivariant Set Transformer ($d=128$, 4 heads, no positional encoding) plus a direct linear interaction skip on $(\Delta\text{eval}, \Delta W \cdot c_{\text{frac}}, \Delta W \cdot \sigma)$. The output head is **zero-initialized** and bounded ($\Delta\ell = M\tanh(\delta/M)$), guaranteeing exact recovery of Allie 2.2 before training. Logits are normalized over the **full legal vocabulary** using the exact cached tail log-sum-exp.
2. **Personalized Residual Think-Time Head ($g_\phi$):** From the pooled context representation, reranked entropy, and expected $\Delta W$, a zero-initialized residual head predicts Log-Normal parameters $(\mu_t, \log\sigma_t)$ for $\log(1 + t)$, anchored at $\log(1 + \hat{t}_{\text{base}})$. At inference, `simulate_turn()` jointly outputs a move and a clock-clamped think duration.
3. **Sharpness-Weighted Style-Preserving Objective:**
   $$\mathcal{L} = \underbrace{-\log \pi_\theta(a^* \mid s, c)}_{\text{Full-vocab NLL}} + \lambda_{\text{KL}}\,\mathbb{E}\big[(1 - \sigma(s))\,D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{base}})\big] + \lambda_{\text{time}}\,\mathbb{1}_{\text{clk}}\big(\mathcal{L}_{\text{NLL}}^{\text{LN}}(t^*) + 0.25\,\text{SmoothL1}\big) + \lambda_\delta\|\delta\|_2^2$$
   The $(1-\sigma)$ weight allows aggressive tactical overrides in sharp positions while anchoring quiet positional choices to the human prior.

## 3. Data & Chronological Split Protocol
Our player-agnostic pipeline (`src/dataset_prep.py`, driven by `configs/players/*.json`) ingests any player's Lichess account, Chess.com account, and local OTB PGN files. For our initial study on Magnus Carlsen, we fetch `DrNykterstein` (Lichess), `MagnusCarlsen` (Chess.com), and optional `Carlsen.pgn` (OTB, missing-clock-safe). We filter non-standard variants, detect Lichess arena berserk on plies 0–1, drop plies `< 2`, deduplicate games, and apply a **strict game-level chronological 70 / 15 / 15 (train / val / test) split** ordered by UTC timestamp — asserting zero game overlap and $\max(t_{\text{train}}) \le \min(t_{\text{val}}) \le \min(t_{\text{test}})$ — preventing temporal leakage from evolving repertoire and rating drift. An unseen-position audit tracks exact-FEN recurrence.

## 4. Locked Baselines & Ablations
Every model is evaluated on identical held-out test decisions with game-clustered 95% bootstrap CIs:
1. **`base_prior`** — Frozen Allie 2.2 (zero-shot population prior, `search=0`).
2. **`allie_2.2s`** — Frozen Allie 2.2S (population learned search, full-run Colab baseline).
3. **`temp_scaled_prior`** — Scalar temperature calibration over Allie 2.2 logits.
4. **`linear_tactical_fusion`** — Linear residual $\ell_i + \beta\,\Delta\text{eval}_i$ (no clock/context interaction).
5. **`chessoul_no_clock`** — Identical ChesSoul architecture with clock features masked (Maia-3 / Matilda-style clock-blind ablation).
6. **`chessoul_no_kl`** — ChesSoul with $\lambda_{\text{KL}} = 0$ (measuring style drift on quiet moves).
7. **`chessoul_full`** — Full clock-gated, sharpness-KL-regularized reranker + residual think-time head.

## 5. Evaluation Metrics
- **Move Prediction:** Top-1 and Top-3 match accuracy, full-vocabulary cross-entropy (nats), perplexity, and Expected Calibration Error (ECE).
- **Blunder Profile:** Mean centipawn loss (CPL) gap vs. target player, blunder rate ratios (>100 cp and >200 cp), and 4-bin CPL distribution L1 distance (`0–10`, `10–50`, `50–150`, `>150` cp).
- **Stylometric Fidelity:** Quiet-position KL divergence from prior ($\sigma < 0.3$), tactical-override accuracy (when the prior's top-1 move loses ≥50 cp and the player avoids it), and move-class JSD (quiet / capture / check / castling).
- **Time-Trouble Calibration:** Per-bucket accuracy, NLL, CPL gap, and blunder rate across `comfortable (>50%)`, `moderate (20–50%]`, `pressured (5–20%]`, and `critical (≤5%)` clock fractions, plus a **counterfactual clock-injection probe** (`80%` vs `3%` clock on fixed boards).
- **Clock Pacing:** Think-time MAE (s), MedAE (s), log-MAE, Pearson $r$, Spearman $\rho$, Log-Normal NLL, and total predicted-to-actual game time-budget ratio.

## 6. Success Criteria & Next Steps
ChesSoul succeeds if `chessoul_full` statistically improves full-vocab NLL, critical-bucket CPL gap, and think-time MAE over `base_prior`, `linear_tactical_fusion`, and `chessoul_no_clock`, while reducing quiet-position KL drift vs. `chessoul_no_kl`. After running our GPU Colab sweep on Magnus Carlsen, we will generalize across a cohort of diverse grandmasters and club players using the shared `PlayerProfile` interface and automated `final_info.json` evaluation loop.
