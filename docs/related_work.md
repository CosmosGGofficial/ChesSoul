# ChesSoul — Related Work & Verified SOTA Technical Survey

*Last verified: December 26, 2026.*

This document records the verified architectures, input encodings, weight manifests, and published evaluation numbers of the current state-of-the-art human chess modeling systems as of late 2026, motivating **ChesSoul**'s choice of frozen backbone (`yimingzhang/allie-2.2`) and pinpointing the exact research gap.

---

## 1. Comparison Matrix

| System | Venue / Date | Backbone | Params (Active) | History | Clock Input | Think-Time Output | Tactical Search / Rerank | Individual Style | License |
| --- | --- | --- | ---: | --- | :---: | :---: | :---: | :---: | --- |
| **Maia-1** | KDD 2020 | ResNet (per Elo band) | ~2M × 9 | Current | No | No | No | Separate FT (`Maia-Ind.`, ≥5k games) | GPL-3.0 |
| **Maia-2** | NeurIPS 2024 | 5-block CNN + Transformer | ~23.3M | Current | No | No | No | No | MIT/GPL |
| **Maia4All** | TMLR 2026 (`arXiv:2507.21488`) | Prototype-enriched Maia-2 | ~23.3M | 400-pos PMN | No | No | No | **Yes** (128-d emb, ~20 games) | GPL-3.0 |
| **Maia-3 (Chessformer)** | ICLR 2026 (`arXiv:2605.19091`) | Encoder + GAB (8 blocks) | 5M / 23M / 79M | 8 plies | No | No | No | No | AGPL-3.0 |
| **Matilda** | arXiv Jun/Jul 2026 (`arXiv:2606.25176`) | Frozen Maia-3 + Set Transformer | 23M/79M + 1.7M | 8 plies | No | No | **Yes** (UCI top-16, SF/Lc0) | **Yes** (32-d emb, Elo-disentangled) | Open |
| **ChessMimic** | arXiv Jun 2026 (`arXiv:2606.04473`) | 3× Encoder Transformers / 100 Elo | 9M × 42 | Current | Yes (WDL) | **Yes** (MAE 4.10s) | No | No | Open |
| **Otter** | arXiv Aug 2026 (`arXiv:2608.05206`) | Seq. History + Clock Net | 15.3M | 20 moves | Yes | No | No | No | Open |
| **CHSM8** | arXiv Oct 2026 (`arXiv:2610.25356`) | Text-conditioned Transformer (DPO) | 210M | Full game | No | No | No | Prompted text style | Open |
| **Temporal Chessformer** | IEEE GEM 2026 (`arXiv:2611.33106`) | Chessformer + 4 temp. tokens | 23M / 79M | 8 plies + 8-ply tempo | **Yes** | **Yes** (MAE 2.33s) | No | No | Open |
| **Allie 2.2** | HF 2026 (`yimingzhang/allie-2.2`) | MoE Transformer + Mirror GNN | 694M (**140M**) | Full game (≤1,025 tok) | **Yes** | **Yes** (63-bin) | No | No | MIT |
| **Allie 2.2S** | HF 2026 (`yimingzhang/allie-2.2`) | Frozen Allie 2.2 + Tree Net | +5% look + 4L d=384 | Full game | **Yes** | **Yes** (63-bin) | **Yes** (learned tree, ≤256 nodes; 2800 cap) | No | MIT |
| **ChesSoul (ours)** | Proposal (2026) | **Frozen Allie 2.2 + Set Transformer** | 140M active + <1M | Full game | **Yes** | **Yes** (Log-Normal residual) | **Yes** (clock-gated UCI top-16) | **Yes** (KL-preserved + player emb) | MIT |

**Key takeaway:** No existing system jointly combines (a) a full-game, multi-time-control, clock-conditioned human prior (`Allie 2.2`), (b) clock-gated tactical verification from an external UCI engine (`Stockfish`), (c) KL-regularized style preservation for an individual player (without a 2800 Elo cap), and (d) personalized thinking-time pacing prediction.

---

## 2. Primary Foundation Model: `yimingzhang/allie-2.2` & `Allie 2.2S`

- **Source & License:** Yiming Zhang (2026), code at `https://github.com/y0mingzhang/allie`, weights at `https://huggingface.co/yimingzhang/allie-2.2` (commit `ee77a71a062d01f9eaf9b0fd20b0b8d3b15a6026`), MIT license. Follows Original Allie (`arXiv:2410.03893`, ICLR 2025), Allie 2.0, and Allie 2.1 (1.23B params).
- **Architecture:**
  - **Sequence backbone:** 8-block Mixture-of-Experts (MoE) Transformer of width 1536 over the full game's move sequence. In blocks 4–8, each token routes to top-4 of 64 experts plus 1 shared expert.
  - **Board representation:** Paired with a graph network over the 64 board squares oriented to the side to move, built with exact left–right **mirror symmetry** (half of transformer channels are symmetric under file mirroring, half antisymmetric — splitting linear matrices in two and halving weights/FLOPs).
  - **Candidate move head:** Dedicated candidate-move states read their from/to squares and each other, scored over legal moves at the end.
  - **Scale & Latency:** **694M total parameters (~140M active per move, 113M in blocks)**, requiring **0.50 GFLOPs/move** with the game KV-cached. On an AMD EPYC 7763 (12 CPU threads, int8), a policy pass takes **1.8 ms/move** (~1 GB RAM).
- **Exact Input Format (`src/allie/lichess/tokens.py`):**
  - Context limit: `CONTEXT = 1025` tokens (`HEADER = 11` + moves).
  - Header tokens: `[BOS (2348), base_time_id, increment_id, 4 white-Elo digits, 4 black-Elo digits]`.
    - `SECONDS = [0, 15, 30, 45, 60, 90, 120, 180, ..., 10800]` (mapped from token ID 192; `UNK = 2349`).
    - `INCREMENTS = 0..180` (mapped from token ID 10; `None -> 191`).
  - Move vocabulary: sorted queen/knight moves + all underpromotions/queen promotions, starting at `MOVE_START = 378`.
  - Per-ply clock features (`features(k, base, inc, clocks)`): 3 scalars `[mover_clock_sec, opponent_clock_sec, mover_prev_think_sec]` (`-1` if unknown; first move per side does not tick). Without clocks, Allie imputes expected clocks and loses **~0.02 nats** of cross-entropy.
- **Output Heads (`src/allie/lichess/api.py` & `behaviour.py`):**
  - Legal-move probabilities (`moves`: dict of UCI → probability).
  - Outcome head (`wdl`: side-to-move win / draw / loss probabilities).
  - Think-time head: 63-bin categorical distribution with bin centers `CENTRES = np.r_[np.arange(16), 16 * np.exp(np.arange(47) / 7.06)]` seconds.
- **Training Data & Compute:** 60B tokens (114,441 steps × 524,288) spanning Lichess (bullet, blitz, rapid, classical; no ultrabullet/correspondence/bot games; through June/August 2026 excluding July 2026), OTB collections (TWIC, PGN Mentor, Lichess broadcasts), and <1% engine games (CCRL, TCEC). Trained in **21.9 hours on 8× NVIDIA L40S GPUs** (5.89×10¹⁹ FLOPs — **14× less compute** than Allie 2.1's 359 hours / 8.27×10²⁰ FLOPs). Clocks were never hidden during training.
- **Hugging Face Weight Manifest (`yimingzhang/allie-2.2`):**

| File | Size | Purpose |
| --- | ---: | --- |
| `model.safetensors` | 735.7 MB | Base policy/WDL/time weights (int8) for CPU engine & bot |
| `model.pt` | 1.40 GB | BF16 training checkpoint weights (no optimizer state) |
| `look.safetensors` | 64.0 MB | Allie 2.2S search network & size rule (int8) |
| `look.pt` | 109.5 MB | BF16 search network weights |
| `rule.pt` | 1.26 MB | Adaptive search size rule |
| `first.rule.pt` | 1.26 MB | Initial rule used to sample search training positions |
| `strength.json` | 2.7 KB | 8 Stockfish-fitted calibration constants per time control |

- **How `Allie 2.2S` Works:** Freezes Allie 2.2 and adds (1) a size-selection network predicting loss saved by searching 16–256 nodes; (2) a tree builder starting from the top-8 moves evaluated by a lightweight copy of the last 3 dense blocks (+5% weights); and (3) a 4-layer, width-384 tree-reading transformer outputting logit corrections $d(m)$: $p'(m) \propto p(m)\exp(d(m))$. In bot mode, a floor of ≥128 nodes is enforced at Elo ≥1800 (non-bullet) and logits become $p'(m)\propto p(m)\exp((1+a)d(m)+b\cdot u(m))$, where $b$ includes $\exp(\alpha + \beta\cdot\text{rating})$ fitted against Stockfish accuracy/blunder rate (8 constants in `strength.json`).
- **Published Benchmarks (80,000 July 2026 Lichess blitz positions):**

| Model | NLL (nats) | Top-1 Match | GFLOPs/move |
| --- | ---: | ---: | ---: |
| **Allie 2.2S (bot setting)** | **1.1618** | 60.51% | 38.8 |
| **Allie 2.2S (lighter search)** | 1.1619 | **60.54%** | 3.7 |
| **Allie 2.2** | 1.1681 | 60.37% | **0.50** |
| Allie 2.1 | 1.1779 | 60.12% | 2.45 |
| Allie 2.0 | 1.2030 | 59.29% | — |
| Original Allie | 1.2848 | 57.06% | — |
| Maia-3 79M | 1.2269 | 58.80% | 9.23 |
| Maia-3 23M | 1.2475 | 58.34% | — |
| Maia-3 5M | 1.2955 | 56.95% | — |

  - On Allie's 16-cell multi-time-control benchmark (bullet, blitz, rapid, classical × 4 rating bands), Allie 2.2 scores **1.2124 NLL** overall (**1.0475** at 2400+), beating Allie 2.1 in 15/16 cells (September 2026: 1.2150 vs 1.2265).
  - Under Maia-3's own protocol (`ply ≥ 10`, `clk ≥ 30s`, 56,599 positions): Allie 2.2 = **1.1678 NLL / 60.56%** vs Maia-3 79M = **1.2180 NLL / 59.06%**.
  - *Caveat:* Comparison with Maia-3 is not strictly architecture-isolated because Maia-3 is clock-blind, blitz-only, and trained only up to July 2025.
- **Documented Gaps Motivating ChesSoul:**
  1. Training data is sparse above **2800 Lichess Elo** (where super-GMs like Magnus Carlsen play at 3100–3350+).
  2. `strength.json` explicitly **caps rating conditioning at 2800**, and Allie 2.2S notes being slightly too weak at 2600 rapid/classical.
  3. Zero individual personalization — it predicts the *average* human at an Elo bucket rather than a specific player's opening choices, tactical resilience, blunder signature, or clock pacing.
  4. Search-based `Allie 2.2S` uses internal learned tree estimates (no external Stockfish verification) and runs 3.7–38.8 GFLOPs/move; on a single target player's cached dataset, a lightweight tactical reranker over `Allie 2.2` requires <0.01 GFLOPs on top of cached engine scores.

---

## 3. `CSSLab/maia3` (Chessformer)

- **Source & License:** Daniel Monroe, George Eilender, Philip Chalmers, Zhenwei Tang, Ashton Anderson (*Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026, `arXiv:2605.19091`), `https://github.com/CSSLab/maia3`, AGPL-3.0. Weights at `UofTCSSLab/Maia3-{5M,23M,79M}` and `UofTCSSLab/Maia3-ablate-3M`.
- **Architecture:** Encoder-only transformer with **64 square tokens** (no move-sequence attention).
  - Input: current board + 7 history positions (`history=8`, `use_padding=True`), auxiliary planes (en passant, castling, repetition), and two 128-d rating embeddings (`dim_emb=128`, linearly interpolated between Elo 0 and Elo 5000 anchors) concatenated into every square token.
  - Blocks (`num_blocks=8`, `use_rms_norm=True`, `activation="gelu"`, `mlp_ratio=2.0`, `omit_qkv_biases=True`): self-attention augmented with **Geometric Attention Bias (GAB)**, which projects and compresses the board state to dynamically mix `d_3` learned `64×64` per-head attention-bias templates (shared across layers).
  - Heads: bilinear source–destination policy head (4,352 moves) + mean-pooled WDL head.
- **Verified Model Presets (`maia3/model_registry.py`):**

| Preset | HF Repo | `dim_vit` | `num_heads` | `gab_gen_size` | `gab_per_sq` | `gab_inter` | Paper Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `maia3-3m-ablation` | `UofTCSSLab/Maia3-ablate-3M` | 192 | 6 | 64 | 0 | 64 | — |
| `maia3-5m` | `UofTCSSLab/Maia3-5M` | 256 | 8 | 64 | 0 | 64 | 55.4% |
| `maia3-23m` | `UofTCSSLab/Maia3-23M` | 512 | 16 | 128 | 32 | 128 | 56.6% |
| `maia3-79m` | `UofTCSSLab/Maia3-79M` | 1024 | 32 | 128 | 32 | 128 | 57.1% |

- **Strengths & Limitations:** Very compact, interpretable square-token geometry, and strong blitz accuracy (57.1% paper / 58.8% Allie-blitz). However, `include_time_info=False` (strictly **clock-blind**), trained **blitz-only** (Lichess Jan 2023 – Jul 2025, discarding positions after either clock hits <30s), provides **no think-time head**, and loses accuracy above 2600–2800 Elo. Used in ChesSoul as an optional clock-blind ablation prior (`src/priors.py:Maia3Prior`).

---

## 4. `CSSLab/maia4all` (Individual Behavior Modeling)

- **Source & License:** Zhenwei Tang et al. (*Learning to Imitate with Less: Efficient Individual Behavior Modeling in Chess*, TMLR 2026, `arXiv:2507.21488`), `https://github.com/CSSLab/maia4all`, GPL-3.0. Assets at `lilvjosephtang/maia4all`.
- **Architecture & Two-Stage Method:** Built on a self-contained Maia-2 backbone (5 CNN residual blocks + transformer, **~23.3M params**, 1,880-move vocabulary):
  1. **Prototype Enrichment:** Jointly trains backbone + 1,100 prototype player embeddings (128-d).
  2. **Democratization (PMN):** A Prototype Matching Network with `HistoryNorm` classifies prototype identity from 400-position before/after move histories; unseen players are initialized as a top-10 softmax-weighted combination of prototype embeddings and adapted with Adam (plus released L2 anchor `λ=0.01` at `M ∈ {800, 2000}` and frozen Maia-2 population mixing `α ∈ {0.25, 0.5}`).
- **Published Benchmarks (`RESULTS.md`, 110 unseen players × 2,048 test positions):**
  - `M=800` (~20 games): **53.49% acc / 4.1937 PPL** (vs Maia-2: 52.20% / 4.4040).
  - `M=20,000`: **54.19% / 4.0926 PPL**.
  - `M=100,000`: **54.43% / 4.0577 PPL** (+0.26 pp over `Maia4All-Strength`).
- **Limitations:** Clock-blind Maia-2 base, blitz-only, no tactical verification, no think-time prediction, and designed for club/2000+ adaptation rather than super-GM tactical precision.

---

## 5. `Matilda` (Closest Tactical Reranking Precursor)

- **Source:** Jason Carlson (*Matilda: Engine-Agnostic Search with Human Policy Guidance*, `arXiv:2606.25176v3`, Jun–Jul 2026), `https://github.com/GarryChess/matilda-uci`.
- **Architecture:** Frozen Maia-3 (23M default, also evaluated with 79M) proposes top-16 candidate moves. Each candidate token carries: (i) prior stats (logit, rank, gap-to-best, top-choice flag), (ii) 5 engine-agnostic UCI features (scored flag, normalized cp, cp-loss-vs-best, engine rank, engine-top-choice flag; swappable between Stockfish and Lc0), and (iii) a learned 32-d from–to move fingerprint. A global context token encodes compressed Maia-3 logits, pooled hidden state, `8×8` board attention map, `(log(1+base), log(1+inc))`, and an optional 32-d **Elo-disentangled player style embedding** (0.2M params, 10% dropout to generic row 0). A **2-layer, d=128, 8-head Set Transformer (1.7M params, no positional encoding)** outputs residual logit deltas $\delta$ via a **zero-initialized linear head**, scattered into the full 4,352-d legal-move space.
- **Published Benchmarks (1.56M verified-human 2500+ blitz/rapid decisions; BOT/TOS accounts excluded):**
  - Relative NLL gain vs Maia-3 23M: **+0.46%** (2500–2600), **+0.58%** (2600–2700), **+4.26%** (2800–2900), **+11.95%** (2900–3000), **+21.91%** (3000+; Top-1 **61.1% → 68.4%**, blitz-only NLL **+18.47%**).
  - Personal 32-d style embedding adds **+0.41% overall** and **+1.1–1.5%** at GM bands (ridge probe $R^2 = 0.12$ club, $0.16$ 2500+ confirming low Elo leakage).
  - Ablation confirms the gain comes from engine verification (+41% specifically where Maia-3's top choice is tactically refuted) and generalizes across Stockfish and Lc0, as well as Go (KataGo).
  - Crucial empirical finding: unfiltered Lichess 3000+ dumps contain **76–98% BOT/TOS accounts**, reinforcing the importance of verified-human curation (like `DrNykterstein` / `MagnusCarlsen`).
- **How ChesSoul Differs from Matilda:**
  1. **Temporal foundation prior:** Built on clock-conditioned, full-game, all-time-control **`Allie 2.2`** rather than clock-blind blitz-only `Maia-3`.
  2. **Time-pressure tactical gating:** Explicitly conditions reranking on `clock_fraction`, `log_clock_sec`, `sharpness`, and `policy_entropy` via a learned gate $\gamma$, modeling *when* a player abandons calculation under time trouble.
  3. **Style-preserving regularization:** Adds a **sharpness-weighted KL penalty** $(1 - \text{sharpness}) D_{\text{KL}}(\pi_\theta \| \pi_{\text{base}})$ so tactical reranking does not overwrite quiet positional/opening identity.
  4. **Personalized clock pacing:** Jointly predicts a residual **Log-Normal think-time distribution** $(\mu_t, \log\sigma_t)$, enabling full move + pacing simulation.

---

## 6. Recent 2026 Time-Aware & Style-Prompted Models

### 6.1 Temporal Chessformer (Dziwniel & Lu, IEEE GEM 2026)
- **Citation:** *Temporal Conditioning for Human Behavioral Cloning in Chess*, `arXiv:2611.33106` (Nov 24, 2026), `https://github.com/Prof-it/temporal-chess-model`, HF `holymolyyy/temporal-chess-model`.
- **Architecture:** Keeps Chessformer (23M: d=512, 16h, 8b; 79M: d=1024, 32h, 8b) unchanged and adds **4 learned temporal tokens** (time control, own clock, opponent clock, recent 8-ply tempo) plus auxiliary heads for thinking time, WDL, promotion, resignation, and time forfeit (joint loss weights `1.0 / 0.5 / 0.5 / 0.1 / 0.1 / 0.1`).
- **Key Findings:**
  - Step-matched 23M ablation: **+0.73 pp overall** (56.19% vs 55.46%), rising monotonically to **+2.45 pp in critical time trouble (<5% clock)** (59.05% vs 56.61%).
  - Move-quality calibration: reproduces human CPL degradation in time trouble; time-blind twin systematically underestimates CPL by **~15 cp**.
  - Behavioral heads: WDL accuracy **64.9% vs 60.8%**, thinking-time **MAE 2.33s vs 3.45s** (**MedAE 0.94s vs 1.91s**).
  - 79M exceeds released Maia-3 79M by **~4.9 pp** in critical time trouble; **permuting dynamic clock inputs erases 4.3 of those 4.9 pp** (counterfactual clock injection & permutation probes directly adopted in ChesSoul's evaluation harness).
  - Trained on a single RTX 5080 (16 GB). Population-level only; no tactical search or individual player modeling.

### 6.2 Otter (Tarun Kumar S, Aug 2026)
- **Citation:** *Otter: A Time-Aware, History-Conditioned Human Chess AI*, `arXiv:2608.05206`.
- **Summary:** 15.3M-parameter model conditioning on the last 20 moves + clock pressure; trained on 6.1B positions from 117M Lichess rapid games (30 days on 1× T4 GPU). Achieves **55.23% Top-1 / 90.95% Top-5** (peaking at 57.38% in 1900–1999). Rapid-only, population-level, no think-time head or tactical reranking.

### 6.3 ChessMimic (Jun 2026)
- **Citation:** *ChessMimic: Per-Rating Transformer Models for Human Move, Clock, and Outcome Prediction in Online Blitz Chess*, `arXiv:2606.04473`.
- **Summary:** 14 rating bands (100-Elo wide) × 3 independent 9M encoder-only transformers (move, clock, clock-conditioned WDL; 42 checkpoints). Outcome AUC 0.78; clock prediction achieves Pearson $r = 0.41$, Spearman $\rho = 0.50$, MAE 4.10s (trailing Allie's reported $r = 0.70$).

### 6.4 CHSM8 (Ilia Badanin, Oct 2026)
- **Citation:** *CHSM8: A Chess Transformer that Follows Natural-Language Style Prompts*, `arXiv:2610.25356`.
- **Summary:** 210M-parameter transformer pretrained on 1.07B Lichess games, then SFT + DPO tuned with Gemma-generated natural-language style descriptions (including `"You are Magnus Carlsen in his prime"`). Demonstrates strong coarse stylistic control (e.g., queen trades 53%→67%) but lacks clock inputs, think-time prediction, tactical search, and quantitative per-player move-matching fidelity.

### 6.5 Foundational Precursors
- **Maia-1** (McIlroy-Young et al., KDD 2020): Established human move prediction as distinct from engine optimization.
- **Behavioral Stylometry** (McIlroy-Young et al., NeurIPS 2021): Transformer embeddings re-identifying individual chess players from game traces.
- **Maia-Individual** (McIlroy-Young et al., KDD 2022): Per-player fine-tuning (+4–5 pp move matching, but requires ≥5,000 games; underperforms at ≤1,000 games).
- **Original Allie** (Zhang et al., `arXiv:2410.03893`, ICLR 2025): Decoder-only transformer jointly predicting moves, pondering times, and outcomes, with time-adaptive MCTS calibrated to within 49 Elo of human opponents online.
