# ChesSoul

**Style-Preserving Tactical Reranker & Personalized Clock Pacing on top of Allie 2.2**

ChesSoul clones any individual chess player's complete behavioral profile — **what move they choose**, **their blunder profile under pressure**, and **how long they spend thinking** — from public Lichess, Chess.com, and OTB PGN games. Our initial Proof-of-Concept targets **Magnus Carlsen** (`MagnusCarlsen` / `DrNykterstein`).

Active development and backed-up PoC releases live on branch **`alpha`** (portable `<2.1 MiB` bundle at [`artifacts/magnus_carlsen_v1`](artifacts/magnus_carlsen_v1/README.md)).

---

## Live Magnus Carlsen PoC Results (`artifacts/magnus_carlsen_v1`)

Trained on **434 unique real Magnus Carlsen games** (`359` Chess.com + `75` Lichess; `222` blitz + `212` bullet), **18,694 decisions**, **100.0% clock coverage**, strict chronological 70/15/15 split (`train=12,925`, `val=3,073`, `test=2,696` with `87` critical-clock test decisions).

- **Backbone:** Frozen `yimingzhang/allie-2.2` (native Rust `allie-fast` CPU int8, zero CUDA)
- **Tactical engine:** Candidate-restricted Stockfish 16 MultiPV (`depth=8`, `time_limit=0.03s`, 100% candidate coverage)
- **Reranker:** `StylePreservingTacticalReranker` (`316,584` params, schema `v2.0` checkpoint: `1.3 MB`)

| Model | Params | NLL (nats) ↓ | Top-1 ↑ | Top-3 ↑ | CPL Gap | Quiet KL | TT-CPL Err ↓ | Think MAE (s) ↓ | Think Spearman ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_prior` (Allie 2.2) | 316,584 | 0.9407 | 65.91% | 90.99% | +11.04 | 0.0000 | 11.075 | 1.957 | 0.727 |
| `temp_scaled_prior` | 1 | 0.9406 | 65.91% | 90.99% | +10.85 | 0.0001 | 10.870 | 1.957 | 0.727 |
| `linear_tactical_fusion` | 2 | 0.9191 | 67.03% | 91.39% | +1.64 | 0.0107 | 6.095 | 1.957 | 0.727 |
| `chessoul_no_clock` | 316,584 | 0.9089 | 67.99% | 91.58% | +1.79 | 0.0222 | 3.873 | 1.723 | 0.729 |
| `chessoul_no_kl` | 316,584 | 0.9099 | 67.99% | 91.73% | +0.77 | 0.0283 | 3.277 | 1.708 | 0.732 |
| **`chessoul_full`** | **316,584** | **0.9101** | **67.88%** | **91.77%** | **+1.54** | **0.0227** | **3.779** | **1.711** | **0.732** |

Counterfactual clock probe on the exact same held-out positions:
- **`chessoul_full`:** CPL shift (critical 3% − comfortable 80%) = **`+3.71 cp`**, think-time shift (comfortable − critical) = **`+0.15 s`**.
- **`chessoul_no_clock`:** both shifts = **`0.00`**.

Compared to raw Allie 2.2, `chessoul_full` cuts full-vocab NLL by **0.0306 nats**, lifts Top-1 match by **+1.97 pp**, shrinks CPL gap **7×**, reduces think-time MAE by **12.6%**, and trims quiet-position drift by **19.7%** vs. the unregularized `chessoul_no_kl` ablation.

---

## Why Allie 2.2?

As detailed in [`docs/related_work.md`](docs/related_work.md), **`yimingzhang/allie-2.2`** (694M total / 140M active MoE Transformer + mirror-symmetric 64-square GNN, MIT license) is the strongest open human-chess foundation prior as of late 2026:
- **1.1681 NLL / 60.37% Top-1** on Lichess blitz (vs. Maia-3 79M: 1.2269 / 58.80%), and **1.2124 NLL** across bullet, blitz, rapid, and classical.
- Native **clock-conditioned** inputs and a **63-bin think-time head**.
- Gap filled by ChesSoul: Allie 2.2S's `strength.json` calibration stops at **2800 Elo** and models no individual player. ChesSoul adds a lightweight (<1M-param), zero-initialized, **clock-gated Set Transformer tactical reranker** with **sharpness-weighted KL style preservation** and a **residual Log-Normal think-time head** (see [`docs/proposal.md`](docs/proposal.md)).

---

## Play Against Magnus Right Now

### 1. Setup (Zero-CUDA CPU + Allie 2.2 Rust)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
sudo apt-get install -y stockfish
bash scripts/install_allie_cpu.sh   # installs allie + rust/allie-fast (--no-deps, preserves CPU torch)
```

### 2. Zero-CDN Local Web UI (Grandmaster Studio)

```bash
.venv/bin/python -m src.web_app \
  --checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt \
  --eval-dir artifacts/magnus_carlsen_v1 \
  --host 127.0.0.1 --port 8765
```

Features: inline SVG chess pieces (zero CDNs), click & drag-and-drop moves, promotion picker, White/Black selection, dual live clocks with **Authentic Magnus Pacing** (and Instant toggle / `?instant=1`), **Allie vs. ChesSoul X-Ray Inspector** (top-K reranking table, Tactical Gate γ, Sharpness σ, WDL bar, inline SVG Log-Normal think-time curve), **Counterfactual Clock Sandbox** slider, PGN export with `[%clk]`, Move Log, and Evaluation Results tab with 4 diagnostic PNGs + lightbox.

### 3. UCI Chess Engine (Nibbler, CuteChess, Arena, En Croissant, `python-chess`)

```bash
.venv/bin/python -m src.uci \
  --checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt \
  --think-time-mode instant
```

Supports 15 UCI options including `ThinkTimeMode` (`instant` | `simulated`), `Temperature` (`0.0` greedy to `3.0`, default `0.6`), `Seed`, `UseStockfishTactics`, `AllieSearch`, `PlayerElo`, `OpponentElo`, `DefaultTimeControl`, `UCI_ShowWDL`, and `UCI_Opponent`, plus interruptible `stop`, `ponderhit`, `go infinite`, `go ponder`, and `searchmoves`.

---

## Reproducing Training & Tests

```bash
# Reproducible end-to-end Magnus Carlsen PoC pipeline (resumable chunked featurization)
.venv/bin/python scripts/train_magnus_poc.py \
  --max-chesscom 360 --max-lichess 60 --workers 4 \
  --depth 8 --time-limit 0.03 --torch-threads 2 --batch-size 256 --epochs 12

# Unit tests
.venv/bin/pytest tests/test_*.py -v

# 4-tier opaque-box E2E test suite
.venv/bin/python tests/e2e/run_e2e.py --tier 1
.venv/bin/python tests/e2e/run_e2e.py --tier 2
.venv/bin/python tests/e2e/run_e2e.py --tier 3
.venv/bin/python tests/e2e/run_e2e.py --tier 4
```

Key engineering takeaways (CPU `spin=0.0`, queue-worker Stockfish teardown, OpenMP `threads=2, bs=256` 6.8× speedup, berserk gating, legal en-passant comparison, zero-CDN/UCI hygiene) are documented in [`docs/lessons_learned.md`](docs/lessons_learned.md).

---

## Cloning Any Player (Full GPU Run via Colab)

Open [`notebooks/chessoul_colab.ipynb`](notebooks/chessoul_colab.ipynb) in Google Colab (T4 / L4 / A100 GPU), edit the `#@param` form (`PLAYER_ID`, `LICHESS_USERNAMES`, `CHESSCOM_USERNAMES`, optional uploaded OTB PGN), and run all cells to scale to 5,000+ games.

## Repository Layout

```text
ChesSoul/
├── artifacts/magnus_carlsen_v1/   # Compact portable v1 PoC bundle (2.06 MiB)
├── configs/                       # Default hyperparameters & PlayerProfile JSONs
├── docs/                          # proposal.md, related_work.md, lessons_learned.md
├── notebooks/chessoul_colab.ipynb # Turnkey GPU Colab notebook
├── scripts/
│   ├── install_allie_cpu.sh       # Zero-CUDA Allie 2.2 + rust/allie-fast installer
│   └── train_magnus_poc.py        # End-to-end resumable PoC runner & packager
├── src/
│   ├── player_profile.py          # Generalized PlayerProfile & alias matching
│   ├── dataset_prep.py            # Lichess + Chess.com + OTB PGN -> Parquet splits
│   ├── priors.py                  # Allie22Prior, Maia3Prior, HeuristicPrior
│   ├── features.py                # Resumable queue-worker Allie + Stockfish caching
│   ├── reranker.py                # StylePreservingTacticalReranker & ChesSoulLoss
│   ├── metrics.py                 # Locked eval suite & counterfactual clock probe
│   ├── engine.py                  # Thread-safe ChesSoulEngine runtime wrapper
│   ├── uci.py                     # python-chess compliant UCI server
│   ├── web_app.py                 # Zero-CDN stdlib ThreadingHTTPServer Web UI
│   └── static/                    # index.html, style.css, pieces.js, app.js
├── tests/                         # Unit tests + 4-tier E2E & Playwright suite
├── experiment.py                  # Locked 6-model eval harness -> final_info.json
└── plot.py                        # Diagnostic figure generator (4 PNGs)
```

## License

MIT License (see individual upstream model licenses in [`docs/related_work.md`](docs/related_work.md)).