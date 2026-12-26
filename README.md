# ChesSoul

**Style-Preserving Tactical Reranker & Personalized Clock Pacing on top of Allie 2.2**

ChesSoul clones any individual chess player's complete behavioral profile — **what move they choose**, **their blunder profile under pressure**, and **how long they spend thinking** — from public Lichess, Chess.com, and OTB PGN games. Our initial benchmark player is **Magnus Carlsen** (`DrNykterstein` / `MagnusCarlsen` / OTB).

---

## Why Allie 2.2?

As detailed in [`docs/related_work.md`](docs/related_work.md), **`yimingzhang/allie-2.2`** (694M total / 140M active MoE Transformer + mirror-symmetric 64-square GNN, MIT license) is the strongest open human-chess foundation prior as of late 2026:
- **1.1681 NLL / 60.37% Top-1** on Lichess blitz (vs. Maia-3 79M: 1.2269 / 58.80%), and **1.2124 NLL** across bullet, blitz, rapid, and classical.
- Native **clock-conditioned** inputs and a **63-bin think-time head**.
- Gap filled by ChesSoul: Allie 2.2S's `strength.json` calibration stops at **2800 Elo** and models no individual player. ChesSoul adds a lightweight (<1M-param), zero-initialized, **clock-gated Set Transformer tactical reranker** with **sharpness-weighted KL style preservation** and a **residual Log-Normal think-time head** (see [`docs/proposal.md`](docs/proposal.md)).

---

## Repository Structure

```text
ChesSoul/
├── configs/
│   ├── default_experiment.json       # Locked model/training hyperparameters
│   └── players/
│       └── magnus_carlsen.json       # Generalized PlayerProfile (swap for anyone)
├── docs/
│   ├── related_work.md               # Verified SOTA survey (Allie 2.2, Maia-3, Maia4All, Matilda, 2026 time-aware)
│   └── proposal.md                   # 1-page research proposal & evaluation spec
├── src/
│   ├── player_profile.py             # PlayerProfile dataclass & online/OTB alias matching
│   ├── dataset_prep.py               # Lichess + Chess.com + OTB PGN -> typed chronological Parquet splits
│   ├── priors.py                     # Allie22Prior, Maia3Prior, HeuristicPrior
│   ├── features.py                   # Candidate-restricted Stockfish MultiPV + NPZ caching
│   ├── reranker.py                   # StylePreservingTacticalReranker, ChesSoulLoss, baselines
│   ├── metrics.py                    # 5-family locked eval suite + counterfactual clock probe
│   └── synthetic.py                  # Synthetic super-GM dataset for fast CPU dry-runs
├── tests/
│   ├── fixtures/sample_otb.pgn       # OTB fixture (multi-stage TC, partial date, custom FEN filter)
│   ├── test_dataset_prep.py
│   ├── test_reranker.py
│   └── test_experiment.py
├── notebooks/
│   └── chessoul_colab.ipynb          # Turnkey GPU notebook (Colab `#@param` form for any player)
├── experiment.py                     # Locked 6-model eval harness -> final_info.json
├── plot.py                           # Headless matplotlib generator (4 diagnostic PNGs)
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart (Local CPU)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
sudo apt-get install -y stockfish  # optional for sample mode; required for full mode

# 1. Run unit tests
.venv/bin/pytest -v

# 2. Fetch 50 live games for Magnus Carlsen (or pass your own --lichess / --chesscom / --otb-pgn)
.venv/bin/python -m src.dataset_prep \
  --profile configs/players/magnus_carlsen.json \
  --max-lichess 25 --max-chesscom 25 \
  --out-dir data/smoke_magnus

# 3. Run locked 6-model CPU dry-run + diagnostic plots
.venv/bin/python experiment.py --mode dry-run --out-dir results/dry_run
.venv/bin/python plot.py --info results/dry_run/final_info.json --out-dir results/dry_run/figures

# 4. Run end-to-end sample check on real Parquet splits
.venv/bin/python experiment.py --mode sample --data-dir data/smoke_magnus --out-dir results/smoke_sample --epochs 5
```

---

## Cloning Any Player (Full GPU Run via Colab)

Open [`notebooks/chessoul_colab.ipynb`](notebooks/chessoul_colab.ipynb) in Google Colab (T4 / L4 / A100 GPU), edit the `#@param` form (`PLAYER_ID`, `LICHESS_USERNAMES`, `CHESSCOM_USERNAMES`, optional uploaded OTB PGN), and run all cells. The notebook:
1. Clones ChesSoul, installs Stockfish + dependencies + `y0mingzhang/allie` (`yimingzhang/allie-2.2`).
2. Fetches chronological train/val/test Parquet splits via `src/dataset_prep.py`.
3. Caches frozen Allie 2.2 + Stockfish MultiPV features via `src/features.py`.
4. Runs `experiment.py --mode full` and `plot.py`, outputting `final_info.json`, `chessoul_best.pt`, and 4 diagnostic figures.
5. Demonstrates joint move + think-time simulation via `simulate_turn()` under ample vs. critical clocks.

## License

MIT License (see individual upstream model licenses in `docs/related_work.md`).