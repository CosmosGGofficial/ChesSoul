# Project: ChesSoul — Magnus Carlsen Proof-of-Concept Chess Engine

## Vision & Source of Truth
- **Original User Request (verbatim):** `/home/antigravity/CosmosGGofficial/ChesSoul/.agents/teamwork/ORIGINAL_REQUEST.md`
- **Goal:** Build, train, evaluate, and thoroughly verify the first usable **ChesSoul** proof-of-concept engine that emulates **Magnus Carlsen's** exact playstyle, blunder profile, and clock pacing — combining a frozen **Allie 2.2** prior (`yimingzhang/allie-2.2` via native Rust `allie-fast` on CPU) with candidate-restricted **Stockfish 16** MultiPV tactical features and a trained PyTorch **Style-Preserving Tactical Reranker** + residual Log-Normal think-time predictor — exposed through both a compliant **UCI chess engine** and a **playable local zero-CDN Web UI** verified in headless Chrome (`/browser`), with reusable engineering lessons captured in `docs/lessons_learned.md` (`/learn`).
- **Git Policy:** Clean local commits on `main`; keep `.agents/` strictly out of git commits; **NEVER `git push`**.

---

## Architecture

```text
                    ┌───────────────────────────────────────────┐
                    │  Live Data Sources (Chess.com + Lichess)  │
                    │  MagnusCarlsen (69 archives, 0.1s %clk)   │
                    │  + DrNykterstein (cached/live fallback)   │
                    └─────────────────────┬─────────────────────┘
                                          ▼
                         src/dataset_prep.py  (chronological Parquet)
                                          │
              ┌───────────────────────────┴───────────────────────────┐
              ▼                                                       ▼
  src/priors.py (Allie22Prior via                       Stockfish 16 MultiPV
  rust/allie-fast int8, threads=1/2,                    (4w×1t, K=16, d=10,
  spin=0.0, ~27-44 ms/pos, 843 MiB)                     t=0.06s, Hash=32 MB)
              └───────────────────────────┬───────────────────────────┘
                                          ▼
                     src/features.py (4-worker game-sharded NPZ +
                     cand_moves + feature_manifest.json)
                                          │
                                          ▼
               experiment.py + src/reranker.py + src/metrics.py + plot.py
               (6-model locked eval, epoch-0 baseline, early stopping,
                200-rep game-clustered bootstrap CIs, 4 diagnostic PNGs)
                                          │
                                          ▼
                     artifacts/magnus_carlsen_v1/ (~1.8 MB bundle)
                     ├── chessoul_best.pt (v2.0 self-contained ckpt)
                     ├── final_info.json
                     ├── dataset_manifest.json
                     └── figures/*.png
                                          │
                                          ▼
                    src/engine.py (Thread-safe ChesSoulEngine:
                    ~80-115 ms live move + think-time + telemetry)
                          ┌───────────────┴───────────────┐
                          ▼                               ▼
           src/uci.py (Standard UCI               src/web_app.py + src/static/
           python-chess compliant,                (Stdlib ThreadingHTTPServer,
           instant & simulated pacing)            Zero-CDN SVG Board + Clocks +
                                                  X-Ray + Counterfactual Sandbox +
                                                  Benchmark Viewer)
```

### Key Verified Hardware & Performance Constraints (4-vCPU Xeon, 15 GiB RAM, 84 GiB Disk)
1. **CPU Spin-Barrier Rule (CRITICAL):** Both Rust `allie_fast` (`threads=0/4` is 2.6×–4.3× slower!) AND PyTorch CPU (`torch.set_num_threads(4)` suffers up to 13.8× contention slowdown!) degrade severely on this 4-vCPU VM when using 4 threads per process.
   - **Batch featurization:** Run `4` independent game-sharded worker processes, each pinned (`os.sched_setaffinity`) with `allie_fast(threads=1, spin=0.0, look=None)` + `Stockfish(threads=1, Hash=32MB)`.
   - **Interactive runtime (`src/engine.py`):** Use `allie_fast(threads=2, spin=0.0, look=None)` (or `threads=1`) + `Stockfish(threads=1, Hash=32MB)` + `torch.set_num_threads(1)` → `~80–115 ms/move`.
   - **PyTorch training (`experiment.py`):** Default `torch.set_num_threads(2)` for sequential training (or `threads=1` when parallelizing models) and `batch_size=256`.
2. **Physical Feature Units Invariant (CRITICAL):** Do **NOT** externally z-score input tensors before `StylePreservingTacticalReranker.forward()`; `linear_skip`, `time_mu` (`base_think_log` anchor), and `run_counterfactual_clock_probe` rely on raw physical units. Persist train-split `feature_stats` in checkpoint v2.0 for diagnostics/validation only.

---

## Feature Inventory

Every feature discovered in Step 0 Survey (`explorer_survey_1`, `spec_miner_survey_2`, `explorer_survey_3`) is assigned to a milestone (zero unassigned features):

| # | ID | Feature | Description | Milestone | Source |
|---|----|---------|-------------|-----------|--------|
| 1 | F1 | Allie 2.2 CPU (`rust/allie-fast`) Install & Weight Cache | Reproducible `scripts/install_allie_cpu.sh` installing `huggingface_hub`, `safetensors`, `zstandard`, `allie --no-deps`, and compiling `rust/allie-fast` (`v0.2.0`, `INTERFACE=5`) into `.venv` while preserving `torch==2.16.0+cpu`; verify HF `yimingzhang/allie-2.2` weights and <50 ms warm latency. | M1 | survey_1, survey_2, survey_3 |
| 2 | F2a | `.gitignore` & Git Hygiene | Add `.agents/` to `.gitignore`; keep large raw/processed data & HF caches ignored; allowlist compact `<2 MB` `artifacts/magnus_carlsen_v1/` bundle (or clean metadata+figures). | M1 | survey_1, survey_3 |
| 3 | F2b | Data Ingestion P0/P1 Fixes (`src/dataset_prep.py`) | Guard berserk detection on `source == "lichess"`; fix clockless OTB games polluting `"comfortable"` bucket (`has_clock=False` → `clock_before_sec=None`, `clock_fraction=None`, `bucket="unknown"`); fallback parse Chess.com `ECOUrl` slug into `opening`; Lichess 429 60s wait + `stream=True` + per-source resilience (`continue_on_error`) + raw PGN caching + pre-fetched Parquet merge; support multi-class Chess.com rapid/blitz/bullet sampling. | M1 | survey_1, survey_2 |
| 4 | F2c | `Allie22Prior` P0/P1 Fixes (`src/priors.py`) | Sanitize OTB/multi-stage/berserk TCs to `(int(base), int(inc))` or `None`; pass effective berserk TC; default `threads=1` + support `spin=0.0` / `look=None` direct `allie_fast` fast path for `search==0`; guard `len(moves) <= 1014`, validate `search` set, avoid slow `_clocks()` hallucination when clocks absent; validate prefix reaches `fen` else clean fallback; expose full legal move log-probs for exact `target_outside_logp`. | M1 | survey_1, survey_2 |
| 5 | F2d | Parallel Feature Pipeline Fixes (`src/features.py`) | 4-worker game-sharded multiprocessing (`allie_fast(threads=1, spin=0.0, look=None)` + `Stockfish 16(K=16, d=10, t=0.06, threads=1, Hash=32MB)`); optional `nodes` limit; incremental shard resume; persist `cand_moves` (UCI strings) in NPZ; write `feature_manifest.json` sidecar; exact `target_outside_logp`; clean `eval_scored` handling. | M1 | survey_1, survey_2, survey_3 |
| 6 | F2e | Model, Eval, Training & Plot Fixes (`src/reranker.py`, `src/metrics.py`, `experiment.py`, `plot.py`) | Fix `TemperatureScaler` tail normalization & outside-topK NLL; add epoch-0 validation baseline, early stopping, chunked val forward, `--torch-threads` control (default 2), `feature_manifest.json` reading, and backward-compatible v2.0 `chessoul_best.pt` schema; fix `simulate_turn()` to return `median_think_sec` + clock-reserve guard (`[0.05, min(clock - reserve, 0.45*clock + inc)]`); fix counterfactual `clock_diff_norm` & zero-human `blunder_rate_ratio_*`; clip think-time scatter in `plot.py`; keep `tests/test_experiment.py` fast + add regression unit tests. | M1 | survey_1, survey_3 |
| 7 | F3 | Real-Scale Chronological Magnus Carlsen Dataset | Collect 350–450 real Magnus Carlsen games (~14,000–18,000 decisions) from Chess.com `MagnusCarlsen` (blitz + bullet + rapid across archives, >98% 0.1s clock coverage) + merged Lichess `DrNykterstein` games (preserving `smoke_magnus` Lichess games + live fetch if reachable); strict chronological 70/15/15 split, 0 game overlap, monotone UTC timestamps, ≥60 critical-clock test decisions. | M2 | survey_1, survey_2, survey_3 |
| 8 | F4 | Real Allie 2.2 + Stockfish 16 Feature Caching | Validate 200-position canary, then featurize full Magnus train/val/test Parquet splits via 4-worker game-sharded Rust Allie 2.2 + Stockfish 16 MultiPV (`K=16, d=10, t=0.06`) into `data/processed/magnus_carlsen/features/` with `cand_moves` and `feature_manifest.json`. | M2 | survey_1, survey_2, survey_3 |
| 9 | F5 | Full 6-Model Magnus Training, Locked Eval & PoC Bundle | Train & evaluate all 6 locked models on real Magnus Allie 2.2 + Stockfish features (`experiment.py --mode full`), generate 4 diagnostic PNG plots (`plot.py`), verify quantitative gates, and package self-contained `<2 MB` PoC bundle at `artifacts/magnus_carlsen_v1/`. | M2 | survey_1, survey_3 |
| 10 | F6 | Unified Thread-Safe Runtime Engine (`src/engine.py`) | `ChesSoulEngine.from_checkpoint()` loading v2.0 checkpoint + Rust `Allie22Prior` + live Stockfish 16 (`~80–115 ms/move`); thread-safe `RLock`; handles plies 0–1 (`0.8s` opening pace), clock-reserve guard, custom-FEN graceful fallback, `analyze_position() -> TurnDecision`, `counterfactual_clock_sweep()`, clean resource `close()`. | M3 | survey_1, survey_2, survey_3 |
| 11 | F7 | Authoritative UCI Chess Engine (`src/uci.py`) | `python-chess` (`SimpleEngine.popen_uci`) compliant CLI (`python -m src.uci`): fast `uci`/`uciok` (<200 ms, lazy load on `isready`), flushed stdout, zero log/progress pollution on stdout (`stderr` only), full UCI-valid option table (`ThinkTimeMode`, `Temperature`, `Seed`, `UseStockfishTactics`, `StockfishPath`, `StockfishDepth`, `StockfishTimeMs`, `AllieSearch`, `AllieThreads`, `PlayerElo`, `OpponentElo`, `DefaultTimeControl`, `CheckpointPath`, `UCI_ShowWDL`, `UCI_Opponent`), interruptible background search/sleep (`stop`/`quit`/`go infinite`/`go ponder`/`searchmoves`), `bestmove (none)` on terminal positions, `info` + `info string` telemetry, zero orphan Stockfish processes. | M3 | survey_1, survey_2, survey_3 |
| 12 | F8 | Zero-CDN Playable Local Web UI (`src/web_app.py` + `src/static/*`) | Stdlib `ThreadingHTTPServer` + 100% offline/zero-CDN grandmaster studio UI: inline SVG chess pieces, click-to-move + pointer drag-and-drop, legal highlights, last-move & check cues, promotion modal, White/Black selection, Flip/Undo/Resign/PGN copy & download (`[%clk]`), time controls (`1+0`, `3+0`, `3+2`, `5+0`, `10+0`), temperature slider, dual live clocks with Authentic Magnus Pacing + Instant Mode toggle (`?instant=1`), Live X-Ray Inspector (Allie vs ChesSoul top-K table, Tactical Override badge, Gate $\gamma$ & Sharpness $\sigma$ bars, WDL bar, SVG Log-Normal think-time curve), interactive Clock-Pressure Counterfactual Sandbox slider, Move & Clock Log tab, and Evaluation Results tab (6-model table + 4 real diagnostic PNGs with lightbox). | M4 | survey_1, survey_3 |
| 13 | F9 | E2E Verification (Tiers 1–4), `/browser` Headless Verification, Behavioral Proof & Tier 5 Adversarial Hardening | Independent requirement-driven E2E suite (`tests/e2e/`, `TEST_INFRA.md`, `TEST_READY.md`) covering Tiers 1–4 + Playwright `/usr/bin/google-chrome` headless UI & visual screenshot verification + held-out Magnus behavioral audit + Tier 5 white-box adversarial challenger hardening until zero remaining gaps. | M5 (+ E2E Track) | survey_1, survey_3 |
| 14 | F10 | `/learn` Lessons Learned, README & Clean Local Commits | Author `docs/lessons_learned.md` capturing verified CPU/Allie/Stockfish/data/reranker/browser lessons; update `README.md` with real Magnus results, CPU Allie 2.2 setup, UCI & Web UI instructions; verify clean local commits on `main` (no `.agents/`, no `git push`). | M4 + M5 | survey_1, survey_3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orchestrator Conv ID |
|---|------|-------|--------------|--------|--------------------------|
| M1 | Foundation, Allie 2.2 CPU & Core Fixes | F1, F2a–F2e: `.gitignore`, `scripts/install_allie_cpu.sh`, Allie 2.2 CPU build, P0/P1 fixes across `dataset_prep`, `priors`, `features`, `reranker`, `metrics`, `experiment`, `plot` + regression unit tests | none | IN_PROGRESS | `95f426777029508a4e81dda47c82e476` |
| M2 | Magnus Data, Feature Caching & Training | F3, F4, F5: Fetch 350–450 real Magnus games, 4-worker Allie 2.2 + Stockfish 16 featurization, full 6-model training + 4 plots, package `artifacts/magnus_carlsen_v1/` | M1 | PLANNED | — |
| M3 | Unified Runtime Engine & UCI Interface | F6, F7: `src/engine.py` (`ChesSoulEngine`), `src/uci.py` (compliant UCI engine), `tests/test_engine.py`, `tests/test_uci.py` | M1 | PLANNED | — |
| M4 | Playable Local Web UI & `/learn` Docs | F8, F10: `src/web_app.py`, `src/static/*`, `tests/test_web_app.py`, `docs/lessons_learned.md`, `README.md` | M3 | PLANNED | — |
| E2E | E2E Testing Track (Parallel) | Opaque-box requirement-driven E2E test infra + Tiers 1–4 + `/browser` Playwright suite (`TEST_INFRA.md`, `tests/e2e/*`, `TEST_READY.md`) | none | IN_PROGRESS | `48c1b2543efa2ed037a316080fcede0f` |
| M5 | Final Milestone (E2E Tiers 1–4 + Tier 5 Hardening) | F9, F10 (finalization): Phase 1 sequential Tiers 1→2→3→4 + `/browser` visual verification + live Magnus behavioral report; Phase 2 Tier-5 adversarial coverage hardening; final docs & clean local git commits | M2, M3, M4, E2E (`TEST_READY.md`) | PLANNED | — |

---

## Code Layout & Exclusive Write Ownership

```text
ChesSoul/
├── .gitignore                        # [M1] add .agents/, allowlist artifacts/magnus_carlsen_v1/
├── PROJECT.md                        # [Project Orchestrator] global index (living doc)
├── TEST_INFRA.md                     # [E2E Track] opaque-box test index
├── TEST_READY.md                     # [E2E Track] E2E completion signal
├── README.md                         # [M4 / M5] updated quickstart, real Magnus results, UCI & Web UI
├── experiment.py                     # [M1] epoch-0 baseline, early stopping, threads, v2.0 ckpt
├── plot.py                           # [M1] clock-clipped think-time scatter, empty-curve guard
├── scripts/
│   ├── install_allie_cpu.sh          # [M1] zero-CUDA CPU install of allie + rust/allie-fast
│   └── train_magnus_poc.py           # [M2] reproducible Magnus dataset -> features -> train -> bundle runner
├── src/
│   ├── player_profile.py             # [existing] unchanged contract
│   ├── dataset_prep.py               # [M1] P0/P1 ingestion & clock fixes
│   ├── priors.py                     # [M1] Allie22Prior TC/threads/FEN/1014-ply/exact-tail fixes
│   ├── features.py                   # [M1] 4-worker parallel SF+Allie, cand_moves, feature_manifest.json
│   ├── reranker.py                   # [M1] TemperatureScaler tail fix, simulate_turn median+reserve guard
│   ├── metrics.py                    # [M1] TemperatureScaler outside-topK, counterfactual clock_diff_norm, ratio guard
│   ├── synthetic.py                  # [existing] unchanged
│   ├── engine.py                     # [M3] unified thread-safe ChesSoulEngine
│   ├── uci.py                        # [M3] standard python-chess compliant UCI CLI
│   ├── web_app.py                    # [M4] stdlib ThreadingHTTPServer REST + static app
│   └── static/                       # [M4] zero-CDN interactive UI
│       ├── index.html
│       ├── style.css
│       ├── pieces.js
│       └── app.js
├── docs/
│   ├── proposal.md                   # [existing]
│   ├── related_work.md               # [existing]
│   └── lessons_learned.md            # [M4 / M5] /learn reusable engineering & ML lessons
├── artifacts/
│   └── magnus_carlsen_v1/            # [M2 / M5] compact trained PoC bundle (<2 MB)
│       ├── chessoul_best.pt          # v2.0 checkpoint (~1.3 MB)
│       ├── final_info.json           # 6-model locked eval + bootstrap CIs + probe
│       ├── dataset_manifest.json     # split counts, date range, clock coverage
│       ├── behavioral_report.md      # [M5] qualitative & live Magnus audit
│       └── figures/                  # 4 real trained diagnostic PNGs
├── data/processed/magnus_carlsen/    # [M2] gitignored Parquet + NPZ feature cache
├── results/magnus_allie22/           # [M2] gitignored full training output + test_predictions.npz
└── tests/
    ├── test_dataset_prep.py          # [M1] extended unit & regression tests
    ├── test_priors.py                # [M1] Allie22Prior + HeuristicPrior tests
    ├── test_reranker.py              # [M1] extended unit & regression tests
    ├── test_experiment.py            # [M1] fast verified dry-run test
    ├── test_engine.py                # [M3] ChesSoulEngine unit & integration tests
    ├── test_uci.py                   # [M3] python-chess SimpleEngine UCI tests
    ├── test_web_app.py               # [M4] Web HTTP API & JS syntax tests
    └── e2e/                          # [E2E Track / M5] opaque-box Tiers 1-4 + /browser + Tier 5 tests
```

---

## Interface Contracts

### 1. `src/priors.py` (`Allie22Prior`) ↔ `src/features.py` & `src/engine.py`
- `Allie22Prior(repo_or_path="yimingzhang/allie-2.2", *, search=0, threads=1, spin=0.0, backend="rust", **load_options)`
  - Validates `search in {0, 16, 24, 32, 48, 64, 96, 128, 192, 256}`.
  - Sanitizes `time_control` (supports `None`, `"-"`, `"?"`, `"180"`, `"180+2"`, `"40/5400+30:1800+30"`, `(base, inc)`) into `(int(round(base)), int(round(inc)))` or `None`.
  - When `search == 0` and `backend == "rust"`, may use direct `allie_fast.Engine(model_path, look=None, threads=threads, spin=spin)` (or `Allie.from_pretrained(..., threads=threads)`) to avoid loading `look.safetensors` and avoid `threads=0` spin-barrier stalls.
  - `predict_topk(*, prefix_uci, fen, white_elo, black_elo, time_control, clocks, top_k=16) -> PriorOutput`:
    - Verifies `prefix_uci` replays from `chess.STARTING_FEN` to `fen` (board/turn/castling/ep match) and `len(prefix_uci) <= 1014`. If custom FEN or `>1014` plies, raises `AllieUnsupportedPositionError` (a `ValueError` subclass) OR returns fallback per `fallback_on_unsupported=True` flag (engine handles explicitly and tags `prior_used="heuristic_fallback"`).
    - `PriorOutput` adds optional field `all_move_logprobs: dict[str, float] | None = None` (backward-compatible default `None`) so `features.py` computes exact `target_outside_logp` without uniform tail approximation!
    - Never triggers slow autoregressive `Allie._clocks()` when `clocks` is all-`None` (passes `time_control=None` or handles cleanly without 10× latency spike).

### 2. `src/features.py` ↔ `experiment.py`
- NPZ files preserve all 20 existing arrays AND add `cand_moves: np.ndarray[N, K]` (`<U5` unicode UCI strings, `""` for padded slots).
- Writes `feature_manifest.json` alongside `{player_id}_{split}.npz` containing:
  `{"player_id", "prior_name", "prior_repo", "allie_search", "top_k", "stockfish_enabled", "stockfish_depth", "stockfish_time_limit", "stockfish_nodes", "splits": {"train": int, "val": int, "test": int}, "created_at_utc"}`.
- `experiment.py` reads `feature_manifest.json` when present (never hardcoding `prior_name="allie-2.2"` falsely for heuristic runs).

### 3. Checkpoint Bundle `artifacts/magnus_carlsen_v1/chessoul_best.pt` (Schema v2.0) ↔ `src/engine.py`
Backward-compatible dict saved by `experiment.py`:
```python
{
    "schema_version": "2.0",
    "config": base_rcfg.to_dict(),           # existing key (RerankerConfig)
    "state_dict": full_model.state_dict(),   # existing key
    "metadata": data_meta,                   # existing key (source, prior_name, git_sha, trained_at_utc)
    "player_profile": profile_dict,          # player_id, display_name, default_elo=3200
    "prior_config": {"backend": "allie22", "repo": "yimingzhang/allie-2.2", "search": 0, "top_k": 16},
    "stockfish_config": {"enabled": True, "depth": 10, "time_limit": 0.06, "nodes": None},
    "feature_stats": {
        "cand_names": list(CAND_FEAT_NAMES), "ctx_names": list(CTX_FEAT_NAMES),
        "cand_mean": [...], "cand_std": [...], "ctx_mean": [...], "ctx_std": [...],
        "n_train_rows": int,
    },
    "eval_summary": {
        "primary_summary": ...,
        "counterfactual_clock_probe": ...,
        "split_sizes": ...,
    },
}
```

### 4. `src/engine.py` (`ChesSoulEngine`) ↔ `src/uci.py` & `src/web_app.py`
- `CandidateInfo(move_uci, move_san, prior_prob, reranked_prob, logit_delta, cp_loss, win_prob_loss, is_capture, is_check)`
- `TurnDecision(move_uci, move_san, candidates, wdl, tactical_gate, sharpness, policy_entropy, time_pressure_bucket, base_think_sec, median_think_sec, expected_think_sec, sampled_think_sec, time_mu, time_sigma, expected_cpl, prior_top1_uci, is_tactical_override, prior_used, latency_ms)` (with `.to_dict()` JSON serializer).
- `ChesSoulEngine.from_checkpoint(checkpoint_path, *, prior=None, prior_name="auto", stockfish_path=None, stockfish_depth=None, stockfish_time_limit=None, stockfish_threads=1, use_stockfish=True, allie_threads=2, allie_search=0, player_elo=None, default_opp_elo=3000, device="cpu") -> ChesSoulEngine`
- `engine.analyze_position(*, moves_uci, fen=None, white_elo=None, black_elo=None, base_sec=180.0, inc_sec=0.0, clocks_after_moves=None, clock_before_sec=None, opp_clock_sec=None, prev_think_sec=None, temperature=0.0, reserve_sec=0.3, allowed_moves=None, rng=None) -> TurnDecision`
- `engine.counterfactual_clock_sweep(*, moves_uci, fen=None, ..., clock_values=(180.0, 60.0, 20.0, 4.0)) -> list[dict]`
- `engine.close() -> None` + context manager (`__enter__`/`__exit__`), protected by `threading.RLock`.
- Reserve guard: clamps `median_think_sec`, `expected_think_sec`, `sampled_think_sec` cleanly so `sampled_think_sec <= max(0.05, min(clock_before_sec - reserve_sec, clock_before_sec * 0.45 + inc_sec))` (when `clock_before_sec` is positive). Plies 0–1 default `base_think_sec = 0.8`.

### 5. `src/uci.py` CLI & UCI Protocol Contract
- CLI: `.venv/bin/python -m src.uci [--checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt] [--prior auto|allie22|heuristic] [--no-stockfish] [--temperature 0.0] [--think-time-mode instant|simulated]`
- Stdout hygiene: `flush=True` on every line; `HF_HUB_DISABLE_PROGRESS_BARS=1`; all logging/warnings strictly to `stderr`.
- Handshake: `uci` responds `<200 ms` with `id name ChesSoul Magnus 0.1`, `id author ChesSoul`, UCI-valid options (`ThinkTimeMode`, `Temperature`, `Seed`, `UseStockfishTactics`, `StockfishPath`, `StockfishDepth`, `StockfishTimeMs`, `AllieSearch`, `AllieThreads`, `PlayerElo`, `OpponentElo`, `DefaultTimeControl`, `CheckpointPath`, `UCI_ShowWDL`, `UCI_Opponent`), and `uciok`. Heavy model/Stockfish init deferred to `isready` → `readyok`.
- Search & Timing: Background worker thread with interruptible `threading.Event`; supports `position startpos|fen ... [moves ...]`, `go [wtime btime winc binc movetime depth nodes infinite ponder searchmoves]`, `stop`, `ponderhit`, `ucinewgame`, `quit`. Emits `info depth ... score cp ... wdl w d l pv ...` + `info string think_time_sec=... median_think_sec=... tactical_gate=... sharpness=... expected_cpl=... prior_top1=... override=... prior=...` and `bestmove <uci>` (or **`bestmove (none)`** on terminal checkmate/stalemate).

### 6. `src/web_app.py` REST API & CLI Contract
- CLI: `.venv/bin/python -m src.web_app [--checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt] [--eval-dir artifacts/magnus_carlsen_v1] [--prior auto|allie22|heuristic] [--no-stockfish] [--host 127.0.0.1] [--port 8765]`
- Endpoints:
  - `GET /`, `GET /static/<file>` (zero external CDNs, inline SVG pieces)
  - `GET /api/health`
  - `POST /api/game/new` (`{human_color, base_sec, inc_sec, temperature, opponent_elo, seed}`)
  - `POST /api/game/move` (`{game_id, move_uci, human_think_sec}`) → `{state_after_human, magnus_turn, state_after_magnus}`
  - `POST /api/game/undo` (`{game_id}`)
  - `POST /api/game/resign` (`{game_id}`)
  - `GET /api/game/pgn?game_id=<id>` (standard PGN with `[%clk]`)
  - `POST /api/analyze/counterfactual` (`{game_id, clock_override_sec, base_sec, temperature}`)
  - `GET /api/eval/summary`
  - `GET /api/eval/figures/<name>.png` (strict basename allowlist; path traversal rejected with 400/404)
