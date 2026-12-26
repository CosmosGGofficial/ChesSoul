# ChesSoul Engineering & ML Lessons Learned

This note captures concrete, verified engineering and research lessons discovered while building and running the **ChesSoul** Magnus Carlsen Proof-of-Concept on a 4-vCPU, CPU-only Linux host with real **Allie 2.2** (`yimingzhang/allie-2.2`, native Rust `allie-fast`) and **Stockfish 16**.

## 1. CPU Thread Contention, Spin Barriers & Resumable Chunked Featurization

- **Symptom:** Running multi-process Allie 2.2 inference across 4 workers with default thread/spin settings stalls workers on spin-wait barriers and exhausts CPU cores. Similarly, monolithic per-split worker payloads lose 100% of progress if a long-running featurization job hits a 10-minute wall-clock command timeout (observed when 12,925 train rows ran inside 4 uncheckpointed shards).
- **Fix:**
  - Always initialize `allie_fast.Engine` with `threads=1, spin=0.0, look=None` inside multi-process workers ([`src/priors.py`](src/priors.py)). Single-threaded CPU latency dropped to ~27–46 ms/move with zero barrier starvation.
  - Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1` in subprocess launchers ([`tests/e2e/run_e2e.py`](tests/e2e/run_e2e.py), [`tests/e2e/browser_e2e.py`](tests/e2e/browser_e2e.py)).
  - Partition featurization by game (`chunk_games=10` sorted by `ply` for Allie KV-cache locality), initialize Allie 2.2 + Stockfish once per worker process using explicit `spawn` `multiprocessing.Process` + `Queue` workers (NOT `ProcessPoolExecutor`), write each completed chunk atomically (`tmp.npz` → `os.replace`) under `.chunks/`, and close Stockfish via `StockfishAnnotator.close()` inside each worker's `finally` block **before** interpreter shutdown (calling `python-chess`'s `SimpleEngine.quit()` inside an `atexit` handler deadlocks `ProcessPoolExecutor.__exit__`). Keep a non-blocking `os.kill(pid, SIGTERM)` fallback in `atexit` strictly for abnormal exits.
  - Add `--splits` and `--max-chunks` CLI filtering with manifest merging so `val`, `test`, and `train` can run in separate bounded commands while maintaining a unified `feature_manifest.json`.
  - **PyTorch CPU OpenMP thrashing benchmark** (12,925 Magnus rows, `d_model=128`, `n_layers=2` on 4 vCPUs):
    - `threads=4, bs=128`: `75.62 s/epoch` (severe barrier thrashing)
    - `threads=1, bs=256`: `17.25 s/epoch`
    - `threads=2, bs=256`: **`11.14 s/epoch`** (**6.8× faster** than 4 threads)
    Always benchmark `torch_threads` on small Transformer batches instead of defaulting to `nproc`.
- **Rule of thumb:** Never run monolithic multi-minute CPU feature jobs without atomic game-chunk checkpointing, explicit queue-worker teardown, and flushed progress logs.

## 2. Candidate-Restricted Stockfish 16 MultiPV & Subprocess Hygiene

- **Path discovery:** On Ubuntu/Debian and Google Colab, `apt-get install stockfish` installs the binary at `/usr/games/stockfish`, which is often **off** non-login `PATH`. `shutil.which("stockfish")` silently returns `None`. Always fall back across `/usr/games/stockfish`, `/usr/local/bin/stockfish`, and `/usr/bin/stockfish` via `find_stockfish_binary()` ([`src/features.py`](src/features.py)).
- **Depth vs. latency sweet spot:** Benchmarking 60 real Magnus validation positions across Stockfish 16 MultiPV settings (all top-16 candidates plus the played move) showed:
  - `depth=10, time_limit=0.06`: 70.3–76.1 ms/row, coverage `1.0000`, sharpness std `0.2362`
  - `depth=9, time_limit=0.04`: 50.1 ms/row, coverage `1.0000`, sharpness std `0.2326`
  - `depth=8, time_limit=0.03`: ~43.6–44.9 ms/row, coverage `1.0000`, sharpness std `0.2368`–`0.2454`
  Using `depth=8, time_limit=0.03` cuts Stockfish annotation time by ~38% with **100.0% candidate coverage** and preserved sharpness variance.
- **Process cleanup:** Always register `atexit` shutdown (`engine.close()`) for `StockfishAnnotator` and `ChesSoulEngine` ([`src/engine.py`](src/engine.py)) using `WeakSet` tracking so interrupted workers, UCI sessions, or HTTP servers never leave orphaned Stockfish processes behind.

## 3. Zero-CUDA Allie 2.2 CPU (`allie-fast`) Installation

- **Pitfall:** Upstream `allie/pyproject.toml` pins `torch==2.10.*` targeting a CUDA wheel index (`pytorch-cu128`). A naive `pip install` drags in gigabytes of NVIDIA/CUDA/triton wheels and breaks CPU-only hosts.
- **Fix:** Preserve the existing CPU-only PyTorch wheel (`torch==2.16.0+cpu`), then install `allie` (pinned commit) and the native Rust extension `rust/allie-fast` with `--no-deps`, plus minimal runtime dependencies (`huggingface-hub`, `safetensors`, `zstandard`). This reproducible, non-interactive, `sudo`-free recipe is captured in [`scripts/install_allie_cpu.sh`](scripts/install_allie_cpu.sh).
- **Clockless speedup:** Passing `time_control=None` to Allie when all prefix clocks are missing skips its slow autoregressive `_clocks()` imputation (~10× faster on clockless OTB games).

## 4. Live Chess.com + Lichess Ingestion & Data Integrity

- **Lichess rate limits & Arena berserk:** `/api/user/{username}` frequently hits HTTP 429 on shared egress IPs, whereas `/api/games/user/{username}?clocks=true` succeeds reliably with `RequestException` warn-and-continue resilience. Arena **berserk** (halving base clock and zeroing increment) must be detected **only** when `source == "lichess"` — never on Chess.com or OTB games ([`src/dataset_prep.py`](src/dataset_prep.py)).
- **Clockless OTB purity:** When `has_clock` is `False`, all clock-derived columns (`clock_before_sec`, `clock_after_sec`, `opp_clock_sec`, `clock_fraction`) must stay null/NaN and `time_pressure_bucket` must stay strictly `"unknown"` so unclocked classical games never contaminate time-trouble calibration.
- **Chess.com quirks:** Filter strictly for `rules == "chess"`, parse decimal `%clk` timestamps, and fall back to the `ECOUrl` slug when standard PGN `Opening` headers are omitted.
- **Legal en-passant comparison:** In `python-chess`, `board.ep_square` can be set after `1. e4` (`e3`) even when no legal en-passant capture exists, while `chess.Board(fen).ep_square` normalizes it to `None`. Always compare `ep_square if has_legal_en_passant() else None` during position validation ([`src/priors.py`](src/priors.py), [`src/engine.py`](src/engine.py)).
- **Chronological splits:** Always split strictly by game-level UTC timestamps (70/15/15) with zero shared `game_id` across splits and deduplicated online seed merges ([`scripts/train_magnus_poc.py`](scripts/train_magnus_poc.py)).

## 5. Physical-Unit Features, Exact Tail Log-Prob & Counterfactual Probes

- **Preserve raw physical units:** Avoid blind z-scoring on candidate/context features inside runtime inference; store `feature_stats` for diagnostics in schema `v2.0` checkpoints while keeping `clock_fraction`, `delta_eval`, `win_prob_loss`, and `sharpness` in interpretable physical units so training and live inference match identically.
- **Counterfactual consistency:** When probing the same board under an overridden clock (e.g., 180s → 3s), update **`clock_diff_norm` (index 5)** consistently alongside `clock_fraction` (index 2) and `log_clock_sec` (index 3) ([`src/metrics.py`](src/metrics.py)).
- **Exact full-vocabulary NLL & KL:** Cache `target_outside_logp` directly from `prior_out.all_move_logprobs` and combine top-K probabilities with `tail_logsumexp` so targets outside top-16 are scored without approximation bias ([`src/reranker.py`](src/reranker.py)).
- **Clock-reserve safety:** In live simulation and counterfactual checks at sub-second clocks (e.g., 0.5s with 0.3s reserve), clamp predicted, median, and sampled think times to `[0.05, min(clock - reserve, 0.45 * clock + inc)]` (or `[0, clock]` when `clock <= 0.05`).
- **Epoch-0 validation baseline:** Always record epoch-0 validation loss so temperature scaling and reranker checkpoints cannot silently regress below `base_prior`.

## 6. Zero-CDN Web UI, UCI Stdout Hygiene & Browser Verification

- **UCI stdout purity:** Set `HF_HUB_DISABLE_PROGRESS_BARS=1` and `TOKENIZERS_PARALLELISM=false` before importing ML libraries in [`src/uci.py`](src/uci.py), log diagnostics exclusively to `stderr`, defer heavy Allie/Stockfish loading until `isready` (fast `<200 ms` `uci` → `uciok` handshake), declare `Temperature` as `type string` (UCI `spin` is integer-only), reset `_prev_think_sec` on `Seed` changes or non-prefix `position` updates, and use an interruptible background thread for `stop`, `ponderhit`, `go infinite`, and simulated think-time delays.
- **Zero-CDN inline SVG UI & security:** Render chess pieces as inline `<svg>` strings in `src/static/pieces.js` (zero external font/image/CDN URLs), guard `/static/` and `/api/eval/figures/` against path traversal (`..`, `%2e`, `%2f`, `%5c`, `\`) using raw-path inspection **plus** strict filename allowlists in [`src/web_app.py`](src/web_app.py), and verify JS syntax with `node --check`.
- **Headless Chrome / Playwright checks:** Validate 1440×900 and 1280×800 layouts for zero horizontal overflow, zero console/page/HTTP errors, zero external requests, working click and pointer drag-and-drop moves (with double-click lock during in-flight requests), anti-spoiler authentic pacing reveal, counterfactual slider updates, and all 4 PNG figures loaded cleanly via [`tests/e2e/browser_e2e.py`](tests/e2e/browser_e2e.py).
- **W3C SVG XMLNS trap:** Automated zero-CDN grep checks should ignore the inert XML namespace URI `http://www.w3.org/2000/svg` inside inline `<svg>` elements while still rejecting all external HTTP/HTTPS resource loads.
