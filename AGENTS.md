# ChesSoul Engineering Rules (`AGENTS.md`)

These user-approved engineering rules apply to all future sessions working in this repository (distilled from verified findings in [`docs/lessons_learned.md`](docs/lessons_learned.md)).

## 1. Debian / Colab Stockfish Binary Discovery
- On Ubuntu/Debian and Google Colab, `apt-get install stockfish` installs to `/usr/games/stockfish`, often off non-login `PATH` (`shutil.which("stockfish")` returns `None`).
- Always resolve Stockfish via `find_stockfish_binary()` in [`src/features.py`](src/features.py) checking explicit path, `PATH`, `/usr/games/stockfish`, `/usr/local/bin/stockfish`, and `/usr/bin/stockfish`.

## 2. Zero-CUDA `allie` + Native Rust `allie-fast` Installation & Inference
- Upstream `allie/pyproject.toml` pins CUDA PyTorch (`torch==2.10.*` on `pytorch-cu128`).
- On CPU-only hosts, preserve existing CPU-only PyTorch and install `allie` and `rust/allie-fast` with `--no-deps` (see [`scripts/install_allie_cpu.sh`](scripts/install_allie_cpu.sh)), plus minimal runtime dependencies (`huggingface-hub`, `safetensors`, `zstandard`).
- Always initialize multi-process workers with `threads=1, spin=0.0, look=None` to eliminate spin-barrier CPU starvation.
- Pass `time_control=None` to Allie when all prefix clocks are missing to skip slow autoregressive `_clocks()` imputation.

## 3. `python-chess` Safe Worker Teardown, Chunk Checkpointing & CPU Batch Tuning
- Never call `chess.engine.SimpleEngine.quit()` inside an `atexit` handler in `ProcessPoolExecutor` workers (deadlocks `ProcessPoolExecutor.__exit__()`).
- Use explicit `spawn` `multiprocessing.Process` + `Queue` workers that call `StockfishAnnotator.close()` inside each worker's `finally` block **before** interpreter shutdown; keep only a non-blocking `os.kill(pid, SIGTERM)` fallback in `atexit` for abnormal exits.
- Persist resumable atomic game-chunk checkpoints (`.chunks/*.tmp.npz` → `os.replace`) and keep `--splits` and `--max-chunks` flags so long CPU featurization jobs stay well below wall-clock command timeouts.
- On 4-vCPU hosts with small Transformer batches (`d_model=128`, `n_layers=2`), benchmark `torch.set_num_threads` instead of defaulting to `nproc` (`threads=4, bs=128` thrashed at `75.62 s/epoch` vs. `threads=2, bs=256` at **`11.14 s/epoch`** — 6.8× faster).

## 4. `python-chess` Legal En-Passant & Deterministic Stockfish Caching
- Compare `board.ep_square if board.has_legal_en_passant() else None` when validating position equality across FEN round-trips (after `1. e4`, `board.ep_square` can be set while `chess.Board(fen).ep_square` is `None`).
- Wall-clock `Limit(time=...)` makes repeated Stockfish evaluations slightly non-deterministic; cache candidate scores in a bounded LRU dict keyed by `(board.epd(), tuple(sorted(candidates)))` inside [`src/engine.py`](src/engine.py).

## 5. Chess Data Ingestion Hygiene (Lichess + Chess.com + OTB)
- Lichess `/api/user/{u}` frequently returns HTTP 429 on shared egress IPs while `/api/games/user/{u}?clocks=true` succeeds reliably with warn-and-continue resilience.
- Detect Arena berserk **only** when `source == "lichess"` — never on Chess.com or OTB games.
- When `has_clock` is `False` (e.g., clockless OTB), keep all clock-derived columns null/NaN and `time_pressure_bucket == "unknown"` so unclocked games never pollute time-trouble calibration.
- On Chess.com, filter strictly for `rules == "chess"`, parse decimal `%clk`, and fall back to `ECOUrl` slugs when `Opening` headers are omitted.

## 6. UCI Protocol & Zero-CDN Browser UI Hygiene
- In [`src/uci.py`](src/uci.py): set `HF_HUB_DISABLE_PROGRESS_BARS=1` and `TOKENIZERS_PARALLELISM=false` before ML imports, defer heavy model/Stockfish loading until `isready`, log diagnostics exclusively to `stderr`, declare float `Temperature` as `type string`, reset `_rng` on `ucinewgame`, and reset `_prev_think_sec` on `Seed` changes or non-prefix `position` updates (since `python-chess` may deduplicate `setoption`).
- In [`src/web_app.py`](src/web_app.py) and `src/static/`: render pieces as inline `<svg>` strings, include an inline SVG `<link rel="icon">` **and** serve `204 No Content` on `GET /favicon.ico`, ignore the inert `http://www.w3.org/2000/svg` namespace in zero-CDN audits, check raw request paths for traversal (`..`, `%2e`, `%2f`, `%5c`, `\`, `\x00`) before parsing, and enforce strict basename allowlists on `/static/` and `/api/eval/figures/`.

## Branch & Artifact Hygiene
- Commit and push incremental progress on branch **`alpha`** (or `main` when merging).
- Never commit `.agents/`, `.venv/`, `data/processed/`, `results/`, secrets, or files `>5 MB`.
- Keep portable release bundles under `artifacts/magnus_carlsen_v1/` compact (`<5 MB`, target `~2 MB`).
