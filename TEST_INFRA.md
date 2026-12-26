# ChesSoul E2E Test Infrastructure (`TEST_INFRA.md`)

This document describes the opaque-box, 4-tier end-to-end (E2E) verification suite under `tests/e2e/` that validates the ChesSoul Magnus Carlsen Proof-of-Concept from raw data ingestion through Allie 2.2 CPU inference, Stockfish 16 annotation, training/evaluation gates, UCI compliance, zero-CDN Web UI REST APIs, and headless Chrome Playwright automation.

## Architecture & Tiers

| Tier | Marker | Scope | Runner Command |
| :--- | :--- | :--- | :--- |
| Tier 1 | `tier1` | Feature coverage across `F1`–`F10` (5+ tests per feature, >=50 total) | `.venv/bin/python tests/e2e/run_e2e.py --tier 1` |
| Tier 2 | `tier2` | Boundary, corner, negative, and security edge cases across `F1`–`F10` (>=50 total) | `.venv/bin/python tests/e2e/run_e2e.py --tier 2` |
| Tier 3 | `tier3` | Pairwise cross-feature interactions (`F1×F2c`, `F3×F4`, `F4×F5`, UCI×Engine×Web, etc.) | `.venv/bin/python tests/e2e/run_e2e.py --tier 3` |
| Tier 4 | `tier4` | Full real-world scenarios (`T4-S1`–`T4-S6`: PoC audit, live 3+0 blitz UCI match, rapid/critical reserve progression, REST session, `/browser` E2E, docs/git hygiene) | `.venv/bin/python tests/e2e/run_e2e.py --tier 4` |
| Self-test | `self_test` | Infrastructure sanity checks for test helpers and guards | `.venv/bin/python tests/e2e/run_e2e.py --tier self-test` |

## Feature Traceability (`F1`–`F10`)

- **`F1`**: Zero-CUDA Allie 2.2 CPU (`rust/allie-fast`, `scripts/install_allie_cpu.sh`) installation, latency, and conditioning sensitivity.
- **`F2`**: Core pipeline hardening (`src/dataset_prep.py`, `src/priors.py`, `src/features.py`, `src/reranker.py`, `src/metrics.py`).
- **`F3`**: Real-scale chronological Magnus Carlsen dataset (`data/processed/magnus_carlsen/`).
- **`F4`**: Resumable Allie 2.2 + Stockfish 16 feature caching (`data/processed/magnus_carlsen/features/`).
- **`F5`**: Locked 6-model training, ablations, counterfactual clock probe, 4 PNG figures, and compact `<5 MB` PoC bundle (`artifacts/magnus_carlsen_v1/`).
- **`F6`**: Thread-safe `ChesSoulEngine` runtime wrapper (`src/engine.py`).
- **`F7`**: `python-chess`-compliant UCI engine server (`src/uci.py`).
- **`F8`**: Zero-CDN stdlib Web UI & REST API (`src/web_app.py`, `src/static/`).
- **`F9`**: Headless Chrome visual & interactive browser tests (`tests/e2e/browser_e2e.py`) and live behavioral sanity.
- **`F10`**: Documentation (`docs/lessons_learned.md`, `README.md`), CLI ergonomics, and Git hygiene (`alpha`/`main`, zero `.agents/`, zero secrets, zero large artifacts).

## Environment Controls

`tests/e2e/run_e2e.py` forces deterministic single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), disables HuggingFace progress bars (`HF_HUB_DISABLE_PROGRESS_BARS=1`), and supports optional overrides:

- `--feature F1..F10` — run one feature slice.
- `--checkpoint`, `--eval-dir`, `--data-dir` — point at an alternate PoC bundle or dataset.
- `--prior heuristic` / `--no-stockfish` — fast offline smoke runs without Allie/Stockfish weights.
- `--screenshot-dir <dir>` — persist headless Chrome screenshots from `browser_e2e.py`.
- `--collect-only` — verify strict marker collection without running tests.

## Helpers (`tests/e2e/helpers/`)

- `browser_runner.py` — launches standalone `tests/e2e/browser_e2e.py` using Playwright Chrome.
- `chess_fixtures.py` — canonical FENs (forced move, promotion, en passant, castling, free queen, quiet endgame, back-rank mate) and move sequences.
- `guards.py` — PNG header/dimension validation, zero-CDN enforcement, PGN `[%clk]` parser, reserve-guard assertion, and artifact checks.
- `proc_hygiene.py` — tagged subprocess environments and leaked Stockfish process detection.
- `uci_client.py` — raw UCI subprocess client + `python-chess` `SimpleEngine` helper with stdout hygiene validation.
- `web_server.py` — managed ephemeral `src.web_app` server fixture and raw `http.client` traversal probe helper.
