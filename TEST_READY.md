# ChesSoul E2E Test Readiness (`TEST_READY.md`)

The opaque-box 4-tier E2E test suite under `tests/e2e/` is ready and wired to `tests/e2e/run_e2e.py`.

## Coverage Summary

- **Tier 1 (`tier1`)**: Feature coverage across `F1`–`F10` (>=5 tests each, >=50 total).
- **Tier 2 (`tier2`)**: Boundary, negative, security, and edge cases across `F1`–`F10` (>=5 tests each, >=50 total).
- **Tier 3 (`tier3`)**: Pairwise cross-feature interaction tests (>=15 total).
- **Tier 4 (`tier4`)**: End-to-end real-world scenarios `T4-S1`–`T4-S6` (>=6 total), including live 3+0 blitz UCI match, rapid/critical reserve progression, REST session, headless Chrome Playwright UI suite, and docs/git hygiene audit.

## Standard Commands

```bash
.venv/bin/pytest tests/test_*.py -v
.venv/bin/python tests/e2e/run_e2e.py --tier 1
.venv/bin/python tests/e2e/run_e2e.py --tier 2
.venv/bin/python tests/e2e/run_e2e.py --tier 3
.venv/bin/python tests/e2e/run_e2e.py --tier 4
```

See [TEST_INFRA.md](TEST_INFRA.md) for architecture details and environment overrides.
