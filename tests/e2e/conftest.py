"""Shared pytest configuration, marker registration, bare-pytest isolation, and fixtures for tests/e2e/."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import pytest

from tests.e2e.helpers.guards import require_artifact, require_executable, require_module
from tests.e2e.helpers.proc_hygiene import allocate_free_port, make_tagged_env
from tests.e2e.helpers.web_server import RunningWebServer, launch_web_app

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent

E2E_MARKERS: tuple[tuple[str, str], ...] = (
    ("tier1", "Tier 1: Feature coverage happy-path E2E tests (>=50 total, >=5 per F1-F10)"),
    ("tier2", "Tier 2: Boundary, corner, and negative/robustness E2E tests (>=50 total, >=5 per F1-F10)"),
    ("tier3", "Tier 3: Cross-feature pairwise interaction E2E tests (>=15 total)"),
    ("tier4", "Tier 4: Real-world end-to-end application scenarios including /browser (>=6 total)"),
    ("self_test", "E2E infrastructure self-tests verifying collection, guards, helpers, and browser bridge"),
    ("f1", "Feature F1: Allie 2.2 CPU (rust/allie-fast) install & weight cache"),
    ("f2", "Feature F2: Core pipeline, priors, features, model, metrics, experiment & plot fixes"),
    ("f3", "Feature F3: Real-scale chronological Magnus Carlsen dataset"),
    ("f4", "Feature F4: Real Allie 2.2 + Stockfish 16 feature caching"),
    ("f5", "Feature F5: Full 6-model Magnus training, locked eval & PoC bundle"),
    ("f6", "Feature F6: Unified thread-safe ChesSoulEngine runtime (src/engine.py)"),
    ("f7", "Feature F7: Authoritative python-chess compliant UCI chess engine (src/uci.py)"),
    ("f8", "Feature F8: Zero-CDN playable local Web UI & REST API (src/web_app.py)"),
    ("f9", "Feature F9: E2E verification, /browser headless Chrome & behavioral proof"),
    ("f10", "Feature F10: /learn docs/lessons_learned.md, README & git hygiene"),
    ("browser", "Tests requiring headless Chrome + Playwright browser bridge"),
    ("uci", "Tests exercising UCI protocol subprocesses"),
    ("web", "Tests exercising local Web UI HTTP server"),
    ("live_model", "Tests requiring trained Magnus Carlsen checkpoint & Allie 2.2 weights"),
    ("slow", "Longer-running E2E tests"),
)

_E2E_MARKER_RE = re.compile(r"\b(tier[1-4]|self_test|browser|uci|web|live_model|f10|f[1-9])\b")
_PURE_NEGATION_RE = re.compile(r"^\s*not\s+\w+\s*$")


def pytest_configure(config: pytest.Config) -> None:
    """Register all E2E markers cleanly without editing pyproject.toml."""
    for name, desc in E2E_MARKERS:
        config.addinivalue_line("markers", f"{name}: {desc}")


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _e2e_explicitly_requested(config: pytest.Config) -> bool:
    # 1. Explicit environment variable opt-in
    env_flag = os.environ.get("CHESSOUL_RUN_E2E", "").strip().lower()
    if env_flag in {"1", "true", "yes", "on"}:
        return True

    # 2. Invoked from inside tests/e2e/
    inv_dir = Path(str(config.invocation_params.dir)).resolve()
    if _is_inside(inv_dir, E2E_DIR):
        return True

    # 3. Any explicit positional argument targeting tests/e2e/...
    for raw_arg in config.invocation_params.args:
        if not raw_arg or raw_arg.startswith("-"):
            continue
        path_part = raw_arg.split("::", 1)[0]
        if not path_part:
            continue
        resolved = (inv_dir / path_part).resolve()
        if _is_inside(resolved, E2E_DIR):
            return True

    # 4. Positive -m marker expression referencing any E2E marker
    markexpr = (getattr(config.option, "markexpr", None) or "").strip()
    if markexpr and not _PURE_NEGATION_RE.match(markexpr) and _E2E_MARKER_RE.search(markexpr):
        return True

    return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect tests/e2e/* during bare repo-root unit pytest runs so M1-M4 unit runs stay clean.

    When ANY tests/e2e path, E2E marker, or CHESSOUL_RUN_E2E=1 is supplied, EVERY matching E2E test
    is collected and executed with ZERO skips and strict fail-loudly semantics.
    """
    if _e2e_explicitly_requested(config):
        return

    e2e_items: list[pytest.Item] = []
    other_items: list[pytest.Item] = []
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if _is_inside(item_path, E2E_DIR):
            e2e_items.append(item)
        else:
            other_items.append(item)

    if e2e_items:
        config.hook.pytest_deselected(items=e2e_items)
        items[:] = other_items


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def venv_python(repo_root: Path) -> Path:
    py = repo_root / ".venv" / "bin" / "python"
    require_executable(py, feature="F1", milestone="M1", hint="Ensure project .venv exists.")
    return py


@pytest.fixture(scope="session")
def stockfish_bin() -> str:
    for cand in ("/usr/games/stockfish", "stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish"):
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return require_executable(
        "stockfish",
        feature="F4",
        milestone="M1",
        hint="Install Stockfish 16 at /usr/games/stockfish.",
    )


@pytest.fixture(scope="session")
def magnus_data_dir(repo_root: Path) -> Path:
    override = os.environ.get("CHESSOUL_E2E_DATA_DIR")
    return Path(override) if override else repo_root / "data" / "processed" / "magnus_carlsen"


@pytest.fixture(scope="session")
def magnus_features_dir(magnus_data_dir: Path) -> Path:
    return magnus_data_dir / "features"


@pytest.fixture(scope="session")
def magnus_artifacts_dir(repo_root: Path) -> Path:
    override = os.environ.get("CHESSOUL_E2E_EVAL_DIR")
    return Path(override) if override else repo_root / "artifacts" / "magnus_carlsen_v1"


@pytest.fixture(scope="session")
def magnus_checkpoint_path(magnus_artifacts_dir: Path) -> Path:
    override = os.environ.get("CHESSOUL_E2E_CHECKPOINT")
    return Path(override) if override else magnus_artifacts_dir / "chessoul_best.pt"


@pytest.fixture(scope="session")
def e2e_prior_override() -> str:
    return os.environ.get("CHESSOUL_E2E_PRIOR", "auto")


@pytest.fixture(scope="session")
def e2e_no_stockfish() -> bool:
    return os.environ.get("CHESSOUL_E2E_NO_STOCKFISH", "").strip().lower() in {"1", "true", "yes"}


@pytest.fixture()
def free_port() -> int:
    return allocate_free_port("127.0.0.1")


@pytest.fixture()
def clean_subprocess_env() -> dict[str, str]:
    env, _ = make_tagged_env()
    return env


@pytest.fixture(scope="module")
def live_magnus_engine(magnus_checkpoint_path: Path, e2e_prior_override: str, e2e_no_stockfish: bool):
    """Module-scoped live ChesSoulEngine loaded from the trained Magnus v2.0 checkpoint."""
    eng_mod = require_module(
        "src.engine",
        feature="F6",
        milestone="M3",
        hint="Implement src/engine.py exposing ChesSoulEngine.",
    )
    ckpt = require_artifact(
        magnus_checkpoint_path,
        feature="F5",
        milestone="M2",
        min_bytes=1024,
        hint="Train and package artifacts/magnus_carlsen_v1/chessoul_best.pt in M2.",
    )
    engine = eng_mod.ChesSoulEngine.from_checkpoint(
        ckpt,
        prior_name=e2e_prior_override,
        use_stockfish=not e2e_no_stockfish,
        stockfish_threads=1,
        allie_threads=1,
        device="cpu",
    )
    try:
        yield engine
    finally:
        engine.close()


@pytest.fixture(scope="module")
def live_web_server(
    repo_root: Path,
    venv_python: Path,
    magnus_checkpoint_path: Path,
    magnus_artifacts_dir: Path,
    e2e_prior_override: str,
    e2e_no_stockfish: bool,
) -> Iterator[RunningWebServer]:
    """Module-scoped live `src.web_app` server bound to an ephemeral port against real Magnus artifacts."""
    require_module(
        "src.web_app",
        feature="F8",
        milestone="M4",
        hint="Implement src/web_app.py exposing stdlib ThreadingHTTPServer REST + static UI.",
    )
    ckpt = require_artifact(
        magnus_checkpoint_path,
        feature="F5",
        milestone="M2",
        min_bytes=1024,
        hint="Train and package artifacts/magnus_carlsen_v1/chessoul_best.pt in M2.",
    )
    with launch_web_app(
        venv_python,
        cwd=repo_root,
        checkpoint=ckpt,
        eval_dir=magnus_artifacts_dir,
        prior=e2e_prior_override,
        no_stockfish=e2e_no_stockfish,
        startup_timeout=45.0,
        check_leaks=True,
    ) as server:
        yield server
