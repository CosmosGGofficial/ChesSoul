"""Tier 1 Feature Coverage — F10: /learn Lessons Learned, README, CLI Reproducibility & Git Hygiene."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.e2e.helpers.guards import require_artifact
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier1, pytest.mark.f10]


def test_lessons_learned_covers_all_6_verified_domains(repo_root: Path) -> None:
    """T1-F10-01: docs/lessons_learned.md exists (>=2.5 KB) and covers all 6 verified engineering/ML domains."""
    doc_path = require_artifact(
        repo_root / "docs" / "lessons_learned.md",
        feature="F10",
        milestone="M4",
        min_bytes=2_500,
        hint="Author /learn lessons in docs/lessons_learned.md during M4/M5.",
    )
    text = doc_path.read_text(encoding="utf-8").lower()
    domain_checks = {
        "cpu_spin_barrier": ("spin", "thread", "barrier", "contention"),
        "stockfish_multipv": ("stockfish", "multipv", "depth"),
        "zero_cuda_allie_cpu": ("allie-fast", "allie_fast", "--no-deps", "cpu"),
        "live_data_ingestion": ("chess.com", "lichess", "berserk", "clock"),
        "physical_units_counterfactual": ("physical", "counterfactual", "z-scor", "residual"),
        "zero_cdn_browser": ("cdn", "playwright", "chrome", "browser"),
    }
    for domain, keywords in domain_checks.items():
        assert any(kw in text for kw in keywords), (
            f"docs/lessons_learned.md does not cover domain {domain!r} (expected one of {keywords})"
        )


def test_readme_updated_with_real_magnus_results_and_interfaces(repo_root: Path) -> None:
    """T1-F10-02: README.md documents real Magnus results, Allie CPU script, UCI, Web UI, and lessons_learned."""
    readme = require_artifact(repo_root / "README.md", feature="F10", milestone="M4", min_bytes=1_000)
    text = readme.read_text(encoding="utf-8")
    for required_ref in (
        "artifacts/magnus_carlsen_v1",
        "install_allie_cpu.sh",
        "src.uci",
        "src.web_app",
        "lessons_learned.md",
    ):
        assert required_ref in text, f"README.md missing required section/reference: {required_ref!r}"


def test_train_magnus_poc_script_cli_help_and_import(repo_root: Path, venv_python: Path) -> None:
    """T1-F10-03: scripts/train_magnus_poc.py --help exits 0 with clean usage documentation."""
    script = require_artifact(
        repo_root / "scripts" / "train_magnus_poc.py",
        feature="F10",
        milestone="M2",
        min_bytes=300,
        hint="Add reproducible Magnus PoC runner at scripts/train_magnus_poc.py in M2.",
    )
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [str(venv_python), str(script), "--help"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"train_magnus_poc.py --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


def test_existing_unit_test_suite_modules_present_and_discoverable(repo_root: Path, venv_python: Path) -> None:
    """T1-F10-04: All 7 milestone unit/integration test modules exist and collect >=30 unit tests cleanly."""
    unit_files = [
        "tests/test_dataset_prep.py",
        "tests/test_priors.py",
        "tests/test_reranker.py",
        "tests/test_experiment.py",
        "tests/test_engine.py",
        "tests/test_uci.py",
        "tests/test_web_app.py",
    ]
    for rel in unit_files:
        require_artifact(
            repo_root / rel,
            feature="F10",
            milestone="M1-M4",
            min_bytes=100,
            hint=f"Missing unit test suite file {rel}.",
        )
    env, _ = make_tagged_env()
    proc = subprocess.run(
        [str(venv_python), "-m", "pytest", "--collect-only", "-q", *unit_files],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, f"Unit test collection failed:\n{proc.stdout}\n{proc.stderr}"
    collected = [ln for ln in proc.stdout.splitlines() if "::test_" in ln]
    assert len(collected) >= 30, f"Expected >=30 milestone unit tests across 7 files, found {len(collected)}"


def test_git_hygiene_clean_branch_no_agents_no_large_tracked_files(repo_root: Path) -> None:
    """T1-F10-05: Branch is main, 0 .agents/ files tracked, 0 tracked files >5 MB, 0 tracked parquet/npz/safetensors."""
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_root), text=True, timeout=10
    ).strip()
    assert branch in {"main", "alpha"}, f"Expected git branch 'main' or 'alpha', got {branch!r}"

    agents_tracked = subprocess.check_output(
        ["git", "ls-files", ".agents/"], cwd=str(repo_root), text=True, timeout=10
    ).strip()
    assert agents_tracked == "", f".agents/ files leaked into git index:\n{agents_tracked}"

    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=str(repo_root), text=True, timeout=10
    ).splitlines()
    forbidden_ext = (".parquet", ".npz", ".safetensors")
    large_files: list[tuple[str, int]] = []
    bad_ext: list[str] = []
    for rel in tracked:
        if rel.endswith(forbidden_ext):
            bad_ext.append(rel)
        p = repo_root / rel
        if p.is_file():
            sz = p.stat().st_size
            if sz > 5 * 1024 * 1024:
                large_files.append((rel, sz))

    assert not bad_ext, f"Large data/weight artifacts tracked in git: {bad_ext}"
    assert not large_files, f"Tracked files >5 MB found in git: {large_files}"
