"""Tier 2 Boundary, Corner & Negative Tests — F10: Docs, CLI & Git Hygiene Edge Cases."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tests.e2e.helpers.guards import require_artifact, require_module
from tests.e2e.helpers.proc_hygiene import make_tagged_env

pytestmark = [pytest.mark.tier2, pytest.mark.f10]

SECRET_PATTERNS = (
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\blip_[A-Za-z0-9]{20,}\b"),
)
LOCAL_LINK_RE = re.compile(r"\[[^\]]+\]\(((?:docs|configs|scripts|artifacts|src|tests)/[^)#\s]+)\)")


def test_no_unignored_agents_files_in_git_status(repo_root: Path) -> None:
    """T2-F10-01: `git status --porcelain --untracked-files=all .agents/` is strictly empty."""
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", ".agents/"],
        cwd=str(repo_root),
        text=True,
        timeout=10,
    ).strip()
    assert out == "", f".agents/ is NOT ignored by .gitignore — leaked in git status:\n{out}"


def test_no_secrets_tokens_or_absolute_tmp_paths_committed(repo_root: Path) -> None:
    """T2-F10-02: Zero GitHub/HF/Lichess tokens or hardcoded /tmp/ artifact paths in production code/docs."""
    scan_roots = ("src", "scripts", "docs", "configs", "README.md", "experiment.py", "plot.py")
    token_hits: list[str] = []
    tmp_hits: list[str] = []

    for rel in scan_roots:
        target = repo_root / rel
        files = [target] if target.is_file() else sorted(target.rglob("*")) if target.is_dir() else []
        for f in files:
            if not f.is_file() or f.suffix in {".png", ".pt", ".pyc", ".npz", ".parquet"}:
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    token_hits.append(str(f.relative_to(repo_root)))
            if rel in {"src", "scripts", "experiment.py", "plot.py"} and f.suffix == ".py":
                if '"/tmp/' in text or "'/tmp/" in text:
                    tmp_hits.append(str(f.relative_to(repo_root)))

    assert not token_hits, f"Potential secret/API tokens found in repo files: {token_hits}"
    assert not tmp_hits, f"Hardcoded /tmp/ paths found in production Python modules: {tmp_hits}"


def test_all_cli_entrypoints_reject_unknown_flags_cleanly(repo_root: Path, venv_python: Path) -> None:
    """T2-F10-03: All 6 CLI entrypoints exit code 2 (argparse) with usage on stderr for --nonexistent-flag."""
    require_module("src.uci", feature="F7", milestone="M3")
    require_module("src.web_app", feature="F8", milestone="M4")

    cli_cmds = [
        [str(venv_python), "-m", "src.dataset_prep", "--nonexistent-flag-xyz"],
        [str(venv_python), "-m", "src.features", "--nonexistent-flag-xyz"],
        [str(venv_python), "experiment.py", "--nonexistent-flag-xyz"],
        [str(venv_python), "plot.py", "--nonexistent-flag-xyz"],
        [str(venv_python), "-m", "src.uci", "--nonexistent-flag-xyz"],
        [str(venv_python), "-m", "src.web_app", "--nonexistent-flag-xyz"],
    ]
    env, _ = make_tagged_env()
    for cmd in cli_cmds:
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=25)
        assert proc.returncode == 2, (
            f"CLI {' '.join(cmd[1:])} returned {proc.returncode} != 2 on unknown flag:\n{proc.stderr}"
        )
        assert "usage:" in proc.stderr.lower() and "Traceback" not in proc.stderr


def test_lessons_learned_and_readme_have_no_broken_local_doc_links(repo_root: Path) -> None:
    """T2-F10-04: Every relative repository markdown link in README.md and docs/lessons_learned.md exists."""
    readme = require_artifact(repo_root / "README.md", feature="F10", milestone="M4", min_bytes=500)
    lessons = require_artifact(repo_root / "docs" / "lessons_learned.md", feature="F10", milestone="M4", min_bytes=1000)

    broken: list[str] = []
    for doc in (readme, lessons):
        text = doc.read_text(encoding="utf-8")
        for match in LOCAL_LINK_RE.finditer(text):
            rel_target = match.group(1)
            if not (repo_root / rel_target).exists():
                broken.append(f"{doc.name} -> {rel_target}")

    assert not broken, f"Broken relative markdown links found: {broken}"


def test_install_allie_cpu_script_idempotent_syntax_and_no_sudo_required(repo_root: Path) -> None:
    """T2-F10-05: scripts/install_allie_cpu.sh uses strict bash error flags, no interactive read, and no sudo."""
    script = require_artifact(
        repo_root / "scripts" / "install_allie_cpu.sh",
        feature="F10",
        milestone="M1",
        min_bytes=100,
    )
    text = script.read_text(encoding="utf-8")
    assert "set -e" in text, "install_allie_cpu.sh should enable fail-fast (`set -euo pipefail` or `set -e`)"
    assert not re.search(r"^\s*read\b", text, re.M), "install_allie_cpu.sh must not block on interactive `read`"
    assert not re.search(r"^\s*sudo\b", text, re.M), "install_allie_cpu.sh must not require `sudo`"
