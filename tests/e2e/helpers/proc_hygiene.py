"""Process-tree, ephemeral port, and zero-false-positive orphan Stockfish detection via /proc.

Uses per-test `CHESSOUL_E2E_RUN_ID=<uuid>` environment tags and process-group/session IDs
so concurrent Stockfish workers from unrelated milestones/processes never cause false positives,
while reparented orphans (even under a container subreaper) are detected and cleaned up reliably.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def allocate_free_port(host: str = "127.0.0.1") -> int:
    """Allocate a bindable ephemeral TCP port on loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def make_tagged_env(
    base_env: Mapping[str, str] | None = None,
    *,
    run_id: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], str]:
    """Create a clean single-thread BLAS/HF subprocess env tagged with CHESSOUL_E2E_RUN_ID."""
    env = dict(os.environ if base_env is None else base_env)
    tag = run_id or uuid.uuid4().hex
    env.update(
        {
            "CHESSOUL_E2E_RUN_ID": tag,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if extra:
        env.update(extra)
    return env, tag


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    state: str
    ppid: int
    pgrp: int
    sid: int
    cmdline: tuple[str, ...]
    exe: str
    run_id: str | None


def _read_proc_info(pid: int) -> ProcInfo | None:
    proc_dir = Path(f"/proc/{pid}")
    try:
        stat_txt = (proc_dir / "stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_txt.rfind(")")
        if rparen < 0:
            return None
        fields = stat_txt[rparen + 2 :].split()
        if len(fields) < 4:
            return None
        state = fields[0]
        ppid = int(fields[1])
        pgrp = int(fields[2])
        sid = int(fields[3])
    except (OSError, ValueError):
        return None

    cmdline: tuple[str, ...] = ()
    try:
        raw_cmd = (proc_dir / "cmdline").read_bytes()
        if raw_cmd:
            cmdline = tuple(part.decode("utf-8", errors="replace") for part in raw_cmd.split(b"\x00") if part)
    except OSError:
        pass

    exe = ""
    try:
        exe = os.readlink(proc_dir / "exe")
    except OSError:
        pass

    run_id: str | None = None
    try:
        raw_env = (proc_dir / "environ").read_bytes()
        prefix = b"CHESSOUL_E2E_RUN_ID="
        for entry in raw_env.split(b"\x00"):
            if entry.startswith(prefix):
                run_id = entry[len(prefix) :].decode("utf-8", errors="replace")
                break
    except OSError:
        pass

    return ProcInfo(
        pid=pid,
        state=state,
        ppid=ppid,
        pgrp=pgrp,
        sid=sid,
        cmdline=cmdline,
        exe=exe,
        run_id=run_id,
    )


def _iter_all_live_procs() -> list[ProcInfo]:
    procs: list[ProcInfo] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return procs
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        info = _read_proc_info(int(entry.name))
        if info is not None and info.state != "Z":
            procs.append(info)
    return procs


def _descendant_pids(root_pid: int, procs: list[ProcInfo]) -> set[int]:
    children_map: dict[int, list[int]] = {}
    for p in procs:
        children_map.setdefault(p.ppid, []).append(p.pid)
    desc: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for child in children_map.get(cur, ()):
            if child not in desc:
                desc.add(child)
                stack.append(child)
    return desc


def snapshot_child_pids(root_pid: int | None = None) -> set[int]:
    """Return all live non-zombie descendant PIDs of `root_pid` (defaults to current process)."""
    pid = os.getpid() if root_pid is None else int(root_pid)
    procs = _iter_all_live_procs()
    return _descendant_pids(pid, procs)


def is_stockfish_proc(info: ProcInfo) -> bool:
    """Return True if process looks like a Stockfish binary."""
    argv0 = info.cmdline[0].lower() if info.cmdline else ""
    return "stockfish" in argv0 or "stockfish" in info.exe.lower()


def scan_stockfish_procs(
    *,
    run_id: str | None = None,
    pgrp: int | None = None,
    sid: int | None = None,
    pid_in_tree: int | None = None,
) -> list[ProcInfo]:
    """Find live non-zombie Stockfish processes matching run_id / pgrp / sid / process tree."""
    procs = _iter_all_live_procs()
    tree_pids = _descendant_pids(pid_in_tree, procs) if pid_in_tree is not None else None
    matched: list[ProcInfo] = []
    for info in procs:
        if not is_stockfish_proc(info):
            continue
        if run_id is None and pgrp is None and sid is None and tree_pids is None:
            matched.append(info)
            continue
        if (
            (run_id is not None and info.run_id == run_id)
            or (pgrp is not None and info.pgrp == pgrp)
            or (sid is not None and info.sid == sid)
            or (tree_pids is not None and info.pid in tree_pids)
        ):
            matched.append(info)
    return matched


def kill_procs(procs: list[ProcInfo]) -> None:
    """Force-kill leaked processes cleanly so tests never leave orphans behind."""
    for info in procs:
        try:
            os.kill(info.pid, signal.SIGKILL)
        except OSError:
            pass


def terminate_process_group(proc: subprocess.Popen, *, grace_sec: float = 5.0) -> None:
    """Cleanly terminate a subprocess (and its process group if started in a new session)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        if pgid == proc.pid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        pgid = os.getpgid(proc.pid)
        if pgid == proc.pid:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


def assert_no_leaked_stockfish(
    *,
    run_id: str | None = None,
    pgrp: int | None = None,
    sid: int | None = None,
    pid_in_tree: int | None = None,
    baseline_pids: set[int] | None = None,
    grace_sec: float = 0.5,
) -> None:
    """Wait briefly for Stockfish children to exit; kill any leaked Stockfish and fail loudly."""
    deadline = time.monotonic() + grace_sec
    leaks: list[ProcInfo] = []
    while True:
        found = scan_stockfish_procs(run_id=run_id, pgrp=pgrp, sid=sid, pid_in_tree=pid_in_tree)
        if baseline_pids is not None:
            found = [p for p in found if p.pid not in baseline_pids]
        if not found:
            return
        leaks = found
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)

    try:
        summary = [(p.pid, p.ppid, p.pgrp, p.sid, p.state, p.cmdline) for p in leaks]
    finally:
        kill_procs(leaks)
    raise AssertionError(f"Orphan/leaked Stockfish process(es) detected after shutdown: {summary}")
