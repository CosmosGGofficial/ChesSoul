"""UCI E2E helpers: python-chess SimpleEngine wrapper and raw stdin/stdout protocol driver."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import chess
import chess.engine

from tests.e2e.helpers.proc_hygiene import (
    assert_no_leaked_stockfish,
    make_tagged_env,
    terminate_process_group,
)

ALLOWED_UCI_PREFIXES = (
    "id ",
    "option ",
    "uciok",
    "readyok",
    "info ",
    "bestmove ",
    "copyprotection ",
    "registration ",
)

REQUIRED_UCI_OPTIONS = (
    "ThinkTimeMode",
    "Temperature",
    "Seed",
    "UseStockfishTactics",
    "StockfishPath",
    "StockfishDepth",
    "StockfishTimeMs",
    "AllieSearch",
    "AllieThreads",
    "PlayerElo",
    "OpponentElo",
    "DefaultTimeControl",
    "CheckpointPath",
    "UCI_ShowWDL",
    "UCI_Opponent",
)

MANAGED_UCI_OPTIONS = frozenset({"uci_chess960", "uci_variant", "multipv", "ponder"})


def parse_info_string_kv(text: str) -> dict[str, str]:
    """Parse `key=value` tokens from a UCI `info string ...` payload."""
    body = text.strip()
    if body.startswith("info string"):
        body = body[len("info string") :].strip()
    result: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", body):
        result[match.group(1)] = match.group(2)
    return result


def assert_uci_stdout_hygiene(lines: Sequence[str]) -> None:
    """Assert that every non-empty stdout line from `src.uci` obeys UCI protocol prefixes."""
    bad = [
        ln
        for ln in lines
        if ln.strip() and not any(ln.startswith(prefix) for prefix in ALLOWED_UCI_PREFIXES)
    ]
    assert not bad, f"Non-UCI pollution emitted on stdout (violates stderr-only hygiene): {bad[:8]}"


def build_uci_command(
    venv_python: Path,
    *,
    checkpoint: Path | str | None = None,
    prior: str | None = None,
    no_stockfish: bool = False,
    temperature: float | None = None,
    think_time_mode: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    cmd = [str(venv_python), "-m", "src.uci"]
    if checkpoint is not None:
        cmd.extend(["--checkpoint", str(checkpoint)])
    if prior is not None:
        cmd.extend(["--prior", str(prior)])
    if no_stockfish:
        cmd.append("--no-stockfish")
    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])
    if think_time_mode is not None:
        cmd.extend(["--think-time-mode", str(think_time_mode)])
    cmd.extend(extra_args)
    return cmd


@contextmanager
def open_python_chess_uci(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout: float = 30.0,
    check_leaks: bool = True,
) -> Iterator[tuple[chess.engine.SimpleEngine, str, int]]:
    """Launch `src.uci` via `chess.engine.SimpleEngine.popen_uci` with tagged env & leak check."""
    env, run_id = make_tagged_env()
    engine = chess.engine.SimpleEngine.popen_uci(
        list(cmd),
        timeout=timeout,
        setpgrp=True,
        cwd=str(cwd),
        env=env,
    )
    pid = int(engine.protocol.transport.get_pid()) if getattr(engine.protocol, "transport", None) else -1
    try:
        yield engine, run_id, pid
    finally:
        try:
            engine.quit()
        except Exception:
            try:
                engine.close()
            except Exception:
                pass
        if check_leaks:
            assert_no_leaked_stockfish(
                run_id=run_id,
                pgrp=pid if pid > 0 else None,
                sid=pid if pid > 0 else None,
                grace_sec=1.0,
            )


class RawUCIClient:
    """Line-buffered raw stdin/stdout UCI subprocess client for exact wire-level assertions."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.env, self.run_id = make_tagged_env(extra=extra_env)
        self.proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.pid = int(self.proc.pid)
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self.all_stdout: list[str] = []
        self.all_stderr: list[str] = []
        self._out_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._out_thread.start()
        self._err_thread.start()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.rstrip("\r\n")
            self.all_stdout.append(line)
            self._stdout_q.put(line)
        self._stdout_q.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            self.all_stderr.append(raw.rstrip("\r\n"))

    def send(self, command: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def read_until(self, predicate, *, timeout: float = 30.0) -> list[str]:
        """Collect stdout lines until `predicate(line)` returns True."""
        lines: list[str] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stderr_tail = "\n".join(self.all_stderr[-20:])
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for UCI line. "
                    f"Collected {len(lines)} lines: {lines[-10:]}\nSTDERR:\n{stderr_tail}"
                )
            try:
                item = self._stdout_q.get(timeout=min(0.25, remaining))
            except queue.Empty:
                if self.proc.poll() is not None:
                    # Drain any remaining buffered output
                    try:
                        item = self._stdout_q.get_nowait()
                    except queue.Empty:
                        stderr_tail = "\n".join(self.all_stderr[-20:])
                        raise RuntimeError(
                            f"UCI process exited prematurely (rc={self.proc.returncode}). "
                            f"Lines={lines[-10:]}\nSTDERR:\n{stderr_tail}"
                        )
                else:
                    continue
            if item is None:
                stderr_tail = "\n".join(self.all_stderr[-20:])
                raise EOFError(
                    f"UCI stdout closed (rc={self.proc.poll()}). Lines={lines[-10:]}\nSTDERR:\n{stderr_tail}"
                )
            lines.append(item)
            if predicate(item):
                return lines

    def drain_for(self, duration_sec: float) -> list[str]:
        """Read any lines emitted during `duration_sec` without failing on timeout."""
        lines: list[str] = []
        deadline = time.monotonic() + duration_sec
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return lines
            try:
                item = self._stdout_q.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            if item is None:
                return lines
            lines.append(item)

    def quit_and_wait(self, *, timeout: float = 5.0, check_leaks: bool = True) -> int:
        try:
            if self.proc.poll() is None:
                try:
                    self.send("quit")
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    terminate_process_group(self.proc, grace_sec=2.0)
        finally:
            self._out_thread.join(timeout=1.5)
            self._err_thread.join(timeout=1.5)
            if check_leaks:
                assert_no_leaked_stockfish(
                    run_id=self.run_id,
                    pgrp=self.pid,
                    sid=self.pid,
                    grace_sec=1.0,
                )
        return int(self.proc.returncode if self.proc.returncode is not None else -1)

    def __enter__(self) -> "RawUCIClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.quit_and_wait(timeout=3.0, check_leaks=True)
