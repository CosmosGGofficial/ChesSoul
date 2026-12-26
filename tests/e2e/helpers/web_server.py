"""Web UI server launcher, raw HTTP path-traversal probe, and resilient REST API helpers."""

from __future__ import annotations

import http.client
import json
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import requests

from tests.e2e.helpers.proc_hygiene import (
    allocate_free_port,
    assert_no_leaked_stockfish,
    make_tagged_env,
    terminate_process_group,
)


@dataclass
class RunningWebServer:
    base_url: str
    host: str
    port: int
    proc: subprocess.Popen
    run_id: str
    stderr_lines: list[str]
    stdout_lines: list[str]


def raw_http_get(host: str, port: int, raw_target: str, *, timeout: float = 10.0) -> tuple[int, dict[str, str], bytes]:
    """Send an un-normalized raw HTTP/1.1 GET path (preserving `..` and `%2e%2e`) via http.client."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.putrequest("GET", raw_target, skip_accept_encoding=True)
        conn.putheader("Host", f"{host}:{port}")
        conn.putheader("Connection", "close")
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return int(resp.status), headers, body
    finally:
        conn.close()


def extract_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Resiliently unwrap board state dict from top-level or nested `state` key."""
    if isinstance(payload.get("state"), dict):
        return payload["state"]
    return payload


def extract_pgn_text(resp: requests.Response) -> str:
    """Extract PGN text from either `text/plain` response or JSON `{"pgn": "..."}`."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype:
        data = resp.json()
        assert isinstance(data, dict) and "pgn" in data, f"JSON PGN response missing 'pgn' key: {data}"
        return str(data["pgn"])
    text = resp.text
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "pgn" in data:
                return str(data["pgn"])
        except json.JSONDecodeError:
            pass
    return text


def extract_decision(payload: dict[str, Any]) -> dict[str, Any]:
    """Resiliently unwrap TurnDecision dict from counterfactual or turn payloads."""
    for key in ("decision", "turn", "magnus_turn", "result", "analysis"):
        val = payload.get(key)
        if isinstance(val, dict) and ("move_uci" in val or "median_think_sec" in val or "sampled_think_sec" in val):
            return val
    return payload


def extract_health_ok(payload: dict[str, Any]) -> bool:
    return payload.get("status") == "ok" or payload.get("ok") is True


def extract_clock(state: dict[str, Any], color: str) -> float | None:
    """Extract white or black remaining clock seconds from a game state dict."""
    c = color.lower()
    clocks = state.get("clocks")
    if isinstance(clocks, dict):
        if c in clocks and clocks[c] is not None:
            return float(clocks[c])
        if c[0] in clocks and clocks[c[0]] is not None:
            return float(clocks[c[0]])
    for key in (f"{c}_clock_sec", f"{c}_clock", f"{c}_time_sec", f"{c}time"):
        if key in state and state[key] is not None:
            return float(state[key])
    return None


@contextmanager
def launch_web_app(
    venv_python: Path,
    *,
    cwd: Path,
    checkpoint: Path | str,
    eval_dir: Path | str | None = None,
    prior: str = "auto",
    no_stockfish: bool = False,
    startup_timeout: float = 45.0,
    extra_args: Sequence[str] = (),
    check_leaks: bool = True,
) -> Iterator[RunningWebServer]:
    """Launch `python -m src.web_app` on an ephemeral localhost port and verify readiness + cleanup."""
    host = "127.0.0.1"
    port = allocate_free_port(host)
    cmd = [
        str(venv_python),
        "-m",
        "src.web_app",
        "--checkpoint",
        str(checkpoint),
        "--prior",
        str(prior),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if eval_dir is not None:
        cmd.extend(["--eval-dir", str(eval_dir)])
    if no_stockfish:
        cmd.append("--no-stockfish")
    cmd.extend(extra_args)

    env, run_id = make_tagged_env()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    def _drain(stream, bucket: list[str]) -> None:
        if stream is None:
            return
        for ln in stream:
            bucket.append(ln.rstrip("\r\n"))

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines), daemon=True)
    t_out.start()
    t_err.start()

    base_url = f"http://{host}:{port}"
    deadline = time.monotonic() + startup_timeout
    ready = False
    last_err = ""

    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                raise RuntimeError(
                    f"src.web_app exited early (rc={proc.returncode}) while starting.\n"
                    f"CMD: {' '.join(cmd)}\n"
                    f"STDOUT:\n{chr(10).join(stdout_lines[-30:])}\n"
                    f"STDERR:\n{chr(10).join(stderr_lines[-30:])}"
                )
            try:
                resp = requests.get(f"{base_url}/api/health", timeout=2.0)
                if resp.status_code == 200:
                    ready = True
                    break
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except requests.RequestException as exc:
                last_err = str(exc)
            time.sleep(0.2)

        if not ready:
            raise TimeoutError(
                f"src.web_app did not become healthy at {base_url}/api/health within {startup_timeout}s. "
                f"Last error: {last_err}\nSTDERR:\n{chr(10).join(stderr_lines[-30:])}"
            )

        yield RunningWebServer(
            base_url=base_url,
            host=host,
            port=port,
            proc=proc,
            run_id=run_id,
            stderr_lines=stderr_lines,
            stdout_lines=stdout_lines,
        )
    finally:
        terminate_process_group(proc, grace_sec=5.0)
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        if check_leaks:
            assert_no_leaked_stockfish(
                run_id=run_id,
                pgrp=int(proc.pid),
                sid=int(proc.pid),
                grace_sec=1.0,
            )
