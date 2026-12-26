"""Non-vacuous fail-loudly guards and domain validators for ChesSoul E2E tests.

STRICT ANTI-VACUITY GUARANTEE:
`require_module`, `require_artifact`, `require_dir`, and `require_executable`
ALWAYS call `pytest.fail(...)` when a required deliverable is missing or invalid.
They NEVER call `pytest.skip(...)` and NEVER return silently.
"""

from __future__ import annotations

import importlib
import io
import math
import os
import re
import shutil
import struct
from pathlib import Path
from types import ModuleType
from typing import Iterable, Sequence
from urllib.parse import urlparse

import chess
import chess.pgn
import pytest

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
ALLOWED_SCHEMES = frozenset({"", "data", "blob", "about"})
ALLOWED_XML_NS = frozenset(
    {
        "http://www.w3.org/2000/svg",
        "http://www.w3.org/1999/xlink",
        "http://www.w3.org/1999/xhtml",
    }
)
KNOWN_CDN_PATTERNS = (
    re.compile(r"https?://(?:[^/\s\"']+\.)?(?:jsdelivr\.net|cdnjs\.cloudflare\.com|unpkg\.com|googleapis\.com|gstatic\.com|bootstrapcdn\.com|jquery\.com|chessboardjs\.com|cloudflare\.com)", re.I),
    re.compile(r"https?://cdn\.[^\s\"'<>)]+", re.I),
)
URL_ATTR_RE = re.compile(
    r"""(?:src|href|action)\s*=\s*["'](https?://[^"']+)["']|url\(\s*["']?(https?://[^"')]+)["']?\s*\)|@import\s+(?:url\()?["'](https?://[^"']+)["']""",
    re.I,
)


def require_module(
    module_name: str,
    *,
    feature: str,
    milestone: str,
    hint: str = "",
) -> ModuleType:
    """Import a required module or fail loudly via pytest.fail (NEVER skip)."""
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        msg = f"[{feature} / {milestone}] Required module '{module_name}' unavailable: {type(exc).__name__}: {exc}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)


def require_attr(
    module: ModuleType,
    attr_name: str,
    *,
    feature: str,
    milestone: str,
    hint: str = "",
):
    """Retrieve a required public symbol from a module or fail loudly."""
    if not hasattr(module, attr_name):
        msg = f"[{feature} / {milestone}] Module '{module.__name__}' missing required symbol '{attr_name}'."
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    return getattr(module, attr_name)


def require_artifact(
    path: str | Path,
    *,
    feature: str,
    milestone: str,
    min_bytes: int = 1,
    hint: str = "",
) -> Path:
    """Assert that a required file artifact exists and meets min_bytes, or fail loudly."""
    p = Path(path)
    if not p.exists():
        msg = f"[{feature} / {milestone}] Required artifact missing: {p}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    if not p.is_file():
        msg = f"[{feature} / {milestone}] Required artifact is not a file: {p}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    size = p.stat().st_size
    if size < min_bytes:
        msg = f"[{feature} / {milestone}] Artifact too small ({size} < {min_bytes} bytes): {p}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    return p


def require_dir(
    path: str | Path,
    *,
    feature: str,
    milestone: str,
    hint: str = "",
) -> Path:
    """Assert that a required directory exists, or fail loudly."""
    p = Path(path)
    if not p.is_dir():
        msg = f"[{feature} / {milestone}] Required directory missing: {p}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    return p


def require_executable(
    path_or_name: str | Path,
    *,
    feature: str,
    milestone: str,
    hint: str = "",
) -> str:
    """Assert that a required executable binary exists and is executable, or fail loudly."""
    raw = str(path_or_name)
    candidate = Path(raw)
    if candidate.is_file():
        resolved = str(candidate)
    else:
        resolved = shutil.which(raw) or ""
    if not resolved or not os.access(resolved, os.X_OK):
        msg = f"[{feature} / {milestone}] Required executable missing or not executable: {raw}"
        if hint:
            msg += f" | Fix: {hint}"
        pytest.fail(msg, pytrace=False)
    return resolved


def inspect_png(path: str | Path) -> tuple[int, int, int]:
    """Return (file_size_bytes, width, height) for a PNG file, raising AssertionError if corrupt."""
    p = Path(path)
    assert p.is_file(), f"PNG file does not exist: {p}"
    data = p.read_bytes()
    assert len(data) >= 24, f"PNG file truncated ({len(data)} bytes): {p}"
    assert data[:8] == PNG_SIGNATURE, f"Invalid PNG magic header in {p}: {data[:8]!r}"
    ihdr_len = struct.unpack(">I", data[8:12])[0]
    ihdr_type = data[12:16]
    assert ihdr_type == b"IHDR" and ihdr_len == 13, f"Corrupt PNG IHDR chunk in {p}: {ihdr_type!r} len={ihdr_len}"
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0, f"Invalid PNG dimensions {width}x{height} in {p}"
    return len(data), int(width), int(height)


def assert_valid_png(
    path: str | Path,
    *,
    min_bytes: int = 1024,
    min_width: int = 1,
    min_height: int = 1,
) -> tuple[int, int, int]:
    """Validate PNG header, minimum file size, and minimum dimensions."""
    size, width, height = inspect_png(path)
    assert size >= min_bytes, f"PNG {path} too small: {size} < {min_bytes} bytes"
    assert width >= min_width, f"PNG {path} width too small: {width} < {min_width}px"
    assert height >= min_height, f"PNG {path} height too small: {height} < {min_height}px"
    return size, width, height


def assert_valid_png_bytes(
    data: bytes,
    *,
    min_bytes: int = 1024,
    min_width: int = 1,
    min_height: int = 1,
    label: str = "response",
) -> tuple[int, int, int]:
    """Validate raw PNG bytes (e.g. from HTTP response)."""
    assert len(data) >= max(24, min_bytes), f"PNG {label} too small: {len(data)} < {min_bytes} bytes"
    assert data[:8] == PNG_SIGNATURE, f"Invalid PNG magic bytes in {label}: {data[:8]!r}"
    assert data[12:16] == b"IHDR", f"Missing IHDR chunk in {label}"
    width, height = struct.unpack(">II", data[16:24])
    assert width >= min_width and height >= min_height, (
        f"PNG {label} dimensions {width}x{height} below minimum {min_width}x{min_height}"
    )
    return len(data), int(width), int(height)


def is_local_or_safe_url(url: str) -> bool:
    """Return True iff URL is localhost/loopback, relative, or data:/blob:/about:."""
    raw = (url or "").strip()
    if not raw:
        return True
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme in ALLOWED_SCHEMES:
        return True
    if scheme in {"http", "https"}:
        host = (parsed.hostname or "").lower()
        return host in LOCAL_HOSTS
    return False


def assert_zero_cdn_requests(urls: Iterable[str]) -> None:
    """Assert that every recorded request URL is localhost-only / zero external CDN."""
    offending = [u for u in urls if not is_local_or_safe_url(u)]
    assert not offending, f"External/CDN network requests detected (zero-CDN violation): {offending}"


def assert_zero_cdn_in_text(text: str, *, source_name: str = "asset") -> None:
    """Assert that HTML/CSS/JS asset text references zero external CDN or non-localhost URLs."""
    violations: list[str] = []
    for pat in KNOWN_CDN_PATTERNS:
        for match in pat.finditer(text):
            violations.append(match.group(0))
    for match in URL_ATTR_RE.finditer(text):
        url = next((g for g in match.groups() if g), "")
        if url and url not in ALLOWED_XML_NS and not is_local_or_safe_url(url):
            violations.append(url)
    assert not violations, f"External/CDN URL references found in {source_name}: {sorted(set(violations))}"


def clock_reserve_upper_bound(
    *,
    clock_before_sec: float,
    inc_sec: float = 0.0,
    reserve_sec: float = 0.3,
) -> float:
    """Exact PROJECT.md upper reserve bound for positive clocks."""
    return max(0.05, min(float(clock_before_sec) - float(reserve_sec), float(clock_before_sec) * 0.45 + float(inc_sec)))


def assert_clock_reserve_safe(
    think_sec: float,
    *,
    clock_before_sec: float,
    inc_sec: float = 0.0,
    reserve_sec: float = 0.3,
    tol: float = 1e-3,
) -> None:
    """Assert that a predicted/sampled think time obeys the clock-reserve guard and never flags."""
    assert math.isfinite(think_sec), f"Non-finite think_sec: {think_sec}"
    assert think_sec >= 0.0, f"Negative think_sec: {think_sec}"
    if clock_before_sec > 0.0:
        upper = clock_reserve_upper_bound(
            clock_before_sec=clock_before_sec,
            inc_sec=inc_sec,
            reserve_sec=reserve_sec,
        )
        assert think_sec <= upper + tol, (
            f"Clock reserve guard violated: think_sec={think_sec:.4f}s > upper={upper:.4f}s "
            f"(clock={clock_before_sec:.3f}s, inc={inc_sec:.3f}s, reserve={reserve_sec:.3f}s)"
        )
        if clock_before_sec > 0.05 + tol:
            assert think_sec < clock_before_sec, (
                f"Engine flagged on time: think_sec={think_sec:.4f}s >= clock={clock_before_sec:.4f}s"
            )


def parse_pgn_clocks(pgn_text: str) -> tuple[chess.pgn.Game, list[str], list[float | None]]:
    """Parse PGN text with python-chess and extract mainline UCI moves and [%clk] values."""
    assert isinstance(pgn_text, str) and pgn_text.strip(), "Empty PGN text"
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    assert game is not None, f"python-chess could not parse PGN:\n{pgn_text[:400]}"
    moves_uci: list[str] = []
    clocks: list[float | None] = []
    for node in game.mainline():
        assert node.move is not None
        moves_uci.append(node.move.uci())
        clocks.append(node.clock())
    return game, moves_uci, clocks


def assert_all_finite(values: Sequence[float], *, label: str = "values") -> None:
    """Assert every numeric entry is finite (no NaN/Inf)."""
    bad = [(i, v) for i, v in enumerate(values) if not math.isfinite(float(v))]
    assert not bad, f"Non-finite values in {label}: {bad[:5]}"
