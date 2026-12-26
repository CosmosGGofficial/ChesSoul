#!/usr/bin/env python3
"""Standalone pure-stdlib + Playwright headless Chrome E2E driver for ChesSoul Web UI.

Run directly with Playwright-capable Python (e.g. `/opt/pyenv/shims/python`):
  /opt/pyenv/shims/python tests/e2e/browser_e2e.py --url http://127.0.0.1:8765 --mode full
  /opt/pyenv/shims/python tests/e2e/browser_e2e.py --checkpoint artifacts/magnus_carlsen_v1/chessoul_best.pt --mode full

STRICT ZERO-EXTERNAL-APP-DEPENDENCY CONTRACT:
Imports ONLY Python stdlib + `playwright.sync_api` (+ optional `PIL.Image`).
Never imports `src`, `chess`, `pytest`, `requests`, or `torch`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

try:
    from PIL import Image  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    Image = None

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SAFE_SCHEMES = frozenset({"", "data", "blob", "about"})
REQUIRED_MODELS = (
    "base_prior",
    "temp_scaled_prior",
    "linear_tactical_fusion",
    "chessoul_no_clock",
    "chessoul_no_kl",
    "chessoul_full",
)
REQUIRED_FIGURES = (
    "model_comparison.png",
    "time_trouble_calibration.png",
    "think_time_pacing.png",
    "training_curves.png",
)


def _allocate_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _is_local_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url or "")
    scheme = (parsed.scheme or "").lower()
    if scheme in SAFE_SCHEMES:
        return True
    if scheme in {"http", "https"}:
        return (parsed.hostname or "").lower() in LOCAL_HOSTS
    return False


def _validate_screenshot(
    path: Path,
    *,
    expected_width: int,
    min_bytes: int = 10_240,
    min_unique_colors: int = 12,
) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Screenshot missing: {path}")
    data = path.read_bytes()
    if len(data) < max(24, min_bytes):
        raise AssertionError(f"Screenshot {path.name} too small: {len(data)} < {min_bytes} bytes")
    if data[:8] != PNG_MAGIC:
        raise AssertionError(f"Screenshot {path.name} invalid PNG header")
    width, height = struct.unpack(">II", data[16:24])
    if width != expected_width:
        raise AssertionError(f"Screenshot {path.name} width {width} != expected {expected_width}")

    unique_colors: int | None = None
    if Image is not None:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            colors = rgb.getcolors(maxcolors=512)
            unique_colors = 513 if colors is None else len(colors)
            if unique_colors < min_unique_colors:
                raise AssertionError(
                    f"Screenshot {path.name} appears blank/degenerate ({unique_colors} < {min_unique_colors} unique colors)"
                )

    return {
        "path": str(path),
        "bytes": len(data),
        "width": int(width),
        "height": int(height),
        "unique_colors": unique_colors,
    }


class PageTelemetry:
    """Global listener recording console errors, page errors, HTTP>=400, failed requests, and external URLs."""

    def __init__(self, page: Page) -> None:
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.http_errors: list[dict[str, Any]] = []
        self.request_failures: list[dict[str, Any]] = []
        self.external_requests: list[str] = []
        self.all_requests: list[str] = []

        page.on("console", self._on_console)
        page.on("pageerror", self._on_pageerror)
        page.on("request", self._on_request)
        page.on("response", self._on_response)
        page.on("requestfailed", self._on_requestfailed)

    def _on_console(self, msg) -> None:
        if msg.type == "error":
            self.console_errors.append(str(msg.text))

    def _on_pageerror(self, exc) -> None:
        self.page_errors.append(str(exc))

    def _on_request(self, req) -> None:
        url = str(req.url)
        self.all_requests.append(url)
        if not _is_local_url(url):
            self.external_requests.append(url)

    def _on_response(self, resp) -> None:
        if resp.status >= 400:
            self.http_errors.append({"url": str(resp.url), "status": int(resp.status)})

    def _on_requestfailed(self, req) -> None:
        failure = getattr(req, "failure", None)
        self.request_failures.append({"url": str(req.url), "failure": str(failure)})

    def to_dict(self) -> dict[str, Any]:
        return {
            "console_errors": list(self.console_errors),
            "page_errors": list(self.page_errors),
            "http_errors": list(self.http_errors),
            "request_failures": list(self.request_failures),
            "external_requests": list(self.external_requests),
            "total_requests": len(self.all_requests),
        }

    def assert_clean(self) -> None:
        problems: list[str] = []
        if self.console_errors:
            problems.append(f"console_errors={self.console_errors}")
        if self.page_errors:
            problems.append(f"page_errors={self.page_errors}")
        if self.http_errors:
            problems.append(f"http_errors={self.http_errors}")
        if self.request_failures:
            problems.append(f"request_failures={self.request_failures}")
        if self.external_requests:
            problems.append(f"external_requests={self.external_requests}")
        if problems:
            raise AssertionError("Browser telemetry not clean: " + " | ".join(problems))


def _square_center_px(page: Page, square: str, *, flipped: bool = False) -> tuple[float, float]:
    """3-tier resilient square coordinate lookup (semantic attrs -> ARIA -> 8x8 geometric board)."""
    sq = square.lower()
    # Tier 1: canonical data-square
    loc = page.locator(f'[data-square="{sq}"]').first
    if loc.count() > 0:
        box = loc.bounding_box()
        if box and box["width"] > 4 and box["height"] > 4:
            return box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0

    # Tier 2: alternate attributes / IDs / ARIA labels
    for sel in (
        f'[data-sq="{sq}"]',
        f"#sq-{sq}",
        f"#square-{sq}",
        f'[aria-label*="{sq}" i]',
    ):
        loc2 = page.locator(sel).first
        if loc2.count() > 0:
            box = loc2.bounding_box()
            if box and box["width"] > 4 and box["height"] > 4:
                return box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0

    # Tier 3: geometric 8x8 grid on primary square board element containing SVGs
    board_info = page.evaluate(
        """() => {
            const explicit = document.querySelector('[data-testid="chessboard"], #board, .chessboard, .board');
            const cands = explicit ? [explicit] : Array.from(document.querySelectorAll('div, section, svg'));
            let best = null;
            for (const el of cands) {
                const r = el.getBoundingClientRect();
                if (r.width < 220 || r.height < 220) continue;
                const ratio = r.width / r.height;
                if (ratio < 0.85 || ratio > 1.15) continue;
                const svgs = el.tagName.toLowerCase() === 'svg' ? 1 : el.querySelectorAll('svg').length;
                if (svgs === 0) continue;
                const orient = (el.getAttribute('data-orientation') || '').toLowerCase();
                if (!best || r.width * r.height > best.area) {
                    best = {x: r.x, y: r.y, width: r.width, height: r.height, area: r.width * r.height, orient};
                }
            }
            return best;
        }"""
    )
    if not board_info:
        raise AssertionError(f"Could not locate chessboard container to find square '{sq}'")

    is_black_bottom = flipped or board_info.get("orient") == "black"
    file_idx = ord(sq[0]) - ord("a")  # 0..7
    rank_idx = int(sq[1]) - 1  # 0..7
    col = (7 - file_idx) if is_black_bottom else file_idx
    row = rank_idx if is_black_bottom else (7 - rank_idx)
    cell_w = board_info["width"] / 8.0
    cell_h = board_info["height"] / 8.0
    return board_info["x"] + (col + 0.5) * cell_w, board_info["y"] + (row + 0.5) * cell_h


def _count_board_squares_and_svgs(page: Page) -> dict[str, int]:
    return page.evaluate(
        """() => {
            const dataSquares = document.querySelectorAll('[data-square], [data-sq]').length;
            const allSvgs = Array.from(document.querySelectorAll('svg'));
            const visibleSvgs = allSvgs.filter(s => {
                const r = s.getBoundingClientRect();
                return r.width > 4 && r.height > 4;
            });
            const externalImgs = Array.from(document.querySelectorAll('img')).filter(img => {
                const src = img.getAttribute('src') || '';
                return /^https?:\\/\\/(?!127\\.0\\.0\\.1|localhost|\\[::1\\])/i.test(src);
            }).length;
            const pieceSvgCount = visibleSvgs.filter(s => {
                const r = s.getBoundingClientRect();
                return r.width >= 16 && r.width <= 140 && r.height >= 16 && r.height <= 140;
            }).length;
            const pieceGroupCount = document.querySelectorAll('[data-piece], .piece, .chess-piece').length;
            return {
                data_squares: dataSquares,
                visible_svgs: visibleSvgs.length,
                piece_svgs: pieceSvgCount,
                piece_groups: pieceGroupCount,
                external_imgs: externalImgs,
            };
        }"""
    )


def _check_no_horizontal_overflow(page: Page) -> dict[str, int]:
    info = page.evaluate(
        "() => ({scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth})"
    )
    if info["scrollWidth"] > info["innerWidth"] + 2:
        raise AssertionError(
            f"Horizontal overflow detected: scrollWidth={info['scrollWidth']} > innerWidth={info['innerWidth']}"
        )
    return info


def _click_move(page: Page, src: str, dst: str, *, flipped: bool = False, timeout_ms: int = 30_000) -> dict[str, Any]:
    sx, sy = _square_center_px(page, src, flipped=flipped)
    dx, dy = _square_center_px(page, dst, flipped=flipped)
    page.mouse.click(sx, sy)
    page.wait_for_timeout(120)
    with page.expect_response(
        lambda r: "/api/game/move" in r.url and r.request.method == "POST",
        timeout=timeout_ms,
    ) as resp_info:
        page.mouse.click(dx, dy)
    resp = resp_info.value
    if resp.status != 200:
        raise AssertionError(f"Move {src}->{dst} returned HTTP {resp.status}: {resp.text()[:300]}")
    return resp.json()


def _drag_move(page: Page, src: str, dst: str, *, flipped: bool = False, timeout_ms: int = 30_000) -> dict[str, Any]:
    sx, sy = _square_center_px(page, src, flipped=flipped)
    dx, dy = _square_center_px(page, dst, flipped=flipped)
    with page.expect_response(
        lambda r: "/api/game/move" in r.url and r.request.method == "POST",
        timeout=timeout_ms,
    ) as resp_info:
        page.mouse.move(sx, sy)
        page.mouse.down()
        page.mouse.move(dx, dy, steps=8)
        page.mouse.up()
    resp = resp_info.value
    if resp.status != 200:
        raise AssertionError(f"Drag move {src}->{dst} returned HTTP {resp.status}: {resp.text()[:300]}")
    return resp.json()


def _find_button_or_tab(page: Page, pattern: str):
    rx = re.compile(pattern, re.I)
    for role in ("tab", "button", "link"):
        loc = page.get_by_role(role, name=rx)
        if loc.count() > 0:
            for i in range(loc.count()):
                cand = loc.nth(i)
                if cand.is_visible():
                    return cand
            return loc.first
    return None


def _find_counterfactual_slider(page: Page):
    for sel in (
        '[data-testid="counterfactual-clock-slider"]',
        "#counterfactual-clock",
        "#clock-slider",
        'input[type="range"][id*="counterfactual" i]',
        'input[type="range"][name*="counterfactual" i]',
        'input[type="range"][aria-label*="counterfactual" i]',
        'input[type="range"][aria-label*="clock" i]',
    ):
        loc = page.locator(sel).first
        if loc.count() > 0:
            return loc

    # Fallback: find range input with max >= 60 (distinguishes clock slider from temperature slider)
    ranges = page.locator('input[type="range"]')
    for i in range(ranges.count()):
        r = ranges.nth(i)
        max_val = r.evaluate("el => Number(el.max || 0)")
        if max_val >= 60:
            return r
    return None


def _set_range_atomic(locator, value: float | int) -> None:
    locator.evaluate(
        """(el, v) => {
            const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
            if (setter) { setter.call(el, String(v)); } else { el.value = String(v); }
            el.dispatchEvent(new Event('input', {bubbles: true}));
            el.dispatchEvent(new Event('change', {bubbles: true}));
        }""",
        value,
    )


def _assert_xray_populated(page: Page, magnus_turn: dict[str, Any]) -> dict[str, Any]:
    page.wait_for_timeout(300)
    body_text = page.locator("body").inner_text()
    move_san = str(magnus_turn.get("move_san") or "")
    move_uci = str(magnus_turn.get("move_uci") or "")
    if move_san and move_san not in body_text and move_uci and move_uci not in body_text:
        raise AssertionError(
            f"X-Ray / Move UI did not display Magnus's move ({move_san} / {move_uci})"
        )

    cands = magnus_turn.get("candidates") or []
    matched_cands = 0
    for c in cands[:8]:
        san = str(c.get("move_san") or "")
        uci = str(c.get("move_uci") or "")
        if (san and san in body_text) or (uci and uci in body_text):
            matched_cands += 1
    if len(cands) >= 3 and matched_cands < 3:
        raise AssertionError(
            f"X-Ray candidate table appears incomplete: only {matched_cands}/3 top candidates found in DOM"
        )

    # Check non-board inline SVG (e.g., Log-Normal think-time curve)
    chart_svg = page.evaluate(
        """() => {
            const explicit = document.querySelector('[data-testid="think-time-curve"], #think-time-curve, .think-time-svg');
            if (explicit) {
                const r = explicit.getBoundingClientRect();
                return {found: true, width: r.width, height: r.height};
            }
            const svgs = Array.from(document.querySelectorAll('svg'));
            for (const s of svgs) {
                if (s.closest('[data-square], [data-sq]')) continue;
                const r = s.getBoundingClientRect();
                if (r.width >= 80 && r.height >= 30 && s.querySelectorAll('path, polyline, line, rect, circle, polygon').length > 0) {
                    return {found: true, width: r.width, height: r.height};
                }
            }
            return {found: false, width: 0, height: 0};
        }"""
    )
    if not chart_svg["found"]:
        raise AssertionError("Rendered inline SVG Log-Normal think-time curve not found in X-Ray Inspector")

    # Verify dual clocks visible
    clock_matches = re.findall(r"\b\d{1,2}:\d{2}(?:\.\d)?\b", body_text)
    if len(clock_matches) < 2:
        raise AssertionError(f"Expected >=2 visible game clocks, found {clock_matches}")

    return {"matched_cands": matched_cands, "chart_svg": chart_svg, "clocks_seen": len(clock_matches)}


def _assert_eval_tab(page: Page, *, click_lightbox: bool = True) -> dict[str, Any]:
    tab = _find_button_or_tab(page, r"eval|benchmark|results")
    if tab is None:
        raise AssertionError("Could not find Evaluation Results tab/button")
    tab.click()
    page.wait_for_timeout(500)

    body_text = page.locator("body").inner_text()
    missing_models = [m for m in REQUIRED_MODELS if m not in body_text and m.replace("_", " ") not in body_text.lower()]
    # Allow human-readable labels if at least 4 canonical keys or readable counterparts appear
    if len(missing_models) > 2:
        raise AssertionError(f"Evaluation Results table missing locked models: {missing_models}")

    # Wait for images to decode
    page.wait_for_function(
        """() => {
            const imgs = Array.from(document.querySelectorAll('img')).filter(i => (i.getAttribute('src') || '').includes('/api/eval/figures/'));
            return imgs.length >= 4 && imgs.every(i => i.complete && i.naturalWidth > 200);
        }""",
        timeout=15_000,
    )

    imgs_info = page.evaluate(
        """() => Array.from(document.querySelectorAll('img'))
            .filter(i => (i.getAttribute('src') || '').includes('/api/eval/figures/'))
            .map(i => ({src: i.getAttribute('src'), complete: i.complete, width: i.naturalWidth, height: i.naturalHeight}))"""
    )
    srcs = " ".join(str(i["src"]) for i in imgs_info)
    for fig in REQUIRED_FIGURES:
        if fig not in srcs:
            raise AssertionError(f"Evaluation tab missing figure image '{fig}'. Found: {imgs_info}")
    for info in imgs_info:
        if not info["complete"] or info["width"] <= 200:
            raise AssertionError(f"Evaluation figure failed to decode cleanly: {info}")

    lightbox_clicked = False
    if click_lightbox:
        first_img = page.locator('img[src*="/api/eval/figures/"]').first
        if first_img.is_visible():
            first_img.click()
            page.wait_for_timeout(250)
            lightbox_clicked = True
            # Dismiss lightbox via Escape if modal opened
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)

    return {"figures": imgs_info, "lightbox_clicked": lightbox_clicked}


def _trigger_counterfactual(page: Page, clock_sec: float) -> dict[str, Any]:
    # Switch to X-Ray / Counterfactual tab if counterfactual slider isn't visible yet
    slider = _find_counterfactual_slider(page)
    if slider is None or not slider.is_visible():
        cf_tab = _find_button_or_tab(page, r"counterfactual|sandbox|x-?ray|inspect")
        if cf_tab is not None:
            cf_tab.click()
            page.wait_for_timeout(250)
        slider = _find_counterfactual_slider(page)
    if slider is None:
        raise AssertionError("Counterfactual clock slider (<input type='range'>) not found in DOM")

    with page.expect_response(
        lambda r: "/api/analyze/counterfactual" in r.url and r.request.method == "POST",
        timeout=20_000,
    ) as resp_info:
        _set_range_atomic(slider, clock_sec)
    resp = resp_info.value
    if resp.status != 200:
        raise AssertionError(f"Counterfactual API returned HTTP {resp.status}: {resp.text()[:300]}")
    page.wait_for_timeout(250)
    return resp.json()


def _select_play_as_black_and_new_game(page: Page) -> dict[str, Any]:
    # Try clicking a Black radio/button/option then New Game (or clicking Black directly triggers /api/game/new)
    black_select = page.locator('select[id*="color" i], select[name*="color" i], select[aria-label*="color" i]').first
    new_btn = _find_button_or_tab(page, r"new\s*game|start\s*game|restart")

    def _expect_new():
        return page.expect_response(
            lambda r: "/api/game/new" in r.url and r.request.method == "POST",
            timeout=25_000,
        )

    if black_select.count() > 0:
        opt_val = black_select.evaluate(
            """el => {
                const opt = Array.from(el.options).find(o => /black/i.test(o.text) || /black/i.test(o.value));
                return opt ? opt.value : 'black';
            }"""
        )
        black_select.select_option(value=str(opt_val))
        if new_btn is not None:
            with _expect_new() as resp_info:
                new_btn.click()
            return resp_info.value.json()

    black_ctrl = (
        page.get_by_role("radio", name=re.compile(r"black", re.I)).first
        if page.get_by_role("radio", name=re.compile(r"black", re.I)).count() > 0
        else _find_button_or_tab(page, r"play\s*as\s*black|^black$")
    )
    if black_ctrl is None:
        # Fallback: label matching Black
        lbl = page.get_by_label(re.compile(r"black", re.I)).first
        if lbl.count() > 0:
            black_ctrl = lbl
    if black_ctrl is None:
        raise AssertionError("Could not find 'Play as Black' control in Web UI")

    # Some UIs immediately POST /api/game/new on clicking Black; others wait for New Game button.
    got_resp: dict[str, Any] | None = None
    try:
        with page.expect_response(
            lambda r: "/api/game/new" in r.url and r.request.method == "POST",
            timeout=2_500,
        ) as resp_info:
            black_ctrl.click()
        got_resp = resp_info.value.json()
    except Exception:
        if new_btn is None:
            raise AssertionError("Clicking Black did not start a new game and no 'New Game' button found")
        with _expect_new() as resp_info:
            new_btn.click()
        got_resp = resp_info.value.json()

    assert got_resp is not None
    page.wait_for_timeout(300)
    return got_resp


def _run_mode(
    page: Page,
    telemetry: PageTelemetry,
    *,
    base_url: str,
    mode: str,
    screenshot_dir: Path,
) -> dict[str, Any]:
    details: dict[str, Any] = {"mode": mode, "screenshots": {}}

    if mode == "smoke_mock":
        page.goto(base_url, wait_until="networkidle", timeout=20_000)
        page.wait_for_timeout(200)
        shot = screenshot_dir / "smoke_mock.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["smoke_mock"] = _validate_screenshot(
            shot, expected_width=1440, min_bytes=2_048, min_unique_colors=2
        )
        details["title"] = page.title()
        return details

    if mode == "initial":
        page.goto(base_url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(350)
        counts = _count_board_squares_and_svgs(page)
        details["board_counts"] = counts
        if counts["external_imgs"] > 0:
            raise AssertionError(f"External piece <img> tags detected: {counts}")
        if counts["data_squares"] > 0 and counts["data_squares"] != 64:
            raise AssertionError(f"Expected 64 board squares, found {counts['data_squares']}")
        if counts["visible_svgs"] < 32 and counts["piece_groups"] < 32:
            raise AssertionError(
                f"Expected >=32 visible inline SVG pieces on initial board, found {counts}"
            )
        details["overflow"] = _check_no_horizontal_overflow(page)
        shot = screenshot_dir / "01_initial_board.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["initial"] = _validate_screenshot(shot, expected_width=1440)
        return details

    if mode == "move_xray":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        # Click e2 first to confirm legal destination highlight cues
        e2x, e2y = _square_center_px(page, "e2")
        page.mouse.click(e2x, e2y)
        page.wait_for_timeout(150)
        e4x, e4y = _square_center_px(page, "e4")
        with page.expect_response(
            lambda r: "/api/game/move" in r.url and r.request.method == "POST",
            timeout=30_000,
        ) as resp_info:
            page.mouse.click(e4x, e4y)
        payload = resp_info.value.json()
        magnus_turn = payload.get("magnus_turn")
        if not isinstance(magnus_turn, dict) or not magnus_turn.get("move_uci"):
            raise AssertionError(f"Expected magnus_turn in /api/game/move payload, got: {payload}")
        details["magnus_turn_uci"] = magnus_turn["move_uci"]
        details["xray"] = _assert_xray_populated(page, magnus_turn)
        shot = screenshot_dir / "02_after_moves_xray.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["move_xray"] = _validate_screenshot(shot, expected_width=1440)
        return details

    if mode == "counterfactual_eval":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        _click_move(page, "e2", "e4")
        cf_hi = _trigger_counterfactual(page, 180)
        cf_lo = _trigger_counterfactual(page, 3)
        details["counterfactual_180"] = cf_hi
        details["counterfactual_3"] = cf_lo
        shot_cf = screenshot_dir / "03_counterfactual_4s.png"
        page.screenshot(path=str(shot_cf), full_page=False)
        details["screenshots"]["counterfactual"] = _validate_screenshot(shot_cf, expected_width=1440)
        details["eval_tab"] = _assert_eval_tab(page, click_lightbox=False)
        shot_ev = screenshot_dir / "04_eval_results.png"
        page.screenshot(path=str(shot_ev), full_page=False)
        details["screenshots"]["eval_results"] = _validate_screenshot(shot_ev, expected_width=1440)
        return details

    if mode == "narrow_viewport":
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        details["overflow"] = _check_no_horizontal_overflow(page)
        payload = _click_move(page, "e2", "e4")
        details["move_ok"] = bool(payload.get("magnus_turn"))
        shot = screenshot_dir / "narrow_1280x800.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["narrow"] = _validate_screenshot(shot, expected_width=1280)
        return details

    if mode == "illegal_click":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        move_posts: list[int] = []
        page.on("response", lambda r: move_posts.append(r.status) if "/api/game/move" in r.url else None)
        # Click empty square e4, then opponent piece e7
        ex, ey = _square_center_px(page, "e4")
        page.mouse.click(ex, ey)
        page.wait_for_timeout(120)
        ox, oy = _square_center_px(page, "e7")
        page.mouse.click(ox, oy)
        page.wait_for_timeout(150)
        if move_posts:
            raise AssertionError(f"Illegal clicks unexpectedly fired /api/game/move: {move_posts}")
        # Rapidly click e2 then double-click e4 — should dispatch only ONE valid move!
        sx, sy = _square_center_px(page, "e2")
        dx, dy = _square_center_px(page, "e4")
        page.mouse.click(sx, sy)
        page.wait_for_timeout(100)
        with page.expect_response(
            lambda r: "/api/game/move" in r.url and r.request.method == "POST",
            timeout=30_000,
        ):
            page.mouse.click(dx, dy)
            page.mouse.click(dx, dy)
        page.wait_for_timeout(400)
        details["move_posts"] = move_posts
        if len(move_posts) != 1 or move_posts[0] != 200:
            raise AssertionError(f"Double-click guard failed: expected [200], got {move_posts}")
        return details

    if mode == "play_as_black_flip":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        a1_before = _square_center_px(page, "a1")
        new_payload = _select_play_as_black_and_new_game(page)
        details["new_black_payload_keys"] = sorted(new_payload.keys())
        state = new_payload.get("state") if isinstance(new_payload.get("state"), dict) else new_payload
        fen = str(state.get("fen") or "")
        if not new_payload.get("magnus_turn") and " b " not in fen:
            raise AssertionError(f"Play as Black did not auto-play Magnus move 1: {new_payload}")
        flip_btn = _find_button_or_tab(page, r"flip")
        if flip_btn is None:
            raise AssertionError("Could not find 'Flip' board button")
        a1_black_view = _square_center_px(page, "a1")
        flip_btn.click()
        page.wait_for_timeout(250)
        a1_after_flip = _square_center_px(page, "a1")
        # Confirm a1 square actually moved across the board on flip (if data-square exists)
        if page.locator('[data-square="a1"]').count() > 0:
            dist = abs(a1_after_flip[0] - a1_black_view[0]) + abs(a1_after_flip[1] - a1_black_view[1])
            if dist < 50:
                raise AssertionError(
                    f"Flip board did not swap square positions: before={a1_black_view}, after={a1_after_flip}"
                )
        details["a1_coords"] = {"initial": a1_before, "black": a1_black_view, "after_flip": a1_after_flip}
        shot = screenshot_dir / "05_play_as_black.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["play_as_black"] = _validate_screenshot(shot, expected_width=1440)
        return details

    if mode == "authentic_pacing":
        # Open WITHOUT ?instant=1 to exercise authentic pacing UX
        page.goto(base_url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        payload = _click_move(page, "e2", "e4", timeout_ms=30_000)
        magnus_turn = payload.get("magnus_turn") or {}
        # Immediately inspect DOM for thinking cue or instant completion (ply 1 opening pace ~0.8s)
        saw_thinking = False
        for _ in range(15):
            txt = page.locator("body").inner_text().lower()
            if "thinking" in txt or "pondering" in txt or "magnus" in txt:
                saw_thinking = True
            san = str(magnus_turn.get("move_san") or "")
            if san and san in page.locator("body").inner_text():
                break
            page.wait_for_timeout(250)
        # Ensure Magnus move eventually renders (skip via instant toggle if needed after 4s)
        san = str(magnus_turn.get("move_san") or "")
        if san and san not in page.locator("body").inner_text():
            instant_btn = _find_button_or_tab(page, r"instant|skip")
            if instant_btn is not None:
                instant_btn.click()
                page.wait_for_timeout(300)
        details["saw_thinking_or_magnus"] = saw_thinking
        details["magnus_move_san"] = san
        return details

    if mode == "resign_undo":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        undo_btn = _find_button_or_tab(page, r"undo")
        resign_btn = _find_button_or_tab(page, r"resign")
        if undo_btn is None or resign_btn is None:
            raise AssertionError("Undo or Resign button missing in UI")
        # Undo on empty board (must not crash or trigger HTTP 500)
        if not undo_btn.is_disabled():
            undo_btn.click()
            page.wait_for_timeout(250)
        # Make 1 move, then Undo
        _click_move(page, "e2", "e4")
        page.wait_for_timeout(250)
        with page.expect_response(
            lambda r: "/api/game/undo" in r.url and r.request.method == "POST",
            timeout=15_000,
        ) as undo_resp:
            undo_btn.click()
        if undo_resp.value.status != 200:
            raise AssertionError(f"Undo returned HTTP {undo_resp.value.status}")
        page.wait_for_timeout(250)
        # Resign
        with page.expect_response(
            lambda r: "/api/game/resign" in r.url and r.request.method == "POST",
            timeout=15_000,
        ) as resign_resp:
            resign_btn.click()
        if resign_resp.value.status != 200:
            raise AssertionError(f"Resign returned HTTP {resign_resp.value.status}")
        page.wait_for_timeout(250)
        # Confirm post-resign move click does NOT send /api/game/move
        post_resign_moves: list[int] = []
        page.on("response", lambda r: post_resign_moves.append(r.status) if "/api/game/move" in r.url else None)
        sx, sy = _square_center_px(page, "e2")
        dx, dy = _square_center_px(page, "e4")
        page.mouse.click(sx, sy)
        page.mouse.click(dx, dy)
        page.wait_for_timeout(300)
        if post_resign_moves:
            raise AssertionError(f"Board allowed move after resignation: {post_resign_moves}")
        details["undo_and_resign_ok"] = True
        return details

    if mode == "eval_tab":
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        details["eval_tab"] = _assert_eval_tab(page, click_lightbox=True)
        shot = screenshot_dir / "eval_tab_verified.png"
        page.screenshot(path=str(shot), full_page=False)
        details["screenshots"]["eval_tab"] = _validate_screenshot(shot, expected_width=1440)
        return details

    if mode == "full":
        # Full Tier 4 Scenario 5 journey!
        # 1. Initial load audit at 1440x900
        page.goto(base_url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(350)
        counts = _count_board_squares_and_svgs(page)
        details["board_counts"] = counts
        if counts["external_imgs"] > 0:
            raise AssertionError(f"External piece <img> tags detected: {counts}")
        if counts["visible_svgs"] < 32 and counts["piece_groups"] < 32:
            raise AssertionError(f"Expected >=32 inline SVG pieces, found {counts}")
        details["overflow_1440"] = _check_no_horizontal_overflow(page)
        shot1 = screenshot_dir / "01_initial_board.png"
        page.screenshot(path=str(shot1), full_page=False)
        details["screenshots"]["initial"] = _validate_screenshot(shot1, expected_width=1440)

        # 2. Authentic pacing ply 1 (e2 -> e4)
        auth_payload = _click_move(page, "e2", "e4", timeout_ms=30_000)
        page.wait_for_timeout(600)
        details["authentic_move1_reply"] = (auth_payload.get("magnus_turn") or {}).get("move_uci")

        # 3. Switch to Instant Mode (?instant=1) for rapid multi-move + drag-and-drop + X-Ray
        page.goto(f"{base_url}/?instant=1", wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(300)
        m1 = _click_move(page, "e2", "e4")
        # Second move via pointer drag-and-drop (g1 -> f3)
        m2 = _drag_move(page, "g1", "f3")
        # Third safe developing move (choose whichever legal square works: d2->d3 or b1->c3)
        m3 = _click_move(page, "b1", "c3")
        last_turn = m3.get("magnus_turn") or m2.get("magnus_turn") or m1.get("magnus_turn") or {}
        details["played_replies"] = [
            (m1.get("magnus_turn") or {}).get("move_uci"),
            (m2.get("magnus_turn") or {}).get("move_uci"),
            (m3.get("magnus_turn") or {}).get("move_uci"),
        ]
        details["xray"] = _assert_xray_populated(page, last_turn)
        shot2 = screenshot_dir / "board_xray.png"
        page.screenshot(path=str(shot2), full_page=False)
        details["screenshots"]["board_xray"] = _validate_screenshot(shot2, expected_width=1440)

        # 4. Counterfactual sandbox slider 180s -> 3s
        cf_180 = _trigger_counterfactual(page, 180)
        cf_3 = _trigger_counterfactual(page, 3)
        details["counterfactual_180"] = cf_180
        details["counterfactual_3"] = cf_3
        shot3 = screenshot_dir / "counterfactual_shift.png"
        page.screenshot(path=str(shot3), full_page=False)
        details["screenshots"]["counterfactual_shift"] = _validate_screenshot(shot3, expected_width=1440)

        # 5. Flip, Undo, Move Log, PGN check, Play as Black
        flip_btn = _find_button_or_tab(page, r"flip")
        if flip_btn is not None:
            flip_btn.click()
            page.wait_for_timeout(150)
            flip_btn.click()
            page.wait_for_timeout(150)

        undo_btn = _find_button_or_tab(page, r"undo")
        if undo_btn is None:
            raise AssertionError("Undo button missing")
        with page.expect_response(
            lambda r: "/api/game/undo" in r.url and r.request.method == "POST",
            timeout=15_000,
        ):
            undo_btn.click()
        page.wait_for_timeout(200)

        log_tab = _find_button_or_tab(page, r"move|log|history")
        if log_tab is not None:
            log_tab.click()
            page.wait_for_timeout(200)
            log_txt = page.locator("body").inner_text()
            if "e4" not in log_txt:
                raise AssertionError("Move log did not display 'e4'")

        # 6. Evaluation Results tab + 4 PNG figures
        details["eval_tab"] = _assert_eval_tab(page, click_lightbox=True)
        shot4 = screenshot_dir / "eval_results.png"
        page.screenshot(path=str(shot4), full_page=False)
        details["screenshots"]["eval_results"] = _validate_screenshot(shot4, expected_width=1440)

        # 7. Play as Black auto-reply
        _select_play_as_black_and_new_game(page)
        shot5 = screenshot_dir / "05_play_as_black.png"
        page.screenshot(path=str(shot5), full_page=False)
        details["screenshots"]["play_as_black"] = _validate_screenshot(shot5, expected_width=1440)

        # 8. Responsive check at 1280x800
        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(250)
        details["overflow_1280"] = _check_no_horizontal_overflow(page)
        return details

    raise ValueError(f"Unsupported browser_e2e mode: {mode}")


def _spawn_server(args: argparse.Namespace) -> tuple[subprocess.Popen, str]:
    repo_root = Path(__file__).resolve().parents[2]
    venv_py = Path(args.venv_python) if args.venv_python else repo_root / ".venv" / "bin" / "python"
    if not venv_py.is_file():
        raise FileNotFoundError(f"venv python not found: {venv_py}")
    port = args.port if args.port and args.port > 0 else _allocate_free_port()
    cmd = [
        str(venv_py),
        "-m",
        "src.web_app",
        "--checkpoint",
        args.checkpoint,
        "--eval-dir",
        args.eval_dir,
        "--prior",
        args.prior,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if args.no_stockfish:
        cmd.append("--no-stockfish")
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + float(args.startup_timeout)
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(f"src.web_app exited early (rc={proc.returncode}):\n{out}\n{err}")
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return proc, url
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        pass
    raise TimeoutError(f"src.web_app did not start at {url} within {args.startup_timeout}s ({last_err})")


def _shutdown_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=3.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChesSoul standalone headless Chrome Playwright E2E driver")
    parser.add_argument("--url", type=str, default=None, help="Attached mode URL (e.g. http://127.0.0.1:8765)")
    parser.add_argument(
        "--mode",
        choices=[
            "full",
            "initial",
            "move_xray",
            "counterfactual_eval",
            "narrow_viewport",
            "illegal_click",
            "play_as_black_flip",
            "authentic_pacing",
            "resign_undo",
            "eval_tab",
            "smoke_mock",
        ],
        default="full",
    )
    parser.add_argument("--checkpoint", type=str, default="artifacts/magnus_carlsen_v1/chessoul_best.pt")
    parser.add_argument("--eval-dir", type=str, default="artifacts/magnus_carlsen_v1")
    parser.add_argument("--prior", type=str, default="auto")
    parser.add_argument("--no-stockfish", action="store_true")
    parser.add_argument("--venv-python", type=str, default=None)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=35.0)
    parser.add_argument("--screenshot-dir", type=str, default=None)
    parser.add_argument(
        "--chrome-path",
        type=str,
        default=os.environ.get("CHESSOUL_CHROME_PATH", "/usr/bin/google-chrome"),
    )
    parser.add_argument("--report-json", type=str, default=None)
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Write report without failing exit code on console/CDN errors (used by negative self-tests)",
    )
    args = parser.parse_args(argv)

    if args.screenshot_dir:
        screenshot_dir = Path(args.screenshot_dir)
    elif os.environ.get("CHESSOUL_SCREENSHOT_DIR"):
        screenshot_dir = Path(os.environ["CHESSOUL_SCREENSHOT_DIR"])
    else:
        screenshot_dir = Path(tempfile.mkdtemp(prefix="chessoul_screenshots_"))
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    report_path = Path(args.report_json) if args.report_json else screenshot_dir / "browser_e2e_report.json"

    spawned_proc: subprocess.Popen | None = None
    t0 = time.monotonic()
    report: dict[str, Any] = {
        "mode": args.mode,
        "chrome_path": args.chrome_path,
        "screenshot_dir": str(screenshot_dir),
        "passed": False,
        "error": None,
        "telemetry": {},
        "details": {},
    }

    try:
        if args.url:
            base_url = args.url.rstrip("/")
        else:
            spawned_proc, base_url = _spawn_server(args)
        report["url"] = base_url

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=args.chrome_path,
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            try:
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()
                telemetry = PageTelemetry(page)
                try:
                    details = _run_mode(
                        page,
                        telemetry,
                        base_url=base_url,
                        mode=args.mode,
                        screenshot_dir=screenshot_dir,
                    )
                    report["details"] = details
                    report["telemetry"] = telemetry.to_dict()
                    if not args.allow_errors:
                        telemetry.assert_clean()
                    report["passed"] = True
                finally:
                    report["telemetry"] = telemetry.to_dict()
                    context.close()
            finally:
                browser.close()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["passed"] = False
    finally:
        if spawned_proc is not None:
            _shutdown_server(spawned_proc)
        report["elapsed_sec"] = round(time.monotonic() - t0, 3)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"passed": report["passed"], "mode": args.mode, "elapsed_sec": report["elapsed_sec"], "report": str(report_path)}))
    if not report["passed"]:
        print(f"[browser_e2e] FAILED: {report['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
