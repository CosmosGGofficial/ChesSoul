"""Generalized chess dataset ingestion pipeline (Lichess, Chess.com, OTB PGN).

Fetches games for any PlayerProfile (default: Magnus Carlsen), parses moves,
%clk timestamps, arena berserk events, and time controls, deduplicates games,
assigns strict chronological game-level train/val/test splits, and writes
explicitly-typed Parquet shards plus a JSON manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.player_profile import PlayerProfile, profile_from_args

DEFAULT_USER_AGENT = "ChesSoul/0.1 (research; https://github.com/CosmosGGofficial/ChesSoul)"

DECISION_SCHEMA = pa.schema(
    [
        ("player_id", pa.string()),
        ("source", pa.string()),
        ("game_id", pa.string()),
        ("split", pa.string()),
        ("timestamp_utc", pa.int64()),
        ("date_iso", pa.string()),
        ("date_estimated", pa.bool_()),
        ("white_name", pa.string()),
        ("black_name", pa.string()),
        ("player_color", pa.string()),
        ("white_elo", pa.int32()),
        ("black_elo", pa.int32()),
        ("player_elo", pa.int32()),
        ("opp_elo", pa.int32()),
        ("result", pa.string()),
        ("player_score", pa.float32()),
        ("time_control_raw", pa.string()),
        ("time_class", pa.string()),
        ("base_sec", pa.float32()),
        ("inc_sec", pa.float32()),
        ("effective_base_sec", pa.float32()),
        ("effective_inc_sec", pa.float32()),
        ("is_berserk", pa.bool_()),
        ("has_clock", pa.bool_()),
        ("ply", pa.int32()),
        ("fen", pa.string()),
        ("prefix_uci", pa.string()),
        ("prefix_clocks_json", pa.string()),
        ("move_uci", pa.string()),
        ("move_san", pa.string()),
        ("num_legal_moves", pa.int32()),
        ("is_capture", pa.bool_()),
        ("is_check", pa.bool_()),
        ("is_promotion", pa.bool_()),
        ("is_castling", pa.bool_()),
        ("game_phase", pa.string()),
        ("clock_before_sec", pa.float32()),
        ("clock_after_sec", pa.float32()),
        ("opp_clock_sec", pa.float32()),
        ("think_time_sec", pa.float32()),
        ("prev_think_time_sec", pa.float32()),
        ("clock_fraction", pa.float32()),
        ("time_pressure_bucket", pa.string()),
        ("eco", pa.string()),
        ("opening", pa.string()),
        ("termination", pa.string()),
    ]
)

ALLOWED_VARIANTS = {"", "standard", "chess"}
_VALID_DATE_RE = re.compile(r"^(\d{4})\.(\d{2}|\?\?)\.(\d{2}|\?\?)$")
_VALID_TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})$")
_STAGE_TC_RE = re.compile(r"^(?:(\d+)/)?(\d+)(?:\+(\d+))?$")


def classify_time_class(base_sec: float | None, inc_sec: float | None) -> str:
    """Classify a time control using Lichess's 40-move effective-duration rule."""
    if base_sec is None:
        return "unknown"
    inc = inc_sec if inc_sec is not None else 0.0
    effective = base_sec + 40.0 * inc
    if effective < 180.0:
        return "bullet"
    if effective < 480.0:
        return "blitz"
    if effective < 1500.0:
        return "rapid"
    return "classical"


def parse_time_control(
    tc_raw: str | None, override_class: str | None = None
) -> tuple[float | None, float | None, str]:
    """Parse PGN TimeControl header into (base_sec, inc_sec, time_class).

    Handles formats such as ``"180+0"``, ``"180+2"``, ``"180"``, ``"600+5"``,
    multi-stage OTB ``"40/5400+30:1800+30"``, and correspondence ``"1/86400"``.
    """
    raw = (tc_raw or "").strip()
    if not raw or raw in {"-", "?"}:
        tcls = override_class.lower() if override_class else "unknown"
        return None, None, tcls

    # Daily / correspondence games use "1/86400" (moves/seconds with large denominator).
    first_stage = raw.split(":", 1)[0].strip()
    match = _STAGE_TC_RE.match(first_stage)
    if not match:
        tcls = override_class.lower() if override_class else "unknown"
        return None, None, tcls

    moves_str, base_str, inc_str = match.groups()
    base = float(base_str)
    inc = float(inc_str) if inc_str is not None else 0.0
    if moves_str is not None and int(moves_str) == 1 and base >= 3600.0:
        return base, inc, "correspondence"

    if override_class:
        return base, inc, override_class.lower()
    return base, inc, classify_time_class(base, inc)


def parse_utc_timestamp(headers: chess.pgn.Headers | dict[str, str]) -> tuple[int, str, bool]:
    """Extract UTC epoch seconds, ISO string, and date_estimated flag from PGN headers."""
    date_candidates = [headers.get("UTCDate", ""), headers.get("Date", "")]
    time_candidates = [
        headers.get("UTCTime", ""),
        headers.get("StartTime", ""),
        headers.get("Time", ""),
    ]

    year, month, day = 1970, 1, 1
    estimated = True
    for d_str in date_candidates:
        m = _VALID_DATE_RE.match((d_str or "").strip())
        if m:
            y_s, mo_s, dy_s = m.groups()
            year = int(y_s)
            month = int(mo_s) if mo_s != "??" else 1
            day = int(dy_s) if dy_s != "??" else 1
            estimated = mo_s == "??" or dy_s == "??"
            break

    hour, minute, second = 0, 0, 0
    for t_str in time_candidates:
        m = _VALID_TIME_RE.match((t_str or "").strip())
        if m:
            hour, minute, second = (int(g) for g in m.groups())
            break

    try:
        dt = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        dt = datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        estimated = True

    return int(dt.timestamp()), dt.strftime("%Y-%m-%dT%H:%M:%SZ"), estimated


def time_pressure_bucket(clock_fraction: float | None) -> str:
    """Group remaining clock fraction into the 4 standard temporal evaluation regimes."""
    if clock_fraction is None:
        return "unknown"
    if clock_fraction > 0.50:
        return "comfortable"
    if clock_fraction > 0.20:
        return "moderate"
    if clock_fraction > 0.05:
        return "pressured"
    return "critical"


def _compute_game_phase(board: chess.Board) -> str:
    """Classify board phase using ply count and non-pawn/non-king material."""
    material = 0
    values = {
        chess.PAWN: 0,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0,
    }
    for piece in board.piece_map().values():
        material += values[piece.piece_type]
    if material <= 26:
        return "endgame"
    if board.ply() < 16:
        return "opening"
    return "middlegame"


def _parse_elo(raw: str | None) -> int | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.isdigit():
        return int(s)
    return None


def _player_score(result: str, is_white: bool) -> float | None:
    res = (result or "").strip()
    if res == "1-0":
        return 1.0 if is_white else 0.0
    if res == "0-1":
        return 0.0 if is_white else 1.0
    if res == "1/2-1/2":
        return 0.5
    return None


def _extract_game_id(headers: chess.pgn.Headers | dict[str, str], source: str, moves_str: str) -> str:
    for key in ("GameId", "Site", "Link"):
        val = (headers.get(key) or "").strip()
        if val and val not in {"?", "-", "Chess.com", "Lichess"}:
            # Extract trailing ID for URLs like https://lichess.org/game/L07dBpjM
            if "/" in val:
                tail = val.rstrip("/").rsplit("/", 1)[-1]
                if tail:
                    return f"{source}:{tail}"
            else:
                return f"{source}:{val}"
    payload = "|".join(
        [
            source,
            headers.get("UTCDate", headers.get("Date", "")),
            headers.get("UTCTime", ""),
            headers.get("White", ""),
            headers.get("Black", ""),
            moves_str,
        ]
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{source}:{digest}"


def _matches_target_player(name: str, source: str, profile: PlayerProfile) -> bool:
    from src.player_profile import matches_player

    return matches_player(name, source, profile)


def _request_with_retry(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str | int] | None = None,
    timeout: int = 30,
    max_retries: int = 4,
    stream: bool = False,
) -> requests.Response:
    """Issue a GET request with exponential backoff on HTTP 429 and 5xx errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                url,
                headers=headers,
                params=params,
                timeout=timeout,
                stream=stream,
            )
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else min(2.0 ** (attempt + 1), 30.0)
                if attempt < max_retries - 1:
                    time.sleep(wait)
                    continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(min(2.0 ** (attempt + 1), 30.0))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch {url}")


def _split_pgn_stream(text: str) -> list[str]:
    """Parse a multi-game PGN string into individual PGN game strings."""
    games: list[str] = []
    handle = io.StringIO(text)
    while True:
        game = chess.pgn.read_game(handle)
        if game is None:
            break
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        games.append(game.accept(exporter))
    return games


def fetch_lichess_pgns(
    username: str,
    *,
    max_games: int = 100,
    time_classes: list[str] | None = None,
    since_ms: int | None = None,
    until_ms: int | None = None,
    token: str | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
) -> list[tuple[str, str | None]]:
    """Fetch public PGN games for a Lichess user via /api/games/user/{username}."""
    url = f"https://lichess.org/api/games/user/{username}"
    params: dict[str, str | int] = {
        "max": int(max_games),
        "clocks": "true",
        "evals": "false",
        "opening": "true",
        "pgnInJson": "false",
    }
    allowed_perfs = [tc for tc in (time_classes or []) if tc in {"bullet", "blitz", "rapid", "classical"}]
    if allowed_perfs:
        params["perfType"] = ",".join(allowed_perfs)
    if since_ms is not None:
        params["since"] = int(since_ms)
    if until_ms is not None:
        params["until"] = int(until_ms)

    headers = {
        "Accept": "application/x-chess-pgn",
        "User-Agent": user_agent,
    }
    auth_token = token or os.environ.get("LICHESS_TOKEN")
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    resp = _request_with_retry(url, headers=headers, params=params, timeout=60)
    pgns = _split_pgn_stream(resp.text)
    return [(pgn, None) for pgn in pgns]


def fetch_chesscom_pgns(
    username: str,
    *,
    max_games: int = 100,
    time_classes: list[str] | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
) -> list[tuple[str, str | None]]:
    """Fetch public PGN games for a Chess.com user, newest archives first."""
    user_lower = username.strip().lower()
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    archives_url = f"https://api.chess.com/pub/player/{user_lower}/games/archives"
    resp = _request_with_retry(archives_url, headers=headers, timeout=30)
    archive_urls: list[str] = list(resp.json().get("archives", []))
    allowed = {tc.lower() for tc in (time_classes or ["bullet", "blitz", "rapid", "classical"])}

    collected: list[tuple[str, str | None]] = []
    # Iterate newest-first so capped smoke tests fetch recent games immediately;
    # the caller sorts all unique games chronologically before splitting.
    for arch_url in reversed(archive_urls):
        if len(collected) >= max_games:
            break
        arch_resp = _request_with_retry(arch_url, headers=headers, timeout=60)
        games = list(arch_resp.json().get("games", []))
        for g in reversed(games):
            if g.get("rules") != "chess":
                continue
            tcls = (g.get("time_class") or "").lower()
            if tcls not in allowed:
                continue
            pgn = g.get("pgn")
            if not pgn:
                continue
            collected.append((pgn, tcls))
            if len(collected) >= max_games:
                break
        time.sleep(0.15)
    return collected


def iter_otb_pgns(pgn_path: str | Path, max_games: int | None = None) -> Iterator[tuple[str, str | None]]:
    """Stream individual PGN games from a local OTB PGN file."""
    path = Path(pgn_path)
    if not path.exists():
        raise FileNotFoundError(f"OTB PGN file not found: {path}")
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            if max_games is not None and count >= max_games:
                break
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
            yield game.accept(exporter), None
            count += 1


def parse_game_to_decision_rows(
    pgn_text: str,
    *,
    source: str,
    profile: PlayerProfile,
    time_class_override: str | None = None,
) -> tuple[dict | None, list[dict]]:
    """Parse a single PGN string into game metadata and target-player decision rows.

    Returns ``(None, [])`` when the game is a non-standard variant, uses a custom
    starting FEN, has an disallowed time class, or does not involve the target player.
    """
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return None, []

    headers = game.headers
    variant = (headers.get("Variant") or "").strip().lower()
    if variant not in ALLOWED_VARIANTS:
        return None, []
    if headers.get("SetUp", "").strip() == "1":
        return None, []
    if game.board().fen() != chess.STARTING_FEN:
        return None, []

    white_name = (headers.get("White") or "").strip()
    black_name = (headers.get("Black") or "").strip()
    white_match = _matches_target_player(white_name, source, profile)
    black_match = _matches_target_player(black_name, source, profile)
    if not white_match and not black_match:
        return None, []
    # Avoid ambiguity if a self-play exhibition matches both sides.
    if white_match and black_match:
        return None, []

    is_target_white = white_match
    tc_raw = (headers.get("TimeControl") or "").strip()
    base_sec, inc_sec, time_class = parse_time_control(tc_raw, override_class=time_class_override)
    if time_class == "correspondence":
        return None, []
    if profile.time_classes and time_class != "unknown" and time_class not in profile.time_classes:
        return None, []
    # OTB PGNs frequently lack TimeControl headers; allow "unknown" only for OTB.
    if time_class == "unknown" and source != "otb":
        return None, []

    ts_utc, date_iso, date_estimated = parse_utc_timestamp(headers)
    white_elo = _parse_elo(headers.get("WhiteElo"))
    black_elo = _parse_elo(headers.get("BlackElo"))
    result = (headers.get("Result") or "").strip()
    score = _player_score(result, is_target_white)

    board = chess.Board()
    prefix_ucis: list[str] = []
    clocks_history: list[float | None] = []
    last_clock: dict[bool, float | None] = {True: base_sec, False: base_sec}
    eff_base: dict[bool, float | None] = {True: base_sec, False: base_sec}
    eff_inc: dict[bool, float | None] = {True: inc_sec, False: inc_sec}
    berserk: dict[bool, bool] = {True: False, False: False}
    last_think: dict[bool, float | None] = {True: None, False: None}

    rows: list[dict] = []
    moves_for_hash: list[str] = []

    for node in game.mainline():
        move = node.move
        if move not in board.legal_moves:
            break
        ply = board.ply()
        turn = board.turn  # True = White, False = Black
        clk_after = node.clock()
        if clk_after is not None:
            clk_after = float(clk_after)

        # Detect Lichess arena berserk on each player's first move (Lichess only).
        if (
            source == "lichess"
            and ply in (0, 1)
            and base_sec is not None
            and base_sec > 0
            and clk_after is not None
            and clk_after <= 0.55 * base_sec
        ):
            berserk[turn] = True
            eff_base[turn] = 0.5 * base_sec
            eff_inc[turn] = 0.0
            last_clock[turn] = eff_base[turn]

        clk_before = last_clock[turn]
        opp_clk = last_clock[not turn]
        has_clock = clk_before is not None and clk_after is not None

        think_time: float | None = None
        if ply >= 2 and has_clock and clk_before is not None and clk_after is not None:
            inc_val = eff_inc[turn] if eff_inc[turn] is not None else 0.0
            raw_think = clk_before + inc_val - clk_after
            think_time = max(0.0, float(raw_think))

        row_clk_before: float | None = clk_before if has_clock else None
        row_opp_clk: float | None = opp_clk if has_clock else None
        clk_frac: float | None = None
        if has_clock and clk_before is not None and eff_base[turn] is not None and eff_base[turn] > 0:
            clk_frac = max(0.0, min(1.5, float(clk_before) / float(eff_base[turn])))

        opening_name = (headers.get("Opening") or "").strip()
        if not opening_name:
            eco_url = (headers.get("ECOUrl") or "").strip()
            if eco_url and "/openings/" in eco_url:
                slug = eco_url.rsplit("/openings/", 1)[-1].split("?", 1)[0].strip("/")
                opening_name = re.sub(r"[-_]+", " ", slug).strip()

        if turn == is_target_white and ply >= profile.min_ply:
            move_san = board.san(move)
            is_capture = board.is_capture(move)
            is_check = board.gives_check(move)
            is_promotion = move.promotion is not None
            is_castling = board.is_castling(move)
            num_legal = board.legal_moves.count()
            phase = _compute_game_phase(board)

            rows.append(
                {
                    "player_id": profile.player_id,
                    "source": source,
                    "game_id": "",  # populated after full mainline hash
                    "split": "",  # populated by build_dataset_splits
                    "timestamp_utc": ts_utc,
                    "date_iso": date_iso,
                    "date_estimated": date_estimated,
                    "white_name": white_name,
                    "black_name": black_name,
                    "player_color": "white" if is_target_white else "black",
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                    "player_elo": white_elo if is_target_white else black_elo,
                    "opp_elo": black_elo if is_target_white else white_elo,
                    "result": result,
                    "player_score": score,
                    "time_control_raw": tc_raw,
                    "time_class": time_class,
                    "base_sec": base_sec,
                    "inc_sec": inc_sec,
                    "effective_base_sec": eff_base[turn],
                    "effective_inc_sec": eff_inc[turn],
                    "is_berserk": berserk[turn],
                    "has_clock": has_clock,
                    "ply": ply,
                    "fen": board.fen(),
                    "prefix_uci": " ".join(prefix_ucis),
                    "prefix_clocks_json": json.dumps(clocks_history),
                    "move_uci": move.uci(),
                    "move_san": move_san,
                    "num_legal_moves": num_legal,
                    "is_capture": is_capture,
                    "is_check": is_check,
                    "is_promotion": is_promotion,
                    "is_castling": is_castling,
                    "game_phase": phase,
                    "clock_before_sec": row_clk_before,
                    "clock_after_sec": clk_after if has_clock else None,
                    "opp_clock_sec": row_opp_clk,
                    "think_time_sec": think_time,
                    "prev_think_time_sec": last_think[turn],
                    "clock_fraction": clk_frac,
                    "time_pressure_bucket": time_pressure_bucket(clk_frac),
                    "eco": (headers.get("ECO") or "").strip(),
                    "opening": opening_name,
                    "termination": (headers.get("Termination") or "").strip(),
                }
            )

        uci = move.uci()
        moves_for_hash.append(uci)
        prefix_ucis.append(uci)
        clocks_history.append(None if clk_after is None else round(clk_after, 2))
        if clk_after is not None:
            last_clock[turn] = clk_after
        if think_time is not None:
            last_think[turn] = think_time
        board.push(move)

    if not rows:
        return None, []

    moves_str = " ".join(moves_for_hash)
    game_id = _extract_game_id(headers, source, moves_str)
    moves_hash = hashlib.sha1(moves_str.encode("utf-8")).hexdigest()[:16]
    fallback_key = (ts_utc, white_name.lower(), black_name.lower(), moves_hash)
    for row in rows:
        row["game_id"] = game_id

    meta = {
        "game_id": game_id,
        "fallback_key": fallback_key,
        "source": source,
        "timestamp_utc": ts_utc,
        "date_iso": date_iso,
        "time_class": time_class,
        "num_rows": len(rows),
        "has_any_clock": any(r["has_clock"] for r in rows),
    }
    return meta, rows


def build_dataset_splits(
    games: list[tuple[dict, list[dict]]],
    profile: PlayerProfile,
    out_dir: str | Path,
) -> dict:
    """Deduplicate games, split strictly chronologically, verify invariants, and write Parquet."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    seen_fallbacks: set[tuple] = set()
    unique_games: list[tuple[dict, list[dict]]] = []
    duplicates_dropped = 0
    for meta, rows in games:
        gid = meta["game_id"]
        fkey = meta.get("fallback_key")
        if fkey is None:
            fkey = (
                meta.get("timestamp_utc"),
                meta.get("white_name"),
                meta.get("black_name"),
                meta.get("moves_hash") or gid,
            )
        if gid in seen_ids or fkey in seen_fallbacks:
            duplicates_dropped += 1
            continue
        seen_ids.add(gid)
        seen_fallbacks.add(fkey)
        unique_games.append((meta, rows))

    if not unique_games:
        raise ValueError(f"No valid games collected for player_id={profile.player_id!r}")

    # Strictly chronological sort by (timestamp_utc, game_id).
    unique_games.sort(key=lambda item: (item[0]["timestamp_utc"], item[0]["game_id"]))
    n_games = len(unique_games)
    r_train, r_val, _ = profile.split_ratios

    if n_games >= 3:
        n_train = max(1, min(n_games - 2, int(round(n_games * r_train))))
        n_val = max(1, min(n_games - n_train - 1, int(round(n_games * r_val))))
    elif n_games == 2:
        n_train, n_val = 1, 0
    else:
        n_train, n_val = 1, 0

    split_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_game_ids: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_ts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    all_rows: list[dict] = []

    for idx, (meta, rows) in enumerate(unique_games):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"
        meta["split"] = split
        split_game_ids[split].add(meta["game_id"])
        split_ts[split].append(meta["timestamp_utc"])
        for row in rows:
            row["split"] = split
            split_rows[split].append(row)
            all_rows.append(row)

    # Leakage and monotonicity invariants.
    assert split_game_ids["train"].isdisjoint(split_game_ids["val"]), "train/val game overlap"
    assert split_game_ids["train"].isdisjoint(split_game_ids["test"]), "train/test game overlap"
    assert split_game_ids["val"].isdisjoint(split_game_ids["test"]), "val/test game overlap"
    if split_ts["train"] and split_ts["val"]:
        assert max(split_ts["train"]) <= min(split_ts["val"]), "train/val timestamp order violated"
    if split_ts["val"] and split_ts["test"]:
        assert max(split_ts["val"]) <= min(split_ts["test"]), "val/test timestamp order violated"
    if split_ts["train"] and split_ts["test"]:
        assert max(split_ts["train"]) <= min(split_ts["test"]), "train/test timestamp order violated"

    def _write_parquet(rows_list: list[dict], path: Path) -> None:
        if rows_list:
            table = pa.Table.from_pylist(rows_list, schema=DECISION_SCHEMA)
        else:
            table = DECISION_SCHEMA.empty_table()
        pq.write_table(table, path)

    pid = profile.player_id
    files = {
        "all": out / f"{pid}_all.parquet",
        "train": out / f"{pid}_train.parquet",
        "val": out / f"{pid}_val.parquet",
        "test": out / f"{pid}_test.parquet",
    }
    _write_parquet(all_rows, files["all"])
    for sp in ("train", "val", "test"):
        _write_parquet(split_rows[sp], files[sp])

    # Unseen-position audit (FEN overlap between train and test).
    train_fens = {r["fen"] for r in split_rows["train"]}
    test_seen_fens = sum(1 for r in split_rows["test"] if r["fen"] in train_fens)
    clock_rows = sum(1 for r in all_rows if r["has_clock"])
    source_counts: dict[str, int] = {}
    tclass_counts: dict[str, int] = {}
    for meta, _ in unique_games:
        source_counts[meta["source"]] = source_counts.get(meta["source"], 0) + 1
        tclass_counts[meta["time_class"]] = tclass_counts.get(meta["time_class"], 0) + 1

    manifest = {
        "player_id": pid,
        "display_name": profile.display_name,
        "total_games": n_games,
        "duplicates_dropped": duplicates_dropped,
        "total_rows": len(all_rows),
        "clock_rows": clock_rows,
        "clock_coverage": round(clock_rows / max(1, len(all_rows)), 4),
        "sources": source_counts,
        "time_classes": tclass_counts,
        "splits": {
            sp: {
                "games": len(split_game_ids[sp]),
                "rows": len(split_rows[sp]),
                "min_timestamp_utc": min(split_ts[sp]) if split_ts[sp] else None,
                "max_timestamp_utc": max(split_ts[sp]) if split_ts[sp] else None,
            }
            for sp in ("train", "val", "test")
        },
        "test_fen_overlap_count": test_seen_fens,
        "test_fen_overlap_rate": round(test_seen_fens / max(1, len(split_rows["test"])), 4),
        "files": {k: str(v) for k, v in files.items()},
    }
    manifest_path = out / f"{pid}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def load_games_from_parquet(parquet_path: str | Path) -> list[tuple[dict, list[dict]]]:
    """Reconstruct (meta, rows) game tuples from an existing DECISION_SCHEMA Parquet file."""
    path = Path(parquet_path)
    if not path.exists():
        return []
    rows_all = pq.read_table(path).to_pylist()
    grouped: dict[str, list[dict]] = {}
    for r in rows_all:
        gid = str(r["game_id"])
        grouped.setdefault(gid, []).append(r)

    games: list[tuple[dict, list[dict]]] = []
    for gid, rows in grouped.items():
        rows.sort(key=lambda x: int(x["ply"]))
        first = rows[0]
        moves_str = " ".join(str(x["move_uci"]) for x in rows)
        moves_hash = hashlib.sha1(moves_str.encode("utf-8")).hexdigest()[:16]
        fallback_key = (
            int(first["timestamp_utc"]),
            str(first.get("white_name") or "").lower(),
            str(first.get("black_name") or "").lower(),
            moves_hash,
        )
        meta = {
            "game_id": gid,
            "fallback_key": fallback_key,
            "source": str(first["source"]),
            "timestamp_utc": int(first["timestamp_utc"]),
            "date_iso": str(first.get("date_iso") or ""),
            "time_class": str(first.get("time_class") or "unknown"),
            "num_rows": len(rows),
            "has_any_clock": any(bool(r.get("has_clock")) for r in rows),
        }
        games.append((meta, rows))
    return games


def run_dataset_prep(
    profile: PlayerProfile,
    *,
    out_dir: str | Path,
    max_lichess: int = 0,
    max_chesscom: int = 0,
    max_otb: int | None = None,
    lichess_token: str | None = None,
    skip_missing_otb: bool = True,
    merge_parquet_paths: list[str | Path] | None = None,
    since_ms: int | None = None,
) -> dict:
    """Fetch, parse, deduplicate, split, and save Parquet data for a PlayerProfile."""
    collected_games: list[tuple[dict, list[dict]]] = []

    for mp in merge_parquet_paths or []:
        existing = load_games_from_parquet(mp)
        if existing:
            print(f"[dataset_prep] Merged {len(existing)} existing games from {mp}")
            collected_games.extend(existing)

    if max_lichess > 0:
        for username in profile.lichess_usernames:
            print(f"[dataset_prep] Fetching up to {max_lichess} Lichess games for {username}...")
            try:
                pgns = fetch_lichess_pgns(
                    username,
                    max_games=max_lichess,
                    time_classes=profile.time_classes,
                    since_ms=since_ms,
                    token=lichess_token,
                )
            except requests.RequestException as exc:
                print(f"[dataset_prep]   WARN: Lichess fetch failed for {username}: {exc}")
                pgns = []
            parsed = 0
            for pgn_text, tc_override in pgns:
                meta, rows = parse_game_to_decision_rows(
                    pgn_text,
                    source="lichess",
                    profile=profile,
                    time_class_override=tc_override,
                )
                if meta is not None:
                    collected_games.append((meta, rows))
                    parsed += 1
            print(f"[dataset_prep]   Lichess {username}: {parsed}/{len(pgns)} games kept")

    if max_chesscom > 0:
        for username in profile.chesscom_usernames:
            print(f"[dataset_prep] Fetching up to {max_chesscom} Chess.com games for {username}...")
            pgns = fetch_chesscom_pgns(
                username,
                max_games=max_chesscom,
                time_classes=profile.time_classes,
            )
            parsed = 0
            for pgn_text, tc_override in pgns:
                meta, rows = parse_game_to_decision_rows(
                    pgn_text,
                    source="chesscom",
                    profile=profile,
                    time_class_override=tc_override,
                )
                if meta is not None:
                    collected_games.append((meta, rows))
                    parsed += 1
            print(f"[dataset_prep]   Chess.com {username}: {parsed}/{len(pgns)} games kept")

    for pgn_path in profile.otb_pgn_paths:
        path = Path(pgn_path)
        if not path.exists():
            if skip_missing_otb:
                print(f"[dataset_prep] Skipping absent OTB PGN: {path}")
                continue
            raise FileNotFoundError(f"OTB PGN file not found: {path}")
        print(f"[dataset_prep] Loading OTB games from {path}...")
        parsed = 0
        seen = 0
        for pgn_text, tc_override in iter_otb_pgns(path, max_games=max_otb):
            seen += 1
            meta, rows = parse_game_to_decision_rows(
                pgn_text,
                source="otb",
                profile=profile,
                time_class_override=tc_override,
            )
            if meta is not None:
                collected_games.append((meta, rows))
                parsed += 1
        print(f"[dataset_prep]   OTB {path.name}: {parsed}/{seen} games kept")

    manifest = build_dataset_splits(collected_games, profile, out_dir)
    print(
        f"[dataset_prep] Done: {manifest['total_games']} unique games, "
        f"{manifest['total_rows']} decisions (clock coverage {manifest['clock_coverage']:.1%}) "
        f"-> {out_dir}"
    )
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ChesSoul generalized dataset preparation pipeline")
    parser.add_argument("--profile", type=str, default=None, help="Path to player profile JSON")
    parser.add_argument("--player-id", type=str, default=None, help="Override player_id")
    parser.add_argument("--display-name", type=str, default=None, help="Override display_name")
    parser.add_argument("--lichess", nargs="*", default=None, help="Lichess username(s)")
    parser.add_argument("--chesscom", nargs="*", default=None, help="Chess.com username(s)")
    parser.add_argument("--otb-pgn", nargs="*", default=None, help="Local OTB PGN path(s)")
    parser.add_argument("--otb-alias", nargs="*", default=None, help="OTB PGN name alias(es)")
    parser.add_argument(
        "--merge-parquet",
        nargs="*",
        default=None,
        help="Optional existing DECISION_SCHEMA Parquet file(s) to merge and deduplicate",
    )
    parser.add_argument(
        "--time-classes",
        nargs="*",
        default=None,
        help="Allowed time classes (default: bullet blitz rapid classical)",
    )
    parser.add_argument("--min-ply", type=int, default=None, help="Minimum ply to include (default: 2)")
    parser.add_argument("--max-lichess", type=int, default=0, help="Max games per Lichess user")
    parser.add_argument("--max-chesscom", type=int, default=0, help="Max games per Chess.com user")
    parser.add_argument("--max-otb", type=int, default=None, help="Max games per OTB PGN file")
    parser.add_argument("--since-ms", type=int, default=None, help="Optional Lichess lower-bound epoch ms")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument(
        "--strict-otb",
        action="store_true",
        help="Fail instead of skipping if a configured OTB PGN path does not exist",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    profile = profile_from_args(
        profile_path=args.profile,
        player_id=args.player_id,
        display_name=args.display_name,
        lichess_usernames=args.lichess,
        chesscom_usernames=args.chesscom,
        otb_pgn_paths=args.otb_pgn,
        otb_name_aliases=args.otb_alias,
        time_classes=args.time_classes,
        min_ply=args.min_ply,
    )
    run_dataset_prep(
        profile,
        out_dir=args.out_dir,
        max_lichess=args.max_lichess,
        max_chesscom=args.max_chesscom,
        max_otb=args.max_otb,
        skip_missing_otb=not args.strict_otb,
        merge_parquet_paths=args.merge_parquet,
        since_ms=args.since_ms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
