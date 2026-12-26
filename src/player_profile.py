"""Generalized player profile specification and matching helpers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_TIME_CLASSES = ("bullet", "blitz", "rapid", "classical")


def _normalize_otb_name(name: str) -> str:
    """Lowercase and collapse punctuation/whitespace for OTB name matching."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
    return cleaned


def _otb_token_set(name: str) -> tuple[str, ...]:
    return tuple(sorted(_normalize_otb_name(name).split()))


@dataclass
class PlayerProfile:
    """Configuration defining any chess player across online and OTB sources."""

    player_id: str
    display_name: str
    lichess_usernames: list[str] = field(default_factory=list)
    chesscom_usernames: list[str] = field(default_factory=list)
    otb_pgn_paths: list[str] = field(default_factory=list)
    otb_name_aliases: list[str] = field(default_factory=list)
    time_classes: list[str] = field(default_factory=lambda: list(DEFAULT_TIME_CLASSES))
    min_ply: int = 2
    split_ratios: list[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])

    def __post_init__(self) -> None:
        if not self.player_id or not re.match(r"^[a-zA-Z0-9_-]+$", self.player_id):
            raise ValueError(
                f"player_id must contain only alphanumeric, '_' or '-' chars: {self.player_id!r}"
            )
        if len(self.split_ratios) != 3:
            raise ValueError("split_ratios must have length 3: [train, val, test]")
        total = sum(self.split_ratios)
        if total <= 0 or any(r < 0 for r in self.split_ratios):
            raise ValueError(f"Invalid split_ratios: {self.split_ratios}")
        self.split_ratios = [float(r) / float(total) for r in self.split_ratios]
        self.time_classes = [tc.lower() for tc in self.time_classes]

    def to_dict(self) -> dict:
        return asdict(self)


def load_player_profile(path: str | Path) -> PlayerProfile:
    """Load a PlayerProfile from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return PlayerProfile(**data)


def save_player_profile(profile: PlayerProfile, path: str | Path) -> Path:
    """Persist a PlayerProfile as formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def profile_from_args(
    *,
    profile_path: str | Path | None = None,
    player_id: str | None = None,
    display_name: str | None = None,
    lichess_usernames: Iterable[str] | None = None,
    chesscom_usernames: Iterable[str] | None = None,
    otb_pgn_paths: Iterable[str] | None = None,
    otb_name_aliases: Iterable[str] | None = None,
    time_classes: Iterable[str] | None = None,
    min_ply: int | None = None,
) -> PlayerProfile:
    """Build a PlayerProfile from an optional JSON file plus CLI overrides."""
    if profile_path is not None:
        base = load_player_profile(profile_path).to_dict()
    else:
        pid = player_id or "custom_player"
        base = PlayerProfile(
            player_id=pid,
            display_name=display_name or pid.replace("_", " ").title(),
        ).to_dict()

    if player_id is not None:
        base["player_id"] = player_id
    if display_name is not None:
        base["display_name"] = display_name
    if lichess_usernames is not None:
        base["lichess_usernames"] = list(lichess_usernames)
    if chesscom_usernames is not None:
        base["chesscom_usernames"] = list(chesscom_usernames)
    if otb_pgn_paths is not None:
        base["otb_pgn_paths"] = list(otb_pgn_paths)
    if otb_name_aliases is not None:
        base["otb_name_aliases"] = list(otb_name_aliases)
    if time_classes is not None:
        base["time_classes"] = [tc.lower() for tc in time_classes]
    if min_ply is not None:
        base["min_ply"] = int(min_ply)

    return PlayerProfile(**base)


def matches_player(name: str, source: str, profile: PlayerProfile) -> bool:
    """Return True if a PGN White/Black header refers to the target player."""
    raw = (name or "").strip()
    if not raw:
        return False

    src = source.lower()
    if src == "lichess":
        return raw.lower() in {u.lower() for u in profile.lichess_usernames}
    if src == "chesscom":
        return raw.lower() in {u.lower() for u in profile.chesscom_usernames}

    # OTB or generic source: normalized exact / token-order-insensitive match.
    norm_raw = _normalize_otb_name(raw)
    if not norm_raw:
        return False
    aliases = list(profile.otb_name_aliases) or [profile.display_name]
    raw_tokens = _otb_token_set(raw)
    for alias in aliases:
        norm_alias = _normalize_otb_name(alias)
        if not norm_alias:
            continue
        if norm_raw == norm_alias:
            return True
        if raw_tokens and raw_tokens == _otb_token_set(alias):
            return True
    return False
