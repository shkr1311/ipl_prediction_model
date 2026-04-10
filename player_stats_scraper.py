"""
Player Stats & Context Builder
Integrates with the Player Role Analyzer to provide real stats from Cricsheet
data, falling back to defaults when no data is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from chaseiq.config import CACHE_DIR, CricketFormat, get_format_rules
from chaseiq.utils import ensure_dir, get_logger, load_json, save_json

logger = get_logger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ChaseIQ/2.0",
    "Accept": "application/json, text/html;q=0.9,*/*;q=0.8",
}


@dataclass
class PlayerContext:
    striker_threat: float
    non_striker_support: float
    current_bowler_threat: float
    striker_name: str | None = None
    non_striker_name: str | None = None
    bowler_name: str | None = None
    striker_role: str = "unknown"
    bowler_type: str = "unknown"


class PlayerStatsScraper:
    """
    Player stats provider with Cricsheet-derived data support.
    Uses historical ball-by-ball data to derive real stats and roles.
    Falls back to heuristic defaults if no data is available.
    """

    def __init__(
        self,
        player_profiles: dict | None = None,
        fmt: CricketFormat = CricketFormat.T20,
        player_search_url: str | None = None,
        batting_stats_url: str | None = None,
        bowling_stats_url: str | None = None,
        timeout: int = 15,
    ) -> None:
        self.player_profiles = player_profiles or {}
        self.fmt = fmt
        self.format_rules = get_format_rules(fmt)
        self.player_search_url = player_search_url
        self.batting_stats_url = batting_stats_url
        self.bowling_stats_url = bowling_stats_url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        ensure_dir(CACHE_DIR)

    def _find_profile(self, player_name: str | None):
        """Look up a player profile by name (fuzzy match)."""
        if not player_name or not self.player_profiles:
            return None

        # Exact match
        if player_name in self.player_profiles:
            return self.player_profiles[player_name]

        # Case-insensitive match
        name_lower = player_name.lower()
        for name, profile in self.player_profiles.items():
            if name.lower() == name_lower:
                return profile

        # Partial match (last name)
        parts = player_name.strip().split()
        if parts:
            last_name = parts[-1].lower()
            matches = [p for n, p in self.player_profiles.items() if n.lower().endswith(last_name)]
            if len(matches) == 1:
                return matches[0]

        return None

    def fetch_batting_indicators(self, player_name: str | None) -> dict[str, float]:
        """Get batting stats from Cricsheet profiles or defaults."""
        profile = self._find_profile(player_name)
        if profile and profile.batting_innings >= 3:
            return {
                "player_name": player_name or "Unknown",
                "strike_rate": profile.batting_sr,
                "boundary_rate": profile.boundary_pct,
                "average": profile.batting_avg,
                "recent_form_runs": min(profile.batting_avg * 1.1, 100),
                "batting_role": profile.batting_role,
            }
        return _default_batting_indicators(player_name)

    def fetch_bowling_indicators(self, player_name: str | None) -> dict[str, float]:
        """Get bowling stats from Cricsheet profiles or defaults."""
        profile = self._find_profile(player_name)
        if profile and profile.bowling_balls >= 30:
            return {
                "player_name": player_name or "Unknown",
                "economy": profile.bowling_economy,
                "strike_rate": profile.bowling_sr,
                "wickets_per_match": profile.bowling_wickets / max(profile.batting_innings, 1),
                "recent_form_wickets": 1.0,
                "bowling_type": profile.bowling_type,
            }
        return _default_bowling_indicators(player_name)

    def build_player_context(
        self,
        striker: str | None,
        non_striker: str | None,
        bowler: str | None,
        team_balls: int = 0,
    ) -> PlayerContext:
        """Build player context with role-aware, phase-aware threat scoring."""
        from player_role_analyzer import get_batting_threat_score, get_bowling_threat_score, PlayerProfile

        striker_profile = self._find_profile(striker)
        non_striker_profile = self._find_profile(non_striker)
        bowler_profile = self._find_profile(bowler)

        # Use role-based scoring if profiles available
        if striker_profile:
            striker_threat = get_batting_threat_score(striker_profile, team_balls, self.format_rules)
            striker_role = striker_profile.batting_role
        else:
            striker_stats = self.fetch_batting_indicators(striker)
            striker_threat = min(1.0, (
                striker_stats["strike_rate"] / 200 + striker_stats["boundary_rate"] + striker_stats.get("recent_form_runs", 30) / 100
            ) / 3)
            striker_role = striker_stats.get("batting_role", "unknown")

        if non_striker_profile:
            non_striker_support = get_batting_threat_score(non_striker_profile, team_balls, self.format_rules) * 0.8
        else:
            ns_stats = self.fetch_batting_indicators(non_striker)
            non_striker_support = min(1.0, (ns_stats["average"] / 50 + ns_stats["strike_rate"] / 200) / 2)

        if bowler_profile:
            bowler_threat = get_bowling_threat_score(bowler_profile, team_balls, self.format_rules)
            bowler_type = bowler_profile.bowling_type
        else:
            bowler_stats = self.fetch_bowling_indicators(bowler)
            bowler_threat = min(1.0, (
                bowler_stats["wickets_per_match"] / 3
                + max(0.0, (9.5 - bowler_stats["economy"]) / 9.5)
                + bowler_stats["recent_form_wickets"] / 3
            ) / 3)
            bowler_type = bowler_stats.get("bowling_type", "unknown")

        return PlayerContext(
            striker_threat=float(striker_threat),
            non_striker_support=float(non_striker_support),
            current_bowler_threat=float(bowler_threat),
            striker_name=striker,
            non_striker_name=non_striker,
            bowler_name=bowler,
            striker_role=striker_role,
            bowler_type=bowler_type,
        )


def _default_batting_indicators(player_name: str | None) -> dict[str, float]:
    return {
        "player_name": player_name or "Unknown",
        "strike_rate": 132.0,
        "boundary_rate": 0.17,
        "average": 27.0,
        "recent_form_runs": 30.0,
        "batting_role": "unknown",
    }


def _default_bowling_indicators(player_name: str | None) -> dict[str, float]:
    return {
        "player_name": player_name or "Unknown",
        "economy": 8.1,
        "strike_rate": 18.5,
        "wickets_per_match": 1.1,
        "recent_form_wickets": 1.0,
        "bowling_type": "unknown",
    }


def build_player_context_features(player_context: PlayerContext) -> dict[str, float]:
    return {
        "striker_threat": player_context.striker_threat,
        "non_striker_support": player_context.non_striker_support,
        "current_bowler_threat": player_context.current_bowler_threat,
        "batting_pressure_buffer": player_context.striker_threat + player_context.non_striker_support,
    }


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in value).strip("_")
