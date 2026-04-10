from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from chaseiq.config import CACHE_DIR
from chaseiq.utils import ensure_dir, load_json, save_json


DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ChaseIQ/1.0",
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


class PlayerStatsScraper:
    """
    Template scraper.

    Update `player_search_url`, `batting_stats_url`, and `bowling_stats_url`
    with JSON/XHR endpoints from your chosen provider. The methods assume the
    provider returns JSON that can be mapped into batting and bowling indicators.
    """

    def __init__(
        self,
        player_search_url: str | None = None,
        batting_stats_url: str | None = None,
        bowling_stats_url: str | None = None,
        timeout: int = 15,
    ) -> None:
        self.player_search_url = player_search_url
        self.batting_stats_url = batting_stats_url
        self.bowling_stats_url = bowling_stats_url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        ensure_dir(CACHE_DIR)

    def fetch_player_profile(self, player_name: str) -> dict[str, Any]:
        cache_path = CACHE_DIR / f"player_{_slug(player_name)}.json"
        if cache_path.exists():
            return load_json(cache_path)
        if not self.player_search_url:
            return {"player_name": player_name}

        response = self.session.get(
            self.player_search_url,
            params={"q": player_name},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        save_json(payload, cache_path)
        return payload

    def fetch_batting_indicators(self, player_name: str) -> dict[str, float]:
        if not self.batting_stats_url:
            return _default_batting_indicators(player_name)
        payload = self._fetch_stats(self.batting_stats_url, player_name)
        return {
            "strike_rate": float(payload.get("strike_rate", 130.0)),
            "boundary_rate": float(payload.get("boundary_rate", 0.18)),
            "average": float(payload.get("average", 25.0)),
            "recent_form_runs": float(payload.get("recent_form_runs", 28.0)),
        }

    def fetch_bowling_indicators(self, player_name: str) -> dict[str, float]:
        if not self.bowling_stats_url:
            return _default_bowling_indicators(player_name)
        payload = self._fetch_stats(self.bowling_stats_url, player_name)
        return {
            "economy": float(payload.get("economy", 8.2)),
            "strike_rate": float(payload.get("strike_rate", 18.0)),
            "wickets_per_match": float(payload.get("wickets_per_match", 1.2)),
            "recent_form_wickets": float(payload.get("recent_form_wickets", 1.0)),
        }

    def build_player_context(self, striker: str | None, non_striker: str | None, bowler: str | None) -> PlayerContext:
        striker_stats = self.fetch_batting_indicators(striker) if striker else _default_batting_indicators(None)
        non_striker_stats = self.fetch_batting_indicators(non_striker) if non_striker else _default_batting_indicators(None)
        bowler_stats = self.fetch_bowling_indicators(bowler) if bowler else _default_bowling_indicators(None)

        striker_threat = min(
            1.0,
            (
                striker_stats["strike_rate"] / 200
                + striker_stats["boundary_rate"]
                + striker_stats["recent_form_runs"] / 100
            )
            / 3,
        )
        non_striker_support = min(
            1.0,
            (
                non_striker_stats["average"] / 50
                + non_striker_stats["strike_rate"] / 200
            )
            / 2,
        )
        current_bowler_threat = min(
            1.0,
            (
                bowler_stats["wickets_per_match"] / 3
                + max(0.0, (9.5 - bowler_stats["economy"]) / 9.5)
                + bowler_stats["recent_form_wickets"] / 3
            )
            / 3,
        )
        return PlayerContext(
            striker_threat=float(striker_threat),
            non_striker_support=float(non_striker_support),
            current_bowler_threat=float(current_bowler_threat),
            striker_name=striker,
            non_striker_name=non_striker,
            bowler_name=bowler,
        )

    def _fetch_stats(self, url: str, player_name: str) -> dict[str, Any]:
        response = self.session.get(url, params={"player": player_name}, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            return payload[0] if payload else {}
        return payload


def _default_batting_indicators(player_name: str | None) -> dict[str, float]:
    return {
        "player_name": player_name or "Unknown",
        "strike_rate": 132.0,
        "boundary_rate": 0.17,
        "average": 27.0,
        "recent_form_runs": 30.0,
    }


def _default_bowling_indicators(player_name: str | None) -> dict[str, float]:
    return {
        "player_name": player_name or "Unknown",
        "economy": 8.1,
        "strike_rate": 18.5,
        "wickets_per_match": 1.1,
        "recent_form_wickets": 1.0,
    }


def build_player_context_features(player_context: PlayerContext) -> dict[str, float]:
    return {
        "striker_threat": player_context.striker_threat,
        "non_striker_support": player_context.non_striker_support,
        "current_bowler_threat": player_context.current_bowler_threat,
        "batting_pressure_buffer": player_context.striker_threat + player_context.non_striker_support,
    }


def stats_to_frame(data: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([data])


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in value).strip("_")
