from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import requests
from bs4 import BeautifulSoup

from chaseiq.schemas import LiveMatchState
from chaseiq.utils import get_logger


logger = get_logger(__name__)


@dataclass
class ScraperSelectorConfig:
    batting_team_selector: str = ""
    bowling_team_selector: str = ""
    runs_selector: str = ""
    wickets_selector: str = ""
    overs_selector: str = ""
    target_selector: str = ""
    striker_selector: str = ""
    non_striker_selector: str = ""
    bowler_selector: str = ""
    playing_xi_batting_selector: str = ""
    playing_xi_bowling_selector: str = ""


@dataclass
class LiveScraperConfig:
    json_url: str | None = None
    html_url: str | None = None
    timeout: int = 15
    headers: dict[str, str] = field(
        default_factory=lambda: {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ChaseIQ/1.0",
            "Accept": "application/json, text/html;q=0.9,*/*;q=0.8",
        }
    )
    selectors: ScraperSelectorConfig = field(default_factory=ScraperSelectorConfig)


class LiveMatchScraper:
    """
    JSON-first live scraper with HTML fallback.

    Recommended workflow:
    1. Open your score provider in browser devtools.
    2. Refresh the page and inspect XHR/fetch calls.
    3. Find the endpoint returning innings score, batters, bowler, and target.
    4. Set `json_url` and adapt `_parse_json_payload`.
    5. Only use HTML selectors if no structured endpoint is available.
    """

    def __init__(self, config: LiveScraperConfig) -> None:
        self.config = config
        self.session = requests.Session()
        self.session.headers.update(config.headers)

    def fetch_live_state(self, match_id: str | None = None) -> LiveMatchState:
        if self.config.json_url:
            payload = self._get_json(match_id=match_id)
            try:
                return self._parse_json_payload(payload, match_id=match_id)
            except Exception as exc:  # pragma: no cover
                logger.warning("JSON parse failed, falling back to HTML: %s", exc)

        if self.config.html_url:
            html = self._get_html(match_id=match_id)
            return self._parse_html_payload(html, match_id=match_id)

        raise ValueError("Configure at least one of `json_url` or `html_url`.")

    def _get_json(self, match_id: str | None = None) -> dict[str, Any]:
        params = {"match_id": match_id} if match_id else None
        response = self.session.get(self.config.json_url, params=params, timeout=self.config.timeout)
        response.raise_for_status()
        return response.json()

    def _get_html(self, match_id: str | None = None) -> str:
        params = {"match_id": match_id} if match_id else None
        response = self.session.get(self.config.html_url, params=params, timeout=self.config.timeout)
        response.raise_for_status()
        return response.text

    def _parse_json_payload(self, payload: dict[str, Any], match_id: str | None = None) -> LiveMatchState:
        innings = payload.get("innings", payload.get("current_innings", {}))
        batters = innings.get("batters", payload.get("batters", []))
        bowler = innings.get("current_bowler", payload.get("bowler", {}))
        score = innings.get("score", payload.get("score", {}))

        team_balls = score.get("team_balls")
        if team_balls is None and score.get("overs") is not None:
            team_balls = overs_to_balls(str(score["overs"]))

        striker = batters[0]["name"] if len(batters) > 0 and isinstance(batters[0], dict) else None
        non_striker = batters[1]["name"] if len(batters) > 1 and isinstance(batters[1], dict) else None
        current_bowler = bowler.get("name") if isinstance(bowler, dict) else None

        return LiveMatchState(
            match_id=match_id or str(payload.get("match_id", "")),
            batting_team=innings.get("batting_team", payload.get("batting_team", "")),
            bowling_team=innings.get("bowling_team", payload.get("bowling_team", "")),
            team_runs=int(score.get("runs", payload.get("team_runs", 0))),
            team_wickets=int(score.get("wickets", payload.get("team_wickets", 0))),
            team_balls=int(team_balls or 0),
            target_runs=int(payload.get("target", payload.get("target_runs", 0))),
            striker=striker,
            non_striker=non_striker,
            bowler=current_bowler,
            playing_xi_batting=payload.get("playing_xi_batting", []),
            playing_xi_bowling=payload.get("playing_xi_bowling", []),
            recent_ball_runs=payload.get("recent_ball_runs", []),
            recent_over_runs=payload.get("recent_over_runs", []),
            source="json",
            raw_payload=payload,
        )

    def _parse_html_payload(self, html: str, match_id: str | None = None) -> LiveMatchState:
        soup = BeautifulSoup(html, "html.parser")
        selectors = self.config.selectors

        batting_team = extract_text(soup, selectors.batting_team_selector)
        bowling_team = extract_text(soup, selectors.bowling_team_selector)
        team_runs = int_or_zero(extract_text(soup, selectors.runs_selector))
        team_wickets = int_or_zero(extract_text(soup, selectors.wickets_selector))
        target_runs = int_or_zero(extract_text(soup, selectors.target_selector))
        team_balls = overs_to_balls(extract_text(soup, selectors.overs_selector))

        return LiveMatchState(
            match_id=match_id,
            batting_team=batting_team,
            bowling_team=bowling_team,
            team_runs=team_runs,
            team_wickets=team_wickets,
            team_balls=team_balls,
            target_runs=target_runs,
            striker=extract_text(soup, selectors.striker_selector),
            non_striker=extract_text(soup, selectors.non_striker_selector),
            bowler=extract_text(soup, selectors.bowler_selector),
            playing_xi_batting=extract_all_text(soup, selectors.playing_xi_batting_selector),
            playing_xi_bowling=extract_all_text(soup, selectors.playing_xi_bowling_selector),
            source="html",
            raw_payload={"html_url": self.config.html_url},
        )


def extract_text(soup: BeautifulSoup, selector: str) -> str | None:
    if not selector:
        return None
    node = soup.select_one(selector)
    return node.get_text(strip=True) if node else None


def extract_all_text(soup: BeautifulSoup, selector: str) -> list[str]:
    if not selector:
        return []
    return [node.get_text(strip=True) for node in soup.select(selector)]


def overs_to_balls(overs: str | None) -> int:
    if not overs:
        return 0
    overs_text = str(overs).strip()
    if "." not in overs_text:
        return int(float(overs_text) * 6)
    whole, partial = overs_text.split(".", maxsplit=1)
    return int(whole) * 6 + int(partial)


def int_or_zero(value: str | None) -> int:
    if value is None or value == "":
        return 0
    digits = "".join(character for character in str(value) if character.isdigit())
    return int(digits) if digits else 0
