from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LiveMatchState:
    match_id: str | None
    batting_team: str
    bowling_team: str
    team_runs: int
    team_wickets: int
    team_balls: int
    target_runs: int
    striker: str | None = None
    non_striker: str | None = None
    bowler: str | None = None
    playing_xi_batting: list[str] = field(default_factory=list)
    playing_xi_bowling: list[str] = field(default_factory=list)
    recent_ball_runs: list[int] = field(default_factory=list)
    recent_over_runs: list[int] = field(default_factory=list)
    source: str = "manual"
    raw_payload: dict[str, Any] = field(default_factory=dict)
