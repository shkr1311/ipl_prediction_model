from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LiveMatchState:
    """Represents the current state of a live cricket match for prediction."""
    match_id: str | None
    batting_team: str
    bowling_team: str
    team_runs: int
    team_wickets: int
    team_balls: int
    target_runs: int

    # Match format and override controls
    format: str = "T20"                          # "T20", "ODI", or "Test"
    max_overs_override: int | None = None        # For rain-reduced matches
    target_override: int | None = None           # For revised DLS targets

    # Player information
    striker: str | None = None
    non_striker: str | None = None
    bowler: str | None = None
    striker_role: str | None = None              # "opener", "top_order", "middle_order", "finisher", "tail_ender"
    bowler_type: str | None = None               # "pace", "spin", "medium", "all_rounder"

    # Squad / lineup
    playing_xi_batting: list[str] = field(default_factory=list)
    playing_xi_bowling: list[str] = field(default_factory=list)

    # Recent performance data
    recent_ball_runs: list[int] = field(default_factory=list)
    recent_over_runs: list[int] = field(default_factory=list)

    # Metadata
    venue: str | None = None
    source: str = "manual"
    raw_payload: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_target(self) -> int:
        """Returns the effective target, considering DLS overrides."""
        return self.target_override if self.target_override is not None else self.target_runs

    @property
    def effective_max_overs(self) -> int | None:
        """Returns effective max overs, considering rain overrides."""
        return self.max_overs_override
