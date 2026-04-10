"""
Performance-Based Team Strength Engine
Calculates team strength from historical match results instead of auction prices.
Supports any cricket team worldwide across T20, ODI, and Test formats.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from chaseiq.config import CricketFormat, LEGACY_AUCTION_DATA_PATH
from chaseiq.schemas import LiveMatchState
from chaseiq.utils import get_logger

logger = get_logger(__name__)


@dataclass
class TeamStrengthSnapshot:
    batting_team_strength: float
    bowling_team_strength: float
    batting_strength: float
    bowling_strength: float
    all_rounder_strength: float
    top5_value: float
    strength_diff_normalized: float
    # New performance-based fields
    batting_team_win_rate: float = 0.5
    bowling_team_win_rate: float = 0.5
    head_to_head_advantage: float = 0.0
    batting_team_recent_form: float = 0.5
    bowling_team_recent_form: float = 0.5


# ---------------------------------------------------------------------------
# Performance-based team strength
# ---------------------------------------------------------------------------

def build_team_strength_from_matches(
    ball_df: pd.DataFrame,
    fmt: CricketFormat,
) -> pd.DataFrame:
    """
    Build team strength table from match results.
    Uses win rates, average scores, and recent form.
    """
    # Get unique match-level data
    match_df = ball_df.groupby("match_id").first().reset_index()
    match_df = match_df[match_df["winner"].notna() & (match_df["winner"] != "")].copy()

    # Get all teams
    batting_teams = set(ball_df["batting_team"].unique())
    bowling_teams = set(ball_df["bowling_team"].unique())
    all_teams = batting_teams | bowling_teams

    # Per-match innings scores
    innings_scores = ball_df.groupby(["match_id", "batting_team"]).agg(
        total_runs=("cum_runs", "max"),
        total_wickets=("cum_wickets", "max"),
        total_balls=("cum_balls", "max"),
    ).reset_index()

    team_stats: list[dict] = []

    for team in all_teams:
        if not team or team == "":
            continue

        # Matches where this team played
        team_matches = match_df[
            (match_df["batting_team"] == team) | (match_df["bowling_team"] == team)
        ]
        total_matches = len(team_matches)

        if total_matches < 3:
            continue

        # Win rate
        wins = len(team_matches[team_matches["winner"] == team])
        win_rate = wins / total_matches

        # Recent form (last 20 matches)
        recent = team_matches.sort_values("date").tail(20)
        recent_wins = len(recent[recent["winner"] == team])
        recent_form = recent_wins / len(recent) if len(recent) > 0 else 0.5

        # Average batting score
        team_batting = innings_scores[innings_scores["batting_team"] == team]
        avg_batting_score = team_batting["total_runs"].mean() if len(team_batting) > 0 else 150

        # Average wickets taken (as bowling team)
        team_bowling_against = innings_scores[
            innings_scores["match_id"].isin(team_matches["match_id"]) &
            (innings_scores["batting_team"] != team)
        ]
        avg_wickets_taken = team_bowling_against["total_wickets"].mean() if len(team_bowling_against) > 0 else 5

        team_stats.append({
            "team": team,
            "matches": total_matches,
            "wins": wins,
            "win_rate": win_rate,
            "recent_form": recent_form,
            "avg_batting_score": avg_batting_score,
            "avg_wickets_taken": avg_wickets_taken,
        })

    if not team_stats:
        return pd.DataFrame()

    strength_df = pd.DataFrame(team_stats)

    # Normalize scores
    for col in ["win_rate", "recent_form", "avg_batting_score", "avg_wickets_taken"]:
        max_val = strength_df[col].max()
        if max_val > 0:
            strength_df[f"{col}_normalized"] = strength_df[col] / max_val
        else:
            strength_df[f"{col}_normalized"] = 0.5

    # Composite strength score
    strength_df["team_strength"] = (
        strength_df["win_rate_normalized"] * 0.35
        + strength_df["recent_form_normalized"] * 0.25
        + strength_df["avg_batting_score_normalized"] * 0.20
        + strength_df["avg_wickets_taken_normalized"] * 0.20
    )

    max_strength = strength_df["team_strength"].max()
    if max_strength > 0:
        strength_df["team_strength_normalized"] = strength_df["team_strength"] / max_strength
    else:
        strength_df["team_strength_normalized"] = 0.5

    logger.info("Built performance-based strength for %d teams (%s)", len(strength_df), fmt.value)
    return strength_df


def build_head_to_head(ball_df: pd.DataFrame, team_a: str, team_b: str) -> float:
    """
    Calculate head-to-head advantage for team_a vs team_b.
    Returns a value from -1.0 (team_b dominant) to 1.0 (team_a dominant).
    """
    match_df = ball_df.groupby("match_id").first().reset_index()
    h2h = match_df[
        ((match_df["batting_team"] == team_a) & (match_df["bowling_team"] == team_b)) |
        ((match_df["batting_team"] == team_b) & (match_df["bowling_team"] == team_a))
    ]

    if len(h2h) < 2:
        return 0.0

    wins_a = len(h2h[h2h["winner"] == team_a])
    wins_b = len(h2h[h2h["winner"] == team_b])
    total = wins_a + wins_b

    if total == 0:
        return 0.0

    return (wins_a - wins_b) / total


# ---------------------------------------------------------------------------
# Snapshot builder
# ---------------------------------------------------------------------------

def get_team_strength_snapshot(
    strength_table: pd.DataFrame,
    batting_team: str,
    bowling_team: str,
    head_to_head_advantage: float = 0.0,
) -> TeamStrengthSnapshot:
    """Get a strength snapshot for two teams."""
    batting_row = _lookup_team(strength_table, batting_team)
    bowling_row = _lookup_team(strength_table, bowling_team)

    diff = batting_row.get("team_strength_normalized", 0.5) - bowling_row.get("team_strength_normalized", 0.5)

    return TeamStrengthSnapshot(
        batting_team_strength=float(batting_row.get("team_strength_normalized", 0.5)),
        bowling_team_strength=float(bowling_row.get("team_strength_normalized", 0.5)),
        batting_strength=float(batting_row.get("avg_batting_score_normalized", 0.5)),
        bowling_strength=float(bowling_row.get("avg_wickets_taken_normalized", 0.5)),
        all_rounder_strength=0.5,  # Not applicable in performance model
        top5_value=float(batting_row.get("win_rate_normalized", 0.5)),
        strength_diff_normalized=float(diff),
        batting_team_win_rate=float(batting_row.get("win_rate", 0.5)),
        bowling_team_win_rate=float(bowling_row.get("win_rate", 0.5)),
        head_to_head_advantage=head_to_head_advantage,
        batting_team_recent_form=float(batting_row.get("recent_form", 0.5)),
        bowling_team_recent_form=float(bowling_row.get("recent_form", 0.5)),
    )


def _lookup_team(strength_table: pd.DataFrame, team: str) -> dict:
    """Look up a team's strength data. Returns defaults if team not found."""
    if strength_table.empty:
        return _default_team_data(team)

    # Try exact match first, then case-insensitive
    row = strength_table.loc[strength_table["team"] == team]
    if row.empty:
        row = strength_table.loc[strength_table["team"].str.lower() == team.lower()]
    if row.empty:
        # Try partial match
        row = strength_table.loc[strength_table["team"].str.contains(team, case=False, na=False)]

    if row.empty:
        return _default_team_data(team)

    return row.iloc[0].to_dict()


def _default_team_data(team: str) -> dict:
    return {
        "team": team,
        "team_strength_normalized": 0.5,
        "win_rate": 0.5,
        "win_rate_normalized": 0.5,
        "recent_form": 0.5,
        "recent_form_normalized": 0.5,
        "avg_batting_score_normalized": 0.5,
        "avg_wickets_taken_normalized": 0.5,
    }


# ---------------------------------------------------------------------------
# Feature builder for live prediction
# ---------------------------------------------------------------------------

def strength_features_for_live_state(
    match_state: LiveMatchState,
    strength_table: pd.DataFrame,
    head_to_head: float = 0.0,
) -> dict[str, float]:
    """Build strength feature dict for the hybrid predictor."""
    snapshot = get_team_strength_snapshot(
        strength_table=strength_table,
        batting_team=match_state.batting_team,
        bowling_team=match_state.bowling_team,
        head_to_head_advantage=head_to_head,
    )
    return {
        "batting_team_strength": snapshot.batting_team_strength,
        "bowling_team_strength": snapshot.bowling_team_strength,
        "batting_strength": snapshot.batting_strength,
        "bowling_strength": snapshot.bowling_strength,
        "all_rounder_strength": snapshot.all_rounder_strength,
        "top5_value": snapshot.top5_value,
        "strength_diff_normalized": snapshot.strength_diff_normalized,
        "batting_team_win_rate": snapshot.batting_team_win_rate,
        "bowling_team_win_rate": snapshot.bowling_team_win_rate,
        "head_to_head_advantage": snapshot.head_to_head_advantage,
        "batting_team_recent_form": snapshot.batting_team_recent_form,
        "bowling_team_recent_form": snapshot.bowling_team_recent_form,
    }


# ---------------------------------------------------------------------------
# Legacy auction-based builder (kept for backward compatibility)
# ---------------------------------------------------------------------------

BATTER_ROLES = {"Batter", "WK-Batter", "Wicketkeeper", "WK"}
BOWLER_ROLES = {"Bowler"}
ALL_ROUNDER_ROLES = {"All-Rounder", "All Rounder"}


def build_team_strength_table(auction_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Legacy: Build team strength from auction data.
    Falls back to empty dataframe if auction data not available.
    """
    if auction_df is None:
        try:
            auction_df = pd.read_csv(LEGACY_AUCTION_DATA_PATH)
        except FileNotFoundError:
            logger.warning("Auction data not found. Using default team strengths.")
            return pd.DataFrame()

    df = auction_df.copy()
    df.columns = [column.strip() for column in df.columns]

    if "Price_Cr" not in df.columns or "Team" not in df.columns:
        return pd.DataFrame()

    df["Price_Cr"] = pd.to_numeric(df["Price_Cr"], errors="coerce").fillna(0.0)
    df["Role"] = df["Role"].astype(str).str.strip()
    df["Team"] = df["Team"].astype(str).str.strip()

    df["batting_weight"] = np.where(
        df["Role"].isin(BATTER_ROLES), 1.0,
        np.where(df["Role"].isin(ALL_ROUNDER_ROLES), 0.65, 0.15)
    )
    df["bowling_weight"] = np.where(
        df["Role"].isin(BOWLER_ROLES), 1.0,
        np.where(df["Role"].isin(ALL_ROUNDER_ROLES), 0.7, 0.1)
    )

    grouped = df.groupby("Team", as_index=False).apply(_aggregate_team_strength, include_groups=False).reset_index(drop=True)

    # Rename Team to team for compatibility
    if "Team" in grouped.columns:
        grouped["team"] = grouped["Team"]

    numeric_columns = ["team_strength", "batting_strength", "bowling_strength", "top5_player_value"]
    for column in numeric_columns:
        if column in grouped.columns:
            denom = grouped[column].max()
            grouped[f"{column}_normalized"] = grouped[column] / denom if denom else 0.0

    # Add default values for new fields
    grouped["win_rate"] = 0.5
    grouped["win_rate_normalized"] = 0.5
    grouped["recent_form"] = 0.5
    grouped["recent_form_normalized"] = 0.5
    grouped["avg_batting_score_normalized"] = 0.5
    grouped["avg_wickets_taken_normalized"] = 0.5

    return grouped


def _aggregate_team_strength(team_df: pd.DataFrame) -> pd.Series:
    top5_value = team_df["Price_Cr"].nlargest(5).sum()
    return pd.Series({
        "team_strength": team_df["Price_Cr"].sum(),
        "batting_strength": (team_df["Price_Cr"] * team_df["batting_weight"]).sum(),
        "bowling_strength": (team_df["Price_Cr"] * team_df["bowling_weight"]).sum(),
        "top5_player_value": top5_value,
    })
