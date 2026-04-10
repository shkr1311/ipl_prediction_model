"""
Player Role Analyzer
Classifies players as openers, middle-order, finishers, tail-enders,
and bowler types from Cricsheet ball-by-ball historical data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chaseiq.config import CACHE_DIR, CricketFormat
from chaseiq.utils import ensure_dir, get_logger

logger = get_logger(__name__)


@dataclass
class PlayerProfile:
    """Aggregated player profile from historical data."""
    name: str
    format: str

    # Batting stats
    batting_innings: int = 0
    batting_runs: int = 0
    batting_balls: int = 0
    batting_avg: float = 0.0
    batting_sr: float = 0.0
    boundary_pct: float = 0.0         # % of runs from boundaries
    modal_batting_position: int = 6   # Most common position (1-11)
    dismissal_rate: float = 0.0       # Dismissals per innings

    # Bowling stats
    bowling_balls: int = 0
    bowling_runs_conceded: int = 0
    bowling_wickets: int = 0
    bowling_economy: float = 0.0
    bowling_sr: float = 0.0
    dot_ball_pct: float = 0.0

    # Role classification
    batting_role: str = "unknown"     # opener, top_order, middle_order, finisher, tail_ender
    bowling_type: str = "unknown"     # pace, spin, medium, all_rounder, part_time


# ---------------------------------------------------------------------------
# Build player stats from ball-by-ball data
# ---------------------------------------------------------------------------

def build_player_profiles(ball_df: pd.DataFrame, fmt: CricketFormat) -> dict[str, PlayerProfile]:
    """
    Aggregate per-player batting and bowling stats from ball-by-ball data.
    Returns a dict of player_name -> PlayerProfile.
    """
    cache_path = CACHE_DIR / f"player_profiles_{fmt.value.lower()}.pkl"
    if cache_path.exists():
        try:
            profiles = pd.read_pickle(cache_path)
            if isinstance(profiles, dict):
                logger.info("Loaded %d cached player profiles for %s", len(profiles), fmt.value)
                return profiles
        except Exception:
            pass

    logger.info("Building player profiles from %d ball records ...", len(ball_df))

    # Filter to legal deliveries for accurate stats
    legal = ball_df[ball_df["is_legal"] == True].copy()

    profiles: dict[str, PlayerProfile] = {}

    # --- Batting stats ---
    batting_stats = _compute_batting_stats(legal, fmt)
    for name, stats in batting_stats.items():
        profile = profiles.setdefault(name, PlayerProfile(name=name, format=fmt.value))
        profile.batting_innings = stats["innings"]
        profile.batting_runs = stats["runs"]
        profile.batting_balls = stats["balls"]
        profile.batting_avg = stats["avg"]
        profile.batting_sr = stats["sr"]
        profile.boundary_pct = stats["boundary_pct"]
        profile.modal_batting_position = stats["modal_position"]
        profile.dismissal_rate = stats["dismissal_rate"]

    # --- Bowling stats ---
    bowling_stats = _compute_bowling_stats(legal, fmt)
    for name, stats in bowling_stats.items():
        profile = profiles.setdefault(name, PlayerProfile(name=name, format=fmt.value))
        profile.bowling_balls = stats["balls"]
        profile.bowling_runs_conceded = stats["runs_conceded"]
        profile.bowling_wickets = stats["wickets"]
        profile.bowling_economy = stats["economy"]
        profile.bowling_sr = stats["bowling_sr"]
        profile.dot_ball_pct = stats["dot_ball_pct"]

    # --- Classify roles ---
    for profile in profiles.values():
        profile.batting_role = classify_batting_role(profile)
        profile.bowling_type = classify_bowling_type(profile)

    # Cache
    ensure_dir(cache_path.parent)
    pd.to_pickle(profiles, cache_path)
    logger.info("Built %d player profiles for %s", len(profiles), fmt.value)

    return profiles


def _compute_batting_stats(df: pd.DataFrame, fmt: CricketFormat) -> dict[str, dict[str, Any]]:
    """Compute batting statistics per batter."""
    stats: dict[str, dict[str, Any]] = {}

    # Innings per batter per match
    batter_innings = df.groupby(["match_id", "innings", "batter"]).agg(
        runs=("runs_batter", "sum"),
        balls=("batter", "count"),
    ).reset_index()

    # Batting position (order of appearance per innings)
    first_ball = df.groupby(["match_id", "innings", "batter"])["cum_balls"].min().reset_index()
    first_ball = first_ball.sort_values(["match_id", "innings", "cum_balls"])
    first_ball["batting_position"] = first_ball.groupby(["match_id", "innings"]).cumcount() + 1

    # Dismissals
    dismissed = df[df["is_wicket"] == True].groupby(["match_id", "innings", "wicket_player"]).size().reset_index(name="dismissed")

    for batter_name in batter_innings["batter"].unique():
        batter_data = batter_innings[batter_innings["batter"] == batter_name]
        innings_count = len(batter_data)

        if innings_count < 3:
            continue  # Need minimum data

        total_runs = int(batter_data["runs"].sum())
        total_balls = int(batter_data["balls"].sum())

        # Dismissals
        batter_dismissed = dismissed[dismissed["wicket_player"] == batter_name]
        total_dismissals = int(batter_dismissed["dismissed"].sum()) if len(batter_dismissed) > 0 else 0

        # Batting position
        pos_data = first_ball[first_ball["batter"] == batter_name]
        modal_pos = int(pos_data["batting_position"].mode().iloc[0]) if len(pos_data) > 0 else 6

        # Boundary percentage (approximate: 4s and 6s from runs_batter)
        batter_balls = df[df["batter"] == batter_name]
        fours = len(batter_balls[batter_balls["runs_batter"] == 4])
        sixes = len(batter_balls[batter_balls["runs_batter"] == 6])
        boundary_runs = fours * 4 + sixes * 6
        boundary_pct = boundary_runs / max(total_runs, 1)

        stats[batter_name] = {
            "innings": innings_count,
            "runs": total_runs,
            "balls": total_balls,
            "avg": total_runs / max(total_dismissals, 1),
            "sr": (total_runs / max(total_balls, 1)) * 100,
            "boundary_pct": boundary_pct,
            "modal_position": modal_pos,
            "dismissal_rate": total_dismissals / max(innings_count, 1),
        }

    return stats


def _compute_bowling_stats(df: pd.DataFrame, fmt: CricketFormat) -> dict[str, dict[str, Any]]:
    """Compute bowling statistics per bowler."""
    stats: dict[str, dict[str, Any]] = {}

    bowler_data = df.groupby("bowler").agg(
        balls=("bowler", "count"),
        runs_conceded=("runs_total", "sum"),
        dot_balls=("runs_total", lambda x: (x == 0).sum()),
    ).reset_index()

    # Wickets
    wickets_df = df[df["is_wicket"] == True].groupby("bowler").size().reset_index(name="wickets")

    for _, row in bowler_data.iterrows():
        bowler_name = row["bowler"]
        balls = int(row["balls"])

        if balls < 30:  # Need at least 5 overs of data
            continue

        runs = int(row["runs_conceded"])
        dots = int(row["dot_balls"])

        wickets_row = wickets_df[wickets_df["bowler"] == bowler_name]
        wickets = int(wickets_row["wickets"].iloc[0]) if len(wickets_row) > 0 else 0

        stats[bowler_name] = {
            "balls": balls,
            "runs_conceded": runs,
            "wickets": wickets,
            "economy": (runs / balls) * 6 if balls > 0 else 0.0,
            "bowling_sr": balls / max(wickets, 1),
            "dot_ball_pct": dots / max(balls, 1),
        }

    return stats


# ---------------------------------------------------------------------------
# Role classification
# ---------------------------------------------------------------------------

def classify_batting_role(profile: PlayerProfile) -> str:
    """
    Classify a batter's role based on their modal batting position
    and strike rate patterns.
    """
    if profile.batting_innings < 3:
        return "unknown"

    pos = profile.modal_batting_position
    sr = profile.batting_sr

    if pos <= 2:
        return "opener"
    elif pos <= 4:
        return "top_order"
    elif pos <= 6:
        if sr >= 140:
            return "finisher"
        return "middle_order"
    elif pos <= 7:
        if sr >= 130:
            return "finisher"
        return "middle_order"
    else:
        return "tail_ender"


def classify_bowling_type(profile: PlayerProfile) -> str:
    """
    Classify bowling type. Since Cricsheet doesn't have bowling style,
    we use economy and strike rate patterns as proxies.
    """
    if profile.bowling_balls < 30:
        if profile.batting_innings > 10:
            return "part_time"
        return "unknown"

    # Bowlers with significant bowling contribution
    if profile.batting_innings > 5 and profile.batting_avg > 20 and profile.bowling_wickets > 10:
        return "all_rounder"

    if profile.bowling_economy < 7.0:
        if profile.bowling_sr < 20:
            return "pace"  # Low economy + low SR = strike bowler
        return "spin"  # Low economy + higher SR = restrictive spinner
    elif profile.bowling_economy < 9.0:
        return "medium"
    else:
        return "part_time"


# ---------------------------------------------------------------------------
# Context-aware threat scoring
# ---------------------------------------------------------------------------

def get_batting_threat_score(
    profile: PlayerProfile,
    team_balls: int,
    format_rules: Any,
) -> float:
    """
    Calculate contextual batting threat score (0.0 to 1.0) based on:
    - Player's role and stats
    - Current match phase
    - Format-specific expectations
    """
    if profile.batting_innings < 3:
        return 0.5  # Default for unknown players

    base_threat = min(1.0, (
        (profile.batting_sr / 200) * 0.35
        + (profile.boundary_pct) * 0.25
        + (profile.batting_avg / 50) * 0.25
        + (1.0 - profile.dismissal_rate) * 0.15
    ))

    # Phase-based boost
    role = profile.batting_role
    if format_rules.max_balls is not None:
        progress = team_balls / format_rules.max_balls

        if progress < 0.3:  # Early overs
            if role == "opener":
                base_threat *= 1.15
            elif role == "tail_ender":
                base_threat *= 0.7
        elif progress > 0.75:  # Death overs
            if role == "finisher":
                base_threat *= 1.25
            elif role == "tail_ender":
                base_threat *= 0.6
            elif role == "opener":
                base_threat *= 0.9

    return min(1.0, base_threat)


def get_bowling_threat_score(
    profile: PlayerProfile,
    team_balls: int,
    format_rules: Any,
) -> float:
    """
    Calculate contextual bowling threat score (0.0 to 1.0).
    Higher = more threatening to the batting team.
    """
    if profile.bowling_balls < 30:
        return 0.5  # Default

    economy_score = max(0.0, (10.0 - profile.bowling_economy) / 10.0)
    wicket_score = min(1.0, profile.bowling_wickets / max(profile.bowling_balls / 30, 1))
    dot_score = profile.dot_ball_pct

    base_threat = (
        economy_score * 0.35
        + wicket_score * 0.35
        + dot_score * 0.30
    )

    # Phase-based boost for bowling type
    if format_rules.max_balls is not None:
        progress = team_balls / format_rules.max_balls

        bowling_type = profile.bowling_type
        if progress > 0.75:  # Death overs
            if bowling_type == "pace":
                base_threat *= 1.15  # Death bowling specialists
            elif bowling_type == "spin":
                base_threat *= 0.85
        elif 0.3 < progress < 0.75:  # Middle overs
            if bowling_type == "spin":
                base_threat *= 1.15
            elif bowling_type == "pace":
                base_threat *= 0.95

    return min(1.0, base_threat)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from cricsheet_loader import build_ball_by_ball_dataset

    parser = argparse.ArgumentParser(description="Build and display player profiles.")
    parser.add_argument("--format", type=str, default="T20", choices=["T20", "ODI", "Test"])
    parser.add_argument("--player", type=str, default=None, help="Search for a specific player")
    args = parser.parse_args()

    fmt = CricketFormat(args.format)
    ball_df = build_ball_by_ball_dataset(fmt)
    profiles = build_player_profiles(ball_df, fmt)

    if args.player:
        matches = {k: v for k, v in profiles.items() if args.player.lower() in k.lower()}
        for name, p in matches.items():
            print(f"\n{name} ({p.format})")
            print(f"  Batting: {p.batting_role} | Pos {p.modal_batting_position} | "
                  f"Avg {p.batting_avg:.1f} | SR {p.batting_sr:.1f} | Inn {p.batting_innings}")
            print(f"  Bowling: {p.bowling_type} | Eco {p.bowling_economy:.1f} | "
                  f"Wkts {p.bowling_wickets} | Balls {p.bowling_balls}")
    else:
        # Show top 20 batters by runs
        top = sorted(profiles.values(), key=lambda p: p.batting_runs, reverse=True)[:20]
        print(f"\nTop 20 batters ({fmt.value}):")
        for p in top:
            print(f"  {p.name:30s} | {p.batting_role:12s} | Pos {p.modal_batting_position} | "
                  f"Runs {p.batting_runs:5d} | Avg {p.batting_avg:6.1f} | SR {p.batting_sr:6.1f}")
