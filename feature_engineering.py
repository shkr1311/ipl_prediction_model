"""
Format-aware Feature Engineering
Builds training features and live feature rows for any cricket format.
Supports T20, ODI, and Test with format-specific phase thresholds,
momentum features, and rain-reduced match handling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from chaseiq.config import CricketFormat, get_format_rules, get_max_balls
from chaseiq.schemas import LiveMatchState
from chaseiq.utils import safe_divide


NUMERIC_COLUMNS = [
    "team_runs",
    "team_wickets",
    "team_balls",
    "target_runs",
    "runs_required",
    "balls_remaining",
    "wickets_remaining",
    "current_run_rate",
    "required_run_rate",
    "required_run_rate_gap",
    "pressure_index",
    "momentum_last_6",
    "momentum_last_12",
    "momentum_last_2_overs",
    "momentum_score",
    "momentum_shift_flag",
    "phase_powerplay",
    "phase_middle",
    "phase_death",
    "chase_difficulty_index",
    "run_rate_deviation",
    "overs_remaining_ratio",
    "wickets_per_runs_ratio",
    "runs_per_wicket",
]

CATEGORICAL_COLUMNS = ["batting_team", "bowling_team", "venue"]


@dataclass
class ChaseFeaturePackage:
    dataset: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]


# ---------------------------------------------------------------------------
# Historical data cleaning (Cricsheet format)
# ---------------------------------------------------------------------------

def clean_cricsheet_data(df: pd.DataFrame, fmt: CricketFormat) -> pd.DataFrame:
    """
    Clean Cricsheet ball-by-ball data for model training.
    Filters to chase innings, removes DLS/no-result, computes labels.
    """
    rules = get_format_rules(fmt)
    frame = df.copy()

    # Filter to chase innings only
    frame = frame[frame["innings"] == rules.chase_innings].copy()

    # Only legal deliveries for state tracking
    frame = frame[frame["is_legal"] == True].copy()

    # Remove DLS / no-result matches
    frame = frame[~frame["method"].fillna("").str.contains("D/L|DLS", case=False, regex=True)]
    frame = frame[~frame["result"].fillna("").str.contains("no result", case=False)]

    # Must have a target
    frame = frame[frame["target_runs"].notna() & (frame["target_runs"] > 0)].copy()

    # Must have a winner for labeling
    frame = frame[frame["winner"].notna() & (frame["winner"] != "")].copy()

    # Create label: did the chasing team win?
    frame["is_chasing_win"] = (frame["winner"] == frame["batting_team"]).astype(int)

    # Rename cumulative columns to match our feature names
    frame["team_runs"] = frame["cum_runs"].astype(int)
    frame["team_wickets"] = frame["cum_wickets"].astype(int)
    frame["team_balls"] = frame["cum_balls"].astype(int)

    # Apply ball limits
    if rules.max_balls is not None:
        frame = frame[frame["team_balls"].between(1, rules.max_balls)]

    frame = frame[frame["team_runs"] >= 0]
    frame = frame[frame["team_wickets"].between(0, 10)]

    frame = frame.sort_values(["match_id", "team_balls"]).reset_index(drop=True)
    return frame


def clean_legacy_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean legacy IPL.csv data. Kept for backward compatibility."""
    frame = df.copy()
    frame.columns = [column.strip() for column in frame.columns]
    if "H1" in frame.columns:
        frame = frame.drop(columns=["H1"])

    numeric_candidates = [
        "innings", "over", "ball", "runs_total", "runs_target",
        "team_runs", "team_balls", "team_wicket", "year", "balls_per_over",
    ]
    for column in numeric_candidates:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    text_candidates = ["batting_team", "bowling_team", "venue", "match_won_by", "method", "result_type"]
    for column in text_candidates:
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.strip()
            frame.loc[frame[column].isin(["", "NA", "nan", "None"]), column] = np.nan

    frame = frame.drop_duplicates(
        subset=["match_id", "innings", "team_balls", "team_runs", "team_wicket", "batter", "bowler"],
        keep="last",
    )
    frame = frame[frame["innings"] == 2].copy()
    frame = frame[frame["balls_per_over"].fillna(6) == 6].copy()
    frame = frame[frame["team_balls"].between(1, 120)]
    frame = frame[frame["team_runs"].ge(0)]
    frame = frame[frame["team_wicket"].between(0, 10)]
    frame = frame[frame["runs_target"].notna() & frame["runs_target"].ge(1)]
    frame = frame[~frame["result_type"].fillna("").str.contains("no result", case=False)]
    frame = frame[~frame["method"].fillna("").str.contains("D/L|DLS", case=False, regex=True)]
    frame["match_won_by"] = frame["match_won_by"].fillna("")
    frame["is_chasing_win"] = (frame["match_won_by"] == frame["batting_team"]).astype(int)
    frame = frame.sort_values(["match_id", "team_balls", "team_runs", "team_wicket"]).reset_index(drop=True)

    # Rename for compatibility
    if "team_wicket" in frame.columns and "team_wickets" not in frame.columns:
        frame["team_wickets"] = frame["team_wicket"]
    if "runs_target" in frame.columns and "target_runs" not in frame.columns:
        frame["target_runs"] = frame["runs_target"]

    return frame


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_state_features(
    frame: pd.DataFrame,
    fmt: CricketFormat = CricketFormat.T20,
    max_overs_override: int | None = None,
) -> pd.DataFrame:
    """Add chase-state features. Format-aware phase thresholds and pressure scaling."""
    rules = get_format_rules(fmt)
    max_balls = get_max_balls(fmt, max_overs_override)

    df = frame.copy()
    df["target_runs"] = df["target_runs"].astype(int)
    df["team_wickets"] = df["team_wickets"].astype(int)
    df["balls_remaining"] = max_balls - df["team_balls"]
    df["runs_required"] = df["target_runs"] - df["team_runs"]
    df["wickets_remaining"] = 10 - df["team_wickets"]

    df = df[(df["balls_remaining"] >= 0) & (df["runs_required"] >= 0) & (df["wickets_remaining"] >= 0)].copy()

    # Run rates
    df["current_run_rate"] = np.where(df["team_balls"] > 0, df["team_runs"] * 6 / df["team_balls"], 0.0)
    df["required_run_rate"] = np.where(df["balls_remaining"] > 0, df["runs_required"] * 6 / df["balls_remaining"], 0.0)
    df["required_run_rate_gap"] = df["required_run_rate"] - df["current_run_rate"]

    # Phase features (format-aware)
    if rules.max_balls is not None and rules.powerplay_end_balls > 0:
        df["phase_powerplay"] = (df["team_balls"] <= rules.powerplay_end_balls).astype(int)
        df["phase_middle"] = (
            (df["team_balls"] > rules.powerplay_end_balls) & (df["team_balls"] <= rules.middle_end_balls)
        ).astype(int)
        df["phase_death"] = (df["team_balls"] > rules.death_start_balls).astype(int)
    else:
        # Tests: no phases
        df["phase_powerplay"] = 0
        df["phase_middle"] = 0
        df["phase_death"] = 0

    # Pressure index (format-scaled)
    df["pressure_index"] = (
        df["required_run_rate"].clip(lower=0)
        * (1 + (1 - (df["wickets_remaining"] / 10)).clip(lower=0))
        * np.where(df["balls_remaining"] > 0, 1 + (24 / (df["balls_remaining"] + 24)), 2.0)
    )

    # Momentum features (rolling windows)
    if "runs_total" in df.columns:
        df["momentum_last_6"] = _recent_runs_feature(df, window=6)
        df["momentum_last_12"] = _recent_runs_feature(df, window=12)
        df["momentum_last_2_overs"] = _recent_runs_feature(df, window=12)
    else:
        df["momentum_last_6"] = 0.0
        df["momentum_last_12"] = 0.0
        df["momentum_last_2_overs"] = 0.0

    # Momentum score (simplified for batch training)
    df["momentum_score"] = np.where(
        df["required_run_rate"] > 0,
        (df["current_run_rate"] - df["required_run_rate"]) / df["required_run_rate"].clip(lower=1),
        0.0
    ).clip(-1.0, 1.0)

    # Momentum shift flag: detect large deviations
    df["momentum_shift_flag"] = (df["momentum_last_6"] >= rules.momentum_shift_runs).astype(int)

    # Chase difficulty index
    avg_score = rules.avg_first_innings_score
    df["chase_difficulty_index"] = np.where(
        df["balls_remaining"] > 0,
        (
            np.minimum(df["required_run_rate"] / 18.0, 1.0) * 0.45
            + (1.0 - df["wickets_remaining"] / 10.0) * 0.35
            + np.minimum(df["target_runs"] / (avg_score * 1.5), 1.0) * 0.20
        ),
        1.0
    ).clip(0.0, 1.0)

    # Run rate deviation (normalized)
    df["run_rate_deviation"] = np.where(
        df["required_run_rate"] > 0,
        (df["current_run_rate"] - df["required_run_rate"]) / df["required_run_rate"].clip(lower=1),
        0.0
    )

    # Overs remaining ratio (normalized across formats)
    df["overs_remaining_ratio"] = np.where(
        max_balls > 0,
        df["balls_remaining"] / max_balls,
        0.5
    )

    # Wickets per runs ratio (collapse indicator)
    df["wickets_per_runs_ratio"] = np.where(
        df["team_runs"] > 0,
        df["team_wickets"] / df["team_runs"],
        0.0
    )

    # Runs per wicket (batting depth indicator)
    df["runs_per_wicket"] = np.where(
        df["team_wickets"] > 0,
        df["team_runs"] / df["team_wickets"],
        df["team_runs"].astype(float)
    )

    return df


def _recent_runs_feature(df: pd.DataFrame, window: int) -> pd.Series:
    return (
        df.groupby("match_id")["runs_total"]
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )


# ---------------------------------------------------------------------------
# Build training frame
# ---------------------------------------------------------------------------

def build_training_frame(
    df: pd.DataFrame,
    fmt: CricketFormat = CricketFormat.T20,
    use_legacy: bool = False,
) -> ChaseFeaturePackage:
    """
    Build a complete training DataFrame with features and labels.
    Supports both Cricsheet and legacy IPL.csv data.
    """
    if use_legacy:
        cleaned = clean_legacy_data(df)
    else:
        cleaned = clean_cricsheet_data(df, fmt)

    featured = add_state_features(cleaned, fmt)

    keep_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["is_chasing_win", "match_id"]
    available_columns = [column for column in keep_columns if column in featured.columns]
    training_df = featured[available_columns].dropna(subset=["is_chasing_win"]).copy()

    return ChaseFeaturePackage(
        dataset=training_df,
        numeric_features=[column for column in NUMERIC_COLUMNS if column in training_df.columns],
        categorical_features=[column for column in CATEGORICAL_COLUMNS if column in training_df.columns],
    )


# ---------------------------------------------------------------------------
# Live feature row builder
# ---------------------------------------------------------------------------

def build_live_feature_row(
    match_state: LiveMatchState,
    venue: str | None = None,
) -> pd.DataFrame:
    """Build a single feature row from live match state. Format-aware."""
    fmt = CricketFormat(match_state.format)
    rules = get_format_rules(fmt)
    max_balls = get_max_balls(fmt, match_state.max_overs_override)
    effective_target = match_state.effective_target

    balls_remaining = max(max_balls - match_state.team_balls, 0)
    runs_required = max(effective_target - match_state.team_runs, 0)
    wickets_remaining = max(10 - match_state.team_wickets, 0)

    current_run_rate = safe_divide(match_state.team_runs * 6, match_state.team_balls)
    required_run_rate = safe_divide(runs_required * 6, balls_remaining)

    pressure_index = (
        max(required_run_rate, 0)
        * (1 + max(1 - wickets_remaining / 10, 0))
        * (1 + 24 / (balls_remaining + 24) if balls_remaining > 0 else 2.0)
    )

    recent_ball_sum = float(sum(match_state.recent_ball_runs[-6:]))
    recent_12_sum = float(sum(match_state.recent_ball_runs[-12:]))
    recent_over_sum = float(sum(match_state.recent_over_runs[-2:])) if match_state.recent_over_runs else 0.0

    # Momentum score
    if match_state.recent_over_runs and required_run_rate > 0:
        last_overs = match_state.recent_over_runs[-3:]
        avg_recent = sum(last_overs) / len(last_overs)
        momentum_score = max(-1.0, min(1.0, (avg_recent / required_run_rate - 1.0) * 0.7))
    else:
        momentum_score = 0.0

    # Momentum shift flag
    momentum_shift = 1 if recent_ball_sum >= rules.momentum_shift_runs else 0

    # Chase difficulty
    chase_difficulty = min(1.0, (
        min(required_run_rate / 18.0, 1.0) * 0.45
        + (1.0 - wickets_remaining / 10.0) * 0.35
        + min(effective_target / (rules.avg_first_innings_score * 1.5), 1.0) * 0.20
    )) if balls_remaining > 0 else 1.0

    # Phase detection
    if rules.max_balls and rules.powerplay_end_balls > 0:
        phase_pp = int(match_state.team_balls <= rules.powerplay_end_balls)
        phase_mid = int(rules.powerplay_end_balls < match_state.team_balls <= rules.middle_end_balls)
        phase_death = int(match_state.team_balls > rules.death_start_balls)
    else:
        phase_pp = phase_mid = phase_death = 0

    payload: dict[str, Any] = {
        "batting_team": match_state.batting_team,
        "bowling_team": match_state.bowling_team,
        "venue": venue or match_state.venue or "Unknown",
        "team_runs": match_state.team_runs,
        "team_wickets": match_state.team_wickets,
        "team_balls": match_state.team_balls,
        "target_runs": effective_target,
        "runs_required": runs_required,
        "balls_remaining": balls_remaining,
        "wickets_remaining": wickets_remaining,
        "current_run_rate": current_run_rate,
        "required_run_rate": required_run_rate,
        "required_run_rate_gap": required_run_rate - current_run_rate,
        "pressure_index": pressure_index,
        "momentum_last_6": recent_ball_sum,
        "momentum_last_12": recent_12_sum,
        "momentum_last_2_overs": recent_over_sum,
        "momentum_score": momentum_score,
        "momentum_shift_flag": momentum_shift,
        "phase_powerplay": phase_pp,
        "phase_middle": phase_mid,
        "phase_death": phase_death,
        "chase_difficulty_index": chase_difficulty,
        "run_rate_deviation": safe_divide(current_run_rate - required_run_rate, max(required_run_rate, 1)),
        "overs_remaining_ratio": balls_remaining / max_balls if max_balls > 0 else 0.5,
        "wickets_per_runs_ratio": safe_divide(match_state.team_wickets, max(match_state.team_runs, 1)),
        "runs_per_wicket": safe_divide(match_state.team_runs, max(match_state.team_wickets, 1), default=float(match_state.team_runs)),
    }
    return pd.DataFrame([payload])
