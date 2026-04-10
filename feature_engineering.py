from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from chaseiq.config import T20_MAX_BALLS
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
    "phase_powerplay",
    "phase_middle",
    "phase_death",
]

CATEGORICAL_COLUMNS = ["batting_team", "bowling_team", "venue"]


@dataclass
class ChaseFeaturePackage:
    dataset: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]


def clean_historical_data(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame.columns = [column.strip() for column in frame.columns]
    if "H1" in frame.columns:
        frame = frame.drop(columns=["H1"])

    numeric_candidates = [
        "innings",
        "over",
        "ball",
        "runs_total",
        "runs_target",
        "team_runs",
        "team_balls",
        "team_wicket",
        "year",
        "balls_per_over",
    ]
    for column in numeric_candidates:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    text_candidates = [
        "batting_team",
        "bowling_team",
        "venue",
        "match_won_by",
        "method",
        "result_type",
    ]
    for column in text_candidates:
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.strip()
            frame.loc[frame[column].isin(["", "NA", "nan", "None"]), column] = np.nan

    frame = frame.drop_duplicates(
        subset=[
            "match_id",
            "innings",
            "team_balls",
            "team_runs",
            "team_wicket",
            "batter",
            "bowler",
        ],
        keep="last",
    )

    frame = frame[frame["innings"] == 2].copy()
    frame = frame[frame["balls_per_over"].fillna(6) == 6].copy()
    frame = frame[frame["team_balls"].between(1, T20_MAX_BALLS)]
    frame = frame[frame["team_runs"].ge(0)]
    frame = frame[frame["team_wicket"].between(0, 10)]
    frame = frame[frame["runs_target"].notna()]
    frame = frame[frame["runs_target"].ge(1)]

    frame = frame[~frame["result_type"].fillna("").str.contains("no result", case=False)]
    frame = frame[~frame["method"].fillna("").str.contains("D/L|DLS", case=False, regex=True)]

    frame["match_won_by"] = frame["match_won_by"].fillna("")
    frame["is_chasing_win"] = (frame["match_won_by"] == frame["batting_team"]).astype(int)

    frame = frame.sort_values(["match_id", "team_balls", "team_runs", "team_wicket"]).reset_index(drop=True)
    return frame


def add_state_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["target_runs"] = df["runs_target"].astype(int)
    df["team_wickets"] = df["team_wicket"].astype(int)
    df["balls_remaining"] = T20_MAX_BALLS - df["team_balls"]
    df["runs_required"] = df["target_runs"] - df["team_runs"]
    df["wickets_remaining"] = 10 - df["team_wickets"]

    df = df[(df["balls_remaining"] >= 0) & (df["runs_required"] >= 0) & (df["wickets_remaining"] >= 0)].copy()

    df["current_run_rate"] = np.where(df["team_balls"] > 0, df["team_runs"] * 6 / df["team_balls"], 0.0)
    df["required_run_rate"] = np.where(df["balls_remaining"] > 0, df["runs_required"] * 6 / df["balls_remaining"], 0.0)
    df["required_run_rate_gap"] = df["required_run_rate"] - df["current_run_rate"]

    df["phase_powerplay"] = (df["team_balls"] <= 36).astype(int)
    df["phase_middle"] = ((df["team_balls"] > 36) & (df["team_balls"] <= 90)).astype(int)
    df["phase_death"] = (df["team_balls"] > 90).astype(int)

    df["pressure_index"] = (
        df["required_run_rate"].clip(lower=0)
        * (1 + (1 - (df["wickets_remaining"] / 10)).clip(lower=0))
        * np.where(df["balls_remaining"] > 0, 1 + (24 / (df["balls_remaining"] + 24)), 2.0)
    )

    df["momentum_last_6"] = _recent_runs_feature(df, window=6)
    df["momentum_last_12"] = _recent_runs_feature(df, window=12)
    df["momentum_last_2_overs"] = _recent_runs_feature(df, window=12)
    return df


def _recent_runs_feature(df: pd.DataFrame, window: int) -> pd.Series:
    return (
        df.groupby("match_id")["runs_total"]
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )


def build_training_frame(df: pd.DataFrame) -> ChaseFeaturePackage:
    cleaned = clean_historical_data(df)
    featured = add_state_features(cleaned)
    keep_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["is_chasing_win", "match_id"]
    available_columns = [column for column in keep_columns if column in featured.columns]
    training_df = featured[available_columns].dropna(subset=["is_chasing_win"]).copy()
    return ChaseFeaturePackage(
        dataset=training_df,
        numeric_features=[column for column in NUMERIC_COLUMNS if column in training_df.columns],
        categorical_features=[column for column in CATEGORICAL_COLUMNS if column in training_df.columns],
    )


def build_live_feature_row(match_state: LiveMatchState, venue: str | None = None) -> pd.DataFrame:
    balls_remaining = max(T20_MAX_BALLS - match_state.team_balls, 0)
    runs_required = max(match_state.target_runs - match_state.team_runs, 0)
    wickets_remaining = max(10 - match_state.team_wickets, 0)

    current_run_rate = safe_divide(match_state.team_runs * 6, match_state.team_balls)
    required_run_rate = safe_divide(runs_required * 6, balls_remaining)
    pressure_index = required_run_rate * (1 + (1 - wickets_remaining / 10))
    recent_ball_sum = float(sum(match_state.recent_ball_runs[-6:]))
    recent_12_sum = float(sum(match_state.recent_ball_runs[-12:]))
    recent_over_sum = float(sum(match_state.recent_over_runs[-2:]))

    payload: dict[str, Any] = {
        "batting_team": match_state.batting_team,
        "bowling_team": match_state.bowling_team,
        "venue": venue or match_state.raw_payload.get("venue", "Unknown"),
        "team_runs": match_state.team_runs,
        "team_wickets": match_state.team_wickets,
        "team_balls": match_state.team_balls,
        "target_runs": match_state.target_runs,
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
        "phase_powerplay": int(match_state.team_balls <= 36),
        "phase_middle": int(36 < match_state.team_balls <= 90),
        "phase_death": int(match_state.team_balls > 90),
    }
    return pd.DataFrame([payload])
