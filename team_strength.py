from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from chaseiq.schemas import LiveMatchState


BATTER_ROLES = {"Batter", "WK-Batter", "Wicketkeeper", "WK"}
BOWLER_ROLES = {"Bowler"}
ALL_ROUNDER_ROLES = {"All-Rounder", "All Rounder"}


@dataclass
class TeamStrengthSnapshot:
    batting_team_strength: float
    bowling_team_strength: float
    batting_strength: float
    bowling_strength: float
    all_rounder_strength: float
    top5_value: float
    strength_diff_normalized: float


def build_team_strength_table(auction_df: pd.DataFrame) -> pd.DataFrame:
    df = auction_df.copy()
    df.columns = [column.strip() for column in df.columns]
    df["Price_Cr"] = pd.to_numeric(df["Price_Cr"], errors="coerce").fillna(0.0)
    df["Role"] = df["Role"].astype(str).str.strip()
    df["Team"] = df["Team"].astype(str).str.strip()

    df["batting_weight"] = np.where(df["Role"].isin(BATTER_ROLES), 1.0, np.where(df["Role"].isin(ALL_ROUNDER_ROLES), 0.65, 0.15))
    df["bowling_weight"] = np.where(df["Role"].isin(BOWLER_ROLES), 1.0, np.where(df["Role"].isin(ALL_ROUNDER_ROLES), 0.7, 0.1))
    df["all_rounder_weight"] = np.where(df["Role"].isin(ALL_ROUNDER_ROLES), 1.0, 0.0)

    grouped = df.groupby("Team", as_index=False).apply(_aggregate_team_strength).reset_index(drop=True)
    numeric_columns = [
        "team_strength",
        "batting_strength",
        "bowling_strength",
        "all_rounder_strength",
        "top5_player_value",
    ]
    for column in numeric_columns:
        denominator = grouped[column].max()
        grouped[f"{column}_normalized"] = grouped[column] / denominator if denominator else 0.0
    return grouped


def _aggregate_team_strength(team_df: pd.DataFrame) -> pd.Series:
    top5_value = team_df["Price_Cr"].nlargest(5).sum()
    return pd.Series(
        {
            "team_strength": team_df["Price_Cr"].sum(),
            "batting_strength": (team_df["Price_Cr"] * team_df["batting_weight"]).sum(),
            "bowling_strength": (team_df["Price_Cr"] * team_df["bowling_weight"]).sum(),
            "all_rounder_strength": (team_df["Price_Cr"] * team_df["all_rounder_weight"]).sum(),
            "top5_player_value": top5_value,
        }
    )


def get_team_strength_snapshot(strength_table: pd.DataFrame, batting_team: str, bowling_team: str) -> TeamStrengthSnapshot:
    batting_row = _lookup_team(strength_table, batting_team)
    bowling_row = _lookup_team(strength_table, bowling_team)
    diff = batting_row["team_strength_normalized"] - bowling_row["team_strength_normalized"]
    return TeamStrengthSnapshot(
        batting_team_strength=float(batting_row["team_strength_normalized"]),
        bowling_team_strength=float(bowling_row["team_strength_normalized"]),
        batting_strength=float(batting_row["batting_strength_normalized"]),
        bowling_strength=float(bowling_row["bowling_strength_normalized"]),
        all_rounder_strength=float(batting_row["all_rounder_strength_normalized"]),
        top5_value=float(batting_row["top5_player_value_normalized"]),
        strength_diff_normalized=float(diff),
    )


def _lookup_team(strength_table: pd.DataFrame, team: str) -> pd.Series:
    team_row = strength_table.loc[strength_table["Team"].str.lower() == team.lower()]
    if team_row.empty:
        return pd.Series(
            {
                "Team": team,
                "team_strength_normalized": 0.5,
                "batting_strength_normalized": 0.5,
                "bowling_strength_normalized": 0.5,
                "all_rounder_strength_normalized": 0.5,
                "top5_player_value_normalized": 0.5,
            }
        )
    return team_row.iloc[0]


def strength_features_for_live_state(match_state: LiveMatchState, strength_table: pd.DataFrame) -> dict[str, float]:
    snapshot = get_team_strength_snapshot(
        strength_table=strength_table,
        batting_team=match_state.batting_team,
        bowling_team=match_state.bowling_team,
    )
    return {
        "batting_team_strength": snapshot.batting_team_strength,
        "bowling_team_strength": snapshot.bowling_team_strength,
        "batting_strength": snapshot.batting_strength,
        "bowling_strength": snapshot.bowling_strength,
        "all_rounder_strength": snapshot.all_rounder_strength,
        "top5_value": snapshot.top5_value,
        "strength_diff_normalized": snapshot.strength_diff_normalized,
    }
