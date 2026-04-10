from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from chaseiq.config import AUCTION_DATA_PATH, MODELS_DIR
from chaseiq.data import load_auction_data
from chaseiq.modeling import logit_to_probability, probability_to_logit
from chaseiq.schemas import LiveMatchState
from chaseiq.utils import clip_probability, load_joblib, load_json
from feature_engineering import build_live_feature_row
from player_stats_scraper import PlayerStatsScraper, build_player_context_features
from team_strength import build_team_strength_table, strength_features_for_live_state


class ModelArtifactsMissingError(FileNotFoundError):
    """Raised when the trained model artifacts are not available yet."""


class HybridPredictor:
    def __init__(
        self,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
        auction_path: Path | None = None,
        player_scraper: PlayerStatsScraper | None = None,
    ) -> None:
        self.model_path = model_path or MODELS_DIR / "best_model.joblib"
        self.metadata_path = metadata_path or MODELS_DIR / "best_model_metadata.json"
        self._validate_artifacts()
        self.metadata = load_json(self.metadata_path)
        self.model = load_joblib(self.model_path)
        auction_df = load_auction_data(auction_path or AUCTION_DATA_PATH)
        self.team_strength_table = build_team_strength_table(auction_df)
        self.player_scraper = player_scraper or PlayerStatsScraper()

    def _validate_artifacts(self) -> None:
        missing_paths = [path for path in [self.model_path, self.metadata_path] if not path.exists()]
        if missing_paths:
            missing_display = ", ".join(str(path) for path in missing_paths)
            raise ModelArtifactsMissingError(
                "ChaseIQ model artifacts were not found. Train the project first with "
                "`python train_model.py`. Missing files: "
                f"{missing_display}"
            )

    def predict(self, match_state: LiveMatchState) -> dict[str, object]:
        base_features = build_live_feature_row(match_state)
        base_probability = float(self.model.predict_proba(base_features)[:, 1][0])

        team_strength_features = strength_features_for_live_state(match_state, self.team_strength_table)
        player_context = self.player_scraper.build_player_context(
            striker=match_state.striker,
            non_striker=match_state.non_striker,
            bowler=match_state.bowler,
        )
        player_features = build_player_context_features(player_context)

        final_probability = self._apply_hybrid_adjustments(
            base_probability=base_probability,
            team_features=team_strength_features,
            player_features=player_features,
            match_state=match_state,
        )

        return {
            "batting_team": match_state.batting_team,
            "bowling_team": match_state.bowling_team,
            "base_model_win_probability": base_probability,
            "final_win_probability": final_probability,
            "bowling_team_win_probability": 1 - final_probability,
            "predicted_winner": match_state.batting_team if final_probability >= 0.5 else match_state.bowling_team,
            "confidence": abs(final_probability - 0.5) * 2,
            "team_strength_features": team_strength_features,
            "player_features": player_features,
            "player_context": {
                "striker": player_context.striker_name,
                "non_striker": player_context.non_striker_name,
                "bowler": player_context.bowler_name,
                "striker_threat": player_context.striker_threat,
                "non_striker_support": player_context.non_striker_support,
                "current_bowler_threat": player_context.current_bowler_threat,
            },
        }

    def _apply_hybrid_adjustments(
        self,
        base_probability: float,
        team_features: dict[str, float],
        player_features: dict[str, float],
        match_state: LiveMatchState,
    ) -> float:
        base_logit = probability_to_logit(base_probability)
        team_adjustment = (
            0.55 * team_features["strength_diff_normalized"]
            + 0.15 * (team_features["batting_strength"] - team_features["bowling_strength"])
            + 0.1 * (team_features["top5_value"] - 0.5)
        )
        player_adjustment = (
            0.35 * (player_features["striker_threat"] - player_features["current_bowler_threat"])
            + 0.2 * (player_features["non_striker_support"] - 0.5)
        )
        innings_finish_boost = 0.0
        if match_state.team_balls >= 96:
            innings_finish_boost = 0.1 * (1 if match_state.target_runs - match_state.team_runs <= 20 else -1)

        adjusted = logit_to_probability(base_logit + team_adjustment + player_adjustment + innings_finish_boost)
        return clip_probability(adjusted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChaseIQ live prediction from manual inputs.")
    parser.add_argument("--batting-team", required=True)
    parser.add_argument("--bowling-team", required=True)
    parser.add_argument("--team-runs", required=True, type=int)
    parser.add_argument("--team-wickets", required=True, type=int)
    parser.add_argument("--team-balls", required=True, type=int)
    parser.add_argument("--target-runs", required=True, type=int)
    parser.add_argument("--striker", default=None)
    parser.add_argument("--non-striker", default=None)
    parser.add_argument("--bowler", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = HybridPredictor()
    state = LiveMatchState(
        match_id=None,
        batting_team=args.batting_team,
        bowling_team=args.bowling_team,
        team_runs=args.team_runs,
        team_wickets=args.team_wickets,
        team_balls=args.team_balls,
        target_runs=args.target_runs,
        striker=args.striker,
        non_striker=args.non_striker,
        bowler=args.bowler,
    )
    prediction = predictor.predict(state)
    print(pd.Series(prediction).to_string())


if __name__ == "__main__":
    main()
