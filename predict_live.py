"""
Format-Aware Hybrid Live Prediction Engine
Combines base model probability with team strength, player roles,
and momentum analysis for any cricket format.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from chaseiq.config import (
    CricketFormat,
    LEGACY_AUCTION_DATA_PATH,
    MODELS_DIR,
    get_model_dir,
)
from chaseiq.modeling import logit_to_probability, probability_to_logit
from chaseiq.schemas import LiveMatchState
from chaseiq.utils import clip_probability, load_joblib, load_json
from feature_engineering import build_live_feature_row
from momentum_engine import MomentumAnalyzer
from player_stats_scraper import PlayerStatsScraper, build_player_context_features
from team_strength import (
    build_team_strength_table,
    build_team_strength_from_matches,
    strength_features_for_live_state,
)


class ModelArtifactsMissingError(FileNotFoundError):
    """Raised when the trained model artifacts are not available yet."""


class HybridPredictor:
    def __init__(
        self,
        fmt: CricketFormat | str = CricketFormat.T20,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
        player_profiles: dict | None = None,
        strength_table: pd.DataFrame | None = None,
    ) -> None:
        if isinstance(fmt, str):
            try:
                self.fmt = CricketFormat(fmt)
            except ValueError:
                self.fmt = CricketFormat.T20
        else:
            self.fmt = fmt

        # Try format-specific model first, then legacy
        if model_path:
            self.model_path = model_path
            self.metadata_path = metadata_path or model_path.parent / "best_model_metadata.json"
        else:
            fmt_model_dir = get_model_dir(self.fmt)
            if (fmt_model_dir / "best_model.joblib").exists():
                self.model_path = fmt_model_dir / "best_model.joblib"
                self.metadata_path = fmt_model_dir / "best_model_metadata.json"
            else:
                # Fall back to legacy models
                self.model_path = MODELS_DIR / "best_model.joblib"
                self.metadata_path = MODELS_DIR / "best_model_metadata.json"

        self._validate_artifacts()
        self.metadata = load_json(self.metadata_path)
        self.model = load_joblib(self.model_path)

        # Team strength
        if strength_table is not None:
            self.team_strength_table = strength_table
        else:
            # Try to load legacy auction data
            try:
                from chaseiq.data import load_auction_data
                auction_df = load_auction_data()
                self.team_strength_table = build_team_strength_table(auction_df)
            except FileNotFoundError:
                self.team_strength_table = pd.DataFrame()

        # Player context
        self.player_scraper = PlayerStatsScraper(
            player_profiles=player_profiles or {},
            fmt=self.fmt,
        )

        # Momentum analyzer
        self.momentum_analyzer = MomentumAnalyzer(self.fmt)

    def _validate_artifacts(self) -> None:
        missing_paths = [path for path in [self.model_path, self.metadata_path] if not path.exists()]
        if missing_paths:
            missing_display = ", ".join(str(path) for path in missing_paths)
            raise ModelArtifactsMissingError(
                f"ChaseIQ model artifacts not found. Train with "
                f"`python train_model.py --format {self.fmt.value}`. "
                f"Missing: {missing_display}"
            )

    def predict(self, match_state: LiveMatchState) -> dict[str, object]:
        """Generate a full prediction with all context layers."""
        # Base model prediction
        base_features = build_live_feature_row(match_state)
        base_probability = float(self.model.predict_proba(base_features)[:, 1][0])

        # Team strength features
        team_strength_features = strength_features_for_live_state(
            match_state, self.team_strength_table
        )

        # Player context (role-aware, phase-aware)
        player_context = self.player_scraper.build_player_context(
            striker=match_state.striker,
            non_striker=match_state.non_striker,
            bowler=match_state.bowler,
            team_balls=match_state.team_balls,
        )
        player_features = build_player_context_features(player_context)

        # Momentum analysis
        momentum = self.momentum_analyzer.analyze(
            recent_over_runs=match_state.recent_over_runs,
            target=match_state.effective_target,
            team_runs=match_state.team_runs,
            team_balls=match_state.team_balls,
            team_wickets=match_state.team_wickets,
            max_overs_override=match_state.max_overs_override,
        )

        # Hybrid fusion
        final_probability = self._apply_hybrid_adjustments(
            base_probability=base_probability,
            team_features=team_strength_features,
            player_features=player_features,
            match_state=match_state,
            momentum_score=momentum.momentum_score,
        )

        return {
            "batting_team": match_state.batting_team,
            "bowling_team": match_state.bowling_team,
            "format": match_state.format,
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
                "striker_role": player_context.striker_role,
                "bowler_type": player_context.bowler_type,
                "striker_threat": player_context.striker_threat,
                "non_striker_support": player_context.non_striker_support,
                "current_bowler_threat": player_context.current_bowler_threat,
            },
            "momentum": {
                "score": momentum.momentum_score,
                "is_shifting": momentum.is_shifting,
                "direction": momentum.shift_direction,
                "description": momentum.shift_description,
                "projected_score": momentum.projected_score,
                "par_score": momentum.par_score,
                "chase_difficulty": momentum.chase_difficulty,
            },
        }

    def _apply_hybrid_adjustments(
        self,
        base_probability: float,
        team_features: dict[str, float],
        player_features: dict[str, float],
        match_state: LiveMatchState,
        momentum_score: float = 0.0,
    ) -> float:
        base_logit = probability_to_logit(base_probability)

        # Team adjustment
        team_adjustment = (
            0.45 * team_features.get("strength_diff_normalized", 0)
            + 0.15 * (team_features.get("batting_strength", 0.5) - team_features.get("bowling_strength", 0.5))
            + 0.10 * (team_features.get("top5_value", 0.5) - 0.5)
            + 0.15 * team_features.get("head_to_head_advantage", 0)
            + 0.15 * (
                team_features.get("batting_team_recent_form", 0.5)
                - team_features.get("bowling_team_recent_form", 0.5)
            )
        )

        # Player adjustment (role-aware)
        player_adjustment = (
            0.35 * (player_features["striker_threat"] - player_features["current_bowler_threat"])
            + 0.2 * (player_features["non_striker_support"] - 0.5)
        )

        # Momentum adjustment
        momentum_adjustment = 0.2 * momentum_score

        # Innings finish boost (format-aware)
        innings_finish_boost = 0.0
        from chaseiq.config import get_format_rules
        rules = get_format_rules(match_state.format)
        if rules.max_balls and match_state.team_balls >= rules.max_balls * 0.8:
            runs_left = match_state.effective_target - match_state.team_runs
            if runs_left <= 20:
                innings_finish_boost = 0.1
            elif runs_left > 50:
                innings_finish_boost = -0.1

        adjusted = logit_to_probability(
            base_logit + team_adjustment + player_adjustment + momentum_adjustment + innings_finish_boost
        )
        return clip_probability(adjusted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChaseIQ live prediction.")
    parser.add_argument("--format", default="T20", choices=["T20", "ODI", "Test"])
    parser.add_argument("--batting-team", required=True)
    parser.add_argument("--bowling-team", required=True)
    parser.add_argument("--team-runs", required=True, type=int)
    parser.add_argument("--team-wickets", required=True, type=int)
    parser.add_argument("--team-balls", required=True, type=int)
    parser.add_argument("--target-runs", required=True, type=int)
    parser.add_argument("--max-overs", type=int, default=None, help="Reduced overs (rain)")
    parser.add_argument("--revised-target", type=int, default=None, help="DLS revised target")
    parser.add_argument("--striker", default=None)
    parser.add_argument("--non-striker", default=None)
    parser.add_argument("--bowler", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fmt = CricketFormat(args.format)
    predictor = HybridPredictor(fmt=fmt)

    state = LiveMatchState(
        match_id=None,
        batting_team=args.batting_team,
        bowling_team=args.bowling_team,
        team_runs=args.team_runs,
        team_wickets=args.team_wickets,
        team_balls=args.team_balls,
        target_runs=args.target_runs,
        format=args.format,
        max_overs_override=args.max_overs,
        target_override=args.revised_target,
        striker=args.striker,
        non_striker=args.non_striker,
        bowler=args.bowler,
    )
    prediction = predictor.predict(state)
    print(pd.Series(prediction).to_string())


if __name__ == "__main__":
    main()
