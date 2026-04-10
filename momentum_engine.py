"""
Momentum & Required Run Rate Engine
Provides over-by-over momentum analysis, momentum shift detection,
and format-aware run rate intelligence.
"""
from __future__ import annotations

from dataclasses import dataclass

from chaseiq.config import CricketFormat, FormatRules, get_format_rules, get_max_balls
from chaseiq.utils import safe_divide


@dataclass
class MomentumResult:
    """Result of momentum analysis."""
    momentum_score: float         # -1.0 (bowling dominant) to +1.0 (batting dominant)
    is_shifting: bool             # Whether momentum is currently shifting
    shift_direction: str          # "batting", "bowling", or "neutral"
    shift_description: str        # Human-readable description
    projected_score: float        # Linear projection of final score
    par_score: float              # What the score should be at this stage
    chase_difficulty: float       # 0.0 (easy) to 1.0 (impossible)


class MomentumAnalyzer:
    """Analyzes over-by-over momentum and detects momentum shifts."""

    def __init__(self, fmt: CricketFormat | str) -> None:
        self.rules: FormatRules = get_format_rules(fmt)

    def analyze(
        self,
        recent_over_runs: list[int],
        target: int,
        team_runs: int,
        team_balls: int,
        team_wickets: int,
        max_overs_override: int | None = None,
    ) -> MomentumResult:
        """Full momentum analysis for the current match state."""
        max_balls = get_max_balls(self.rules.format, max_overs_override)
        balls_remaining = max(max_balls - team_balls, 0)
        runs_required = max(target - team_runs, 0)

        crr = safe_divide(team_runs * 6, team_balls)
        rrr = safe_divide(runs_required * 6, balls_remaining)

        # Momentum score from recent overs
        momentum_score = self._calculate_momentum_score(recent_over_runs, rrr)

        # Momentum shift detection
        is_shifting, shift_dir, shift_desc = self._detect_shift(
            recent_over_runs, target, team_runs, runs_required, rrr, team_wickets
        )

        # Projection and par score
        projected = self._projected_score(team_runs, crr, balls_remaining)
        par = self._par_score(team_balls, target, max_balls)

        # Chase difficulty
        chase_diff = self._chase_difficulty(target, runs_required, balls_remaining, team_wickets)

        return MomentumResult(
            momentum_score=round(momentum_score, 3),
            is_shifting=is_shifting,
            shift_direction=shift_dir,
            shift_description=shift_desc,
            projected_score=round(projected, 1),
            par_score=round(par, 1),
            chase_difficulty=round(chase_diff, 3),
        )

    def _calculate_momentum_score(self, recent_over_runs: list[int], rrr: float) -> float:
        """
        Calculate momentum score from -1.0 to +1.0.
        Positive = batting dominant, Negative = bowling dominant.
        """
        if not recent_over_runs:
            return 0.0

        last_3 = recent_over_runs[-3:] if len(recent_over_runs) >= 3 else recent_over_runs
        avg_recent = sum(last_3) / len(last_3)

        if rrr <= 0:
            return 1.0  # Already won
        if rrr > 36:
            return -1.0  # Impossible

        # How recent scoring compares to required rate
        rate_ratio = safe_divide(avg_recent, rrr, default=1.0)

        # Check for acceleration or deceleration
        if len(recent_over_runs) >= 2:
            trend = recent_over_runs[-1] - recent_over_runs[-2]
        else:
            trend = 0

        # Combine rate performance and trend
        score = (rate_ratio - 1.0) * 0.7 + (trend / 12.0) * 0.3

        return max(-1.0, min(1.0, score))

    def _detect_shift(
        self,
        recent_over_runs: list[int],
        target: int,
        team_runs: int,
        runs_required: int,
        rrr: float,
        team_wickets: int,
    ) -> tuple[bool, str, str]:
        """Detect if momentum is shifting."""
        if len(recent_over_runs) < 2:
            return False, "neutral", "Not enough data to detect momentum shift"

        last_over = recent_over_runs[-1]
        prev_overs_avg = sum(recent_over_runs[:-1]) / len(recent_over_runs[:-1])

        # Big over shift to batting
        shift_threshold = self.rules.momentum_shift_runs
        if last_over >= shift_threshold and prev_overs_avg < rrr:
            deficit = runs_required
            return True, "batting", (
                f"Momentum shifting to batting! {last_over} runs in last over "
                f"(prev avg: {prev_overs_avg:.1f}). {deficit} runs needed."
            )

        # Collapse shift to bowling
        if team_wickets >= 3 and last_over <= 4 and prev_overs_avg > 6:
            return True, "bowling", (
                f"Momentum shifting to bowling! Only {last_over} runs in last over "
                f"with {team_wickets} wickets down."
            )

        # Big target, no acceleration
        if target >= self.rules.high_target_threshold and rrr > 10:
            if last_over < rrr - 2:
                return True, "bowling", (
                    f"Big target ({target}) and required rate ({rrr:.1f}) climbing. "
                    f"Only {last_over} scored last over."
                )

        # Batting catching up on low target
        if target <= self.rules.low_target_threshold and rrr < 6:
            if last_over >= 8:
                return True, "batting", (
                    f"Low target ({target}) and batting team accelerating. "
                    f"{last_over} runs last over, RRR only {rrr:.1f}."
                )

        return False, "neutral", "No significant momentum shift detected"

    def _projected_score(self, team_runs: int, crr: float, balls_remaining: int) -> float:
        """Linear projection of final score based on current run rate."""
        return team_runs + (crr * balls_remaining / 6)

    def _par_score(self, team_balls: int, target: int, max_balls: int) -> float:
        """What the chasing team's score should be at this stage (linear par)."""
        if max_balls <= 0:
            return 0.0
        progress = team_balls / max_balls
        return target * progress

    def _chase_difficulty(
        self, target: int, runs_required: int, balls_remaining: int, wickets: int
    ) -> float:
        """
        Chase difficulty index from 0.0 (easy) to 1.0 (impossible).
        Considers target size relative to format, required rate, and wickets lost.
        """
        if runs_required <= 0:
            return 0.0
        if balls_remaining <= 0:
            return 1.0

        rrr = runs_required * 6 / balls_remaining
        wickets_remaining = max(10 - wickets, 0)

        # Normalized difficulty components
        rate_difficulty = min(rrr / 18.0, 1.0)  # 18 RPO = nearly impossible
        wicket_difficulty = 1.0 - (wickets_remaining / 10.0)
        target_difficulty = min(target / (self.rules.avg_first_innings_score * 1.5), 1.0)

        return min(1.0, (
            rate_difficulty * 0.45
            + wicket_difficulty * 0.35
            + target_difficulty * 0.20
        ))


class RequiredRunRateAnalyzer:
    """Provides run rate calculations and analysis."""

    @staticmethod
    def current_run_rate(runs: int, balls: int) -> float:
        return safe_divide(runs * 6, balls)

    @staticmethod
    def required_run_rate(runs_needed: int, balls_remaining: int) -> float:
        return safe_divide(runs_needed * 6, balls_remaining)

    @staticmethod
    def run_rate_gap(crr: float, rrr: float) -> float:
        """Positive = behind, negative = ahead."""
        return rrr - crr

    @staticmethod
    def run_rate_deviation(crr: float, rrr: float) -> float:
        """Normalized deviation: how far CRR is from RRR, scaled."""
        if rrr == 0:
            return 0.0
        return (crr - rrr) / max(rrr, 1.0)
