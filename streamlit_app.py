"""
ChaseIQ: Universal Cricket Match Predictor
Streamlit dashboard with format selector, momentum panel, rain support,
player role analysis, and enhanced visualization.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from chaseiq.config import CricketFormat, get_format_rules
from chaseiq.schemas import LiveMatchState
from predict_live import HybridPredictor, ModelArtifactsMissingError


st.set_page_config(page_title="ChaseIQ", page_icon="🏏", layout="wide")


@st.cache_resource
def load_predictor(fmt: str) -> HybridPredictor:
    return HybridPredictor(fmt=fmt)


def main() -> None:
    st.title("🏏 ChaseIQ: Universal Cricket Match Predictor")
    st.caption("Second-innings chase win prediction for T20, ODI & Test with momentum analysis, player intelligence, and rain/DLS support.")

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Match Settings")

        # Format selector
        format_option = st.radio(
            "Match Format",
            ["T20", "ODI", "Test"],
            index=0,
            horizontal=True,
        )
        rules = get_format_rules(format_option)

        st.divider()

        # Rain/DLS toggle
        is_rain = st.toggle("🌧️ Rain-Affected Match", value=False)
        max_overs_override = None
        target_override = None
        if is_rain:
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                max_overs_override = st.number_input(
                    "Revised Overs",
                    min_value=1,
                    max_value=rules.max_overs or 90,
                    value=min(rules.max_overs or 20, 15) if format_option == "T20" else 30,
                )
            with col_r2:
                target_override = st.number_input(
                    "Revised Target (DLS)",
                    min_value=1,
                    max_value=500,
                    value=100 if format_option == "T20" else 200,
                )

        st.divider()
        st.header("📋 Match Inputs")

        batting_team = st.text_input("Batting Team", value="India")
        bowling_team = st.text_input("Bowling Team", value="Australia")
        venue = st.text_input("Venue (optional)", value="")

        max_overs = max_overs_override or rules.max_overs or 90
        max_balls = max_overs * 6
        default_target = rules.avg_first_innings_score

        col1, col2 = st.columns(2)
        with col1:
            team_runs = st.number_input("Runs", min_value=0, max_value=700, value=85)
            team_wickets = st.number_input("Wickets", min_value=0, max_value=10, value=3)
        with col2:
            overs_input = st.number_input(
                "Overs Completed",
                min_value=0.0,
                max_value=float(max_overs),
                value=10.0,
                step=0.1,
                format="%.1f",
            )
            target_runs = st.number_input("Target", min_value=1, max_value=700, value=default_target)

        # Convert overs to balls
        team_balls = _overs_to_balls(overs_input)

        st.divider()
        st.header("👤 Player Details")
        striker = st.text_input("Striker", value="Virat Kohli")
        non_striker = st.text_input("Non-Striker", value="Rohit Sharma")
        bowler = st.text_input("Current Bowler", value="Pat Cummins")

        st.divider()
        st.header("📊 Recent Performance")
        recent_ball_runs_text = st.text_input("Recent Ball Runs (comma-sep)", value="1,4,0,2,1,6")
        recent_over_runs_text = st.text_input("Recent Over Totals (comma-sep)", value="7,14,5")

    # --- Load predictor ---
    try:
        predictor = load_predictor(format_option)
    except ModelArtifactsMissingError as exc:
        _render_training_required(str(exc), format_option)
        return

    # --- Build state ---
    recent_ball_runs = _parse_int_list(recent_ball_runs_text)
    recent_over_runs = _parse_int_list(recent_over_runs_text)

    state = LiveMatchState(
        match_id=None,
        batting_team=batting_team,
        bowling_team=bowling_team,
        team_runs=int(team_runs),
        team_wickets=int(team_wickets),
        team_balls=int(team_balls),
        target_runs=int(target_runs),
        format=format_option,
        max_overs_override=max_overs_override,
        target_override=target_override,
        striker=striker or None,
        non_striker=non_striker or None,
        bowler=bowler or None,
        venue=venue or None,
        recent_ball_runs=recent_ball_runs,
        recent_over_runs=recent_over_runs,
    )

    prediction = predictor.predict(state)

    # --- Main Dashboard ---
    # Win probability cards
    st.subheader("🎯 Win Prediction" + (" 🌧️ (Rain-Adjusted)" if is_rain else ""))

    col_w1, col_w2, col_w3, col_w4 = st.columns(4)
    col_w1.metric(
        f"🏏 {batting_team}",
        f"{prediction['final_win_probability'] * 100:.1f}%",
        delta=f"{(prediction['final_win_probability'] - prediction['base_model_win_probability']) * 100:+.1f}% hybrid adj"
    )
    col_w2.metric(
        f"⚾ {bowling_team}",
        f"{prediction['bowling_team_win_probability'] * 100:.1f}%",
    )
    col_w3.metric("Confidence", f"{prediction['confidence'] * 100:.1f}%")
    col_w4.metric("🏆 Predicted Winner", prediction["predicted_winner"])

    # Match situation bar
    effective_target = target_override or target_runs
    runs_required = max(effective_target - team_runs, 0)

    balls_remaining = max_balls - team_balls
    overs_remaining = balls_remaining / 6

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    col_s1.metric("Runs Required", runs_required)
    col_s2.metric("Balls Remaining", balls_remaining)
    col_s3.metric("Current RR", f"{(team_runs * 6 / max(team_balls, 1)):.2f}")
    col_s4.metric("Required RR", f"{(runs_required * 6 / max(balls_remaining, 1)):.2f}")

    st.divider()

    # --- Momentum Panel ---
    momentum = prediction.get("momentum", {})

    st.subheader("📈 Momentum Analysis")
    col_m1, col_m2, col_m3 = st.columns(3)

    momentum_score = momentum.get("score", 0)
    if momentum_score > 0.3:
        momentum_emoji = "🟢"
        momentum_label = "Batting Dominant"
    elif momentum_score < -0.3:
        momentum_emoji = "🔴"
        momentum_label = "Bowling Dominant"
    else:
        momentum_emoji = "🟡"
        momentum_label = "Balanced"

    col_m1.metric(f"{momentum_emoji} Momentum", f"{momentum_score:+.2f}", delta=momentum_label)
    col_m2.metric("📊 Projected Score", f"{momentum.get('projected_score', 0):.0f}")
    col_m3.metric("📏 Par Score", f"{momentum.get('par_score', 0):.0f}")

    # Chase difficulty gauge
    chase_diff = momentum.get("chase_difficulty", 0)
    if chase_diff < 0.3:
        diff_label = "🟢 Easy Chase"
    elif chase_diff < 0.6:
        diff_label = "🟡 Moderate Chase"
    elif chase_diff < 0.8:
        diff_label = "🟠 Tough Chase"
    else:
        diff_label = "🔴 Very Difficult"

    st.progress(min(chase_diff, 1.0), text=f"Chase Difficulty: {diff_label} ({chase_diff:.1%})")

    # Momentum shift alert
    if momentum.get("is_shifting"):
        direction = momentum.get("direction", "neutral")
        if direction == "batting":
            st.success(f"⚡ {momentum.get('description', '')}")
        elif direction == "bowling":
            st.error(f"⚡ {momentum.get('description', '')}")

    st.divider()

    # --- Player Analysis ---
    player_ctx = prediction.get("player_context", {})

    st.subheader("👥 Player Analysis")
    col_p1, col_p2, col_p3 = st.columns(3)

    with col_p1:
        st.markdown(f"**🏏 Striker: {player_ctx.get('striker', 'N/A')}**")
        role = player_ctx.get("striker_role", "unknown")
        role_emoji = {"opener": "🔵", "top_order": "🟢", "middle_order": "🟡", "finisher": "🟠", "tail_ender": "🔴"}.get(role, "⚪")
        st.caption(f"{role_emoji} Role: {role.replace('_', ' ').title()}")
        threat = player_ctx.get("striker_threat", 0.5)
        st.progress(min(threat, 1.0), text=f"Threat: {threat:.1%}")

    with col_p2:
        st.markdown(f"**🏏 Non-Striker: {player_ctx.get('non_striker', 'N/A')}**")
        support = player_ctx.get("non_striker_support", 0.5)
        st.progress(min(support, 1.0), text=f"Support: {support:.1%}")

    with col_p3:
        st.markdown(f"**⚾ Bowler: {player_ctx.get('bowler', 'N/A')}**")
        btype = player_ctx.get("bowler_type", "unknown")
        btype_emoji = {"pace": "💨", "spin": "🌀", "medium": "🎯", "all_rounder": "⭐"}.get(btype, "⚪")
        st.caption(f"{btype_emoji} Type: {btype.replace('_', ' ').title()}")
        bthreat = player_ctx.get("current_bowler_threat", 0.5)
        st.progress(min(bthreat, 1.0), text=f"Bowling Threat: {bthreat:.1%}")

    st.divider()

    # --- Context Indicators ---
    st.subheader("📊 Context Indicators")

    crr = team_runs * 6 / max(team_balls, 1)
    rrr = runs_required * 6 / max(balls_remaining, 1)

    dashboard = pd.DataFrame({
        "Metric": [
            "Base Model Win Probability",
            "Final Win Probability (Hybrid)",
            "Pressure Index",
            "Chase Difficulty Index",
            "Current Run Rate",
            "Required Run Rate",
            "Run Rate Gap",
            "Momentum Score",
            "Striker Threat",
            "Bowler Threat",
            "Team Strength Diff",
        ],
        "Value": [
            f"{prediction['base_model_win_probability']:.4f}",
            f"{prediction['final_win_probability']:.4f}",
            f"{rrr * (1 + (1 - (10 - team_wickets) / 10)):.2f}",
            f"{chase_diff:.4f}",
            f"{crr:.2f}",
            f"{rrr:.2f}",
            f"{rrr - crr:+.2f}",
            f"{momentum_score:+.3f}",
            f"{player_ctx.get('striker_threat', 0.5):.4f}",
            f"{player_ctx.get('current_bowler_threat', 0.5):.4f}",
            f"{prediction['team_strength_features'].get('strength_diff_normalized', 0):.4f}",
        ],
    })
    st.dataframe(dashboard, use_container_width=True, hide_index=True)

    # --- Raw data expander ---
    with st.expander("🔧 Raw Prediction Data"):
        st.json({
            "team_strength_features": prediction["team_strength_features"],
            "player_features": prediction["player_features"],
            "player_context": prediction["player_context"],
            "momentum": prediction["momentum"],
        })

    # --- Format info ---
    with st.expander(f"ℹ️ {format_option} Format Rules"):
        st.markdown(f"""
        | Setting | Value |
        |---------|-------|
        | Max Overs | {rules.max_overs or 'Unlimited'} |
        | Powerplay | {rules.powerplay_end_balls // 6 if rules.powerplay_end_balls else 'N/A'} overs |
        | Death Start | {rules.death_start_balls // 6 if rules.death_start_balls else 'N/A'} overs |
        | Avg 1st Innings | {rules.avg_first_innings_score} |
        | Big Target Threshold | {rules.high_target_threshold}+ |
        | Momentum Shift Trigger | {rules.momentum_shift_runs}+ runs/over |
        """)


def _render_training_required(error_message: str, fmt: str) -> None:
    st.error("⚠️ Trained model artifacts are missing for this format.")
    st.code(f"python train_model.py --format {fmt}")
    st.write(error_message)
    st.info(
        f"Run the training command once from the project root. "
        f"For Cricsheet data, it will auto-download ~50MB of match data. "
        f"You can also train with legacy IPL data: `python train_model.py --format legacy`"
    )


def _overs_to_balls(overs: float) -> int:
    """Convert overs (e.g., 10.3) to balls (e.g., 63)."""
    whole = int(overs)
    partial = round((overs - whole) * 10)
    if partial > 5:
        partial = 5  # Max 5 legal balls in a partial over
    return whole * 6 + partial


def _parse_int_list(text: str) -> list[int]:
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item))
        except ValueError:
            continue
    return values


if __name__ == "__main__":
    main()
