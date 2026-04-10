from __future__ import annotations

import pandas as pd
import streamlit as st

from chaseiq.schemas import LiveMatchState
from predict_live import HybridPredictor, ModelArtifactsMissingError


st.set_page_config(page_title="ChaseIQ", page_icon="🏏", layout="wide")


@st.cache_resource
def load_predictor() -> HybridPredictor:
    return HybridPredictor()


def main() -> None:
    st.title("ChaseIQ: Hybrid IPL Live Win Predictor")
    st.caption("Second-innings chase win prediction with model probability, team strength, and player context.")

    with st.sidebar:
        st.header("Live Match Inputs")
        batting_team = st.text_input("Batting Team", value="CSK")
        bowling_team = st.text_input("Bowling Team", value="MI")
        team_runs = st.number_input("Runs", min_value=0, max_value=300, value=85)
        team_wickets = st.number_input("Wickets", min_value=0, max_value=10, value=3)
        team_balls = st.number_input("Balls Completed", min_value=0, max_value=120, value=60)
        target_runs = st.number_input("Target", min_value=1, max_value=300, value=180)
        striker = st.text_input("Striker", value="Ruturaj Gaikwad")
        non_striker = st.text_input("Non-Striker", value="Shivam Dube")
        bowler = st.text_input("Current Bowler", value="Jasprit Bumrah")
        recent_ball_runs_text = st.text_input("Recent Ball Runs", value="1,4,0,2,1,6")
        recent_over_runs_text = st.text_input("Recent Over Totals", value="7,14")

    try:
        predictor = load_predictor()
    except ModelArtifactsMissingError as exc:
        render_training_required(str(exc))
        return

    recent_ball_runs = parse_int_list(recent_ball_runs_text)
    recent_over_runs = parse_int_list(recent_over_runs_text)

    state = LiveMatchState(
        match_id=None,
        batting_team=batting_team,
        bowling_team=bowling_team,
        team_runs=int(team_runs),
        team_wickets=int(team_wickets),
        team_balls=int(team_balls),
        target_runs=int(target_runs),
        striker=striker or None,
        non_striker=non_striker or None,
        bowler=bowler or None,
        recent_ball_runs=recent_ball_runs,
        recent_over_runs=recent_over_runs,
    )

    prediction = predictor.predict(state)

    col1, col2, col3 = st.columns(3)
    col1.metric(f"{batting_team} Win %", f"{prediction['final_win_probability'] * 100:.1f}%")
    col2.metric(f"{bowling_team} Win %", f"{prediction['bowling_team_win_probability'] * 100:.1f}%")
    col3.metric("Confidence", f"{prediction['confidence'] * 100:.1f}%")

    st.subheader("Predicted Winner")
    st.write(prediction["predicted_winner"])

    dashboard = pd.DataFrame(
        {
            "Metric": [
                "Base Model Win Probability",
                "Pressure Index Proxy",
                "Striker Threat",
                "Bowler Threat",
                "Team Strength Difference",
            ],
            "Value": [
                round(prediction["base_model_win_probability"], 4),
                round((target_runs - team_runs) / max(120 - team_balls, 1), 4),
                round(prediction["player_features"]["striker_threat"], 4),
                round(prediction["player_features"]["current_bowler_threat"], 4),
                round(prediction["team_strength_features"]["strength_diff_normalized"], 4),
            ],
        }
    )
    st.subheader("Context Indicators")
    st.dataframe(dashboard, use_container_width=True)

    st.subheader("Hybrid Inputs")
    st.json(
        {
            "team_strength_features": prediction["team_strength_features"],
            "player_features": prediction["player_features"],
            "player_context": prediction["player_context"],
        }
    )


def render_training_required(error_message: str) -> None:
    st.error("Trained model artifacts are missing, so live prediction is not available yet.")
    st.code("python train_model.py")
    st.write(error_message)
    st.info(
        "Run the training command once from the project root. That will create the files inside "
        "`artifacts/models/`, and then the Streamlit app will load normally."
    )


def parse_int_list(text: str) -> list[int]:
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
