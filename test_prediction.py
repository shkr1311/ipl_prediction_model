"""Quick smoke test for the universal prediction engine."""
from predict_live import HybridPredictor
from chaseiq.schemas import LiveMatchState

predictor = HybridPredictor(fmt="T20")

# Test 1: Normal T20 match
state = LiveMatchState(
    match_id=None,
    batting_team="India",
    bowling_team="Australia",
    team_runs=85,
    team_wickets=3,
    team_balls=60,
    target_runs=180,
    format="T20",
    striker="Virat Kohli",
    bowler="Pat Cummins",
    recent_over_runs=[7, 14, 5],
    recent_ball_runs=[1, 4, 0, 2, 1, 6],
)
r = predictor.predict(state)
print(f"=== T20: India vs Australia ===")
print(f"Win%: {r['final_win_probability']*100:.1f}%")
print(f"Winner: {r['predicted_winner']}")
print(f"Confidence: {r['confidence']*100:.1f}%")
print(f"Momentum Score: {r['momentum']['score']:+.3f}")
print(f"Momentum Shifting: {r['momentum']['is_shifting']} ({r['momentum']['direction']})")
print(f"Chase Difficulty: {r['momentum']['chase_difficulty']:.3f}")
print(f"Projected Score: {r['momentum']['projected_score']:.0f}")
print(f"Par Score: {r['momentum']['par_score']:.0f}")
print(f"Striker Role: {r['player_context']['striker_role']}")
print(f"Bowler Type: {r['player_context']['bowler_type']}")
print()

# Test 2: Rain-affected T20
state2 = LiveMatchState(
    match_id=None,
    batting_team="England",
    bowling_team="South Africa",
    team_runs=50,
    team_wickets=2,
    team_balls=36,
    target_runs=150,
    format="T20",
    max_overs_override=12,
    target_override=100,
    recent_over_runs=[8, 12],
)
r2 = predictor.predict(state2)
print(f"=== Rain-Affected T20: England vs SA ===")
print(f"Revised Target: {state2.effective_target}, Revised Overs: {state2.max_overs_override}")
print(f"Win%: {r2['final_win_probability']*100:.1f}%")
print(f"Winner: {r2['predicted_winner']}")
print(f"Chase Difficulty: {r2['momentum']['chase_difficulty']:.3f}")
print()
print("All tests passed!")
