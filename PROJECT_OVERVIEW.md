# ChaseIQ Architecture

## Final Architecture

ChaseIQ uses a hybrid two-layer prediction design.

1. Historical base model layer
   - Trains only on second-innings chase states from `IPL.csv`.
   - Uses progression-safe fields like `team_runs`, `team_balls`, and `team_wicket`.
   - Learns the chase win probability from live scoreboard states.

2. 2026 inference enhancement layer
   - Uses `IPL_Mini_Auction_2026.csv` only at prediction time.
   - Produces team strength, batting strength, bowling strength, all-rounder strength, top-5 player value, and normalized strength difference.
   - Avoids leakage by not joining 2026 auction data into historical training rows.

3. Player intelligence layer
   - Builds striker threat, non-striker support, and current bowler threat.
   - Works with template JSON endpoints first and fallback heuristics if no live provider is configured.

4. Live ingestion layer
   - JSON/XHR-first scraper design.
   - HTML fallback with reusable CSS selector template.

5. Hybrid fusion layer
   - Starts from base-model probability.
   - Applies team and player adjustments in logit space.
   - Returns a calibrated final probability, winner, and confidence.

## Feature Strategy

### Core chase-state features
- `team_runs`
- `team_wickets`
- `team_balls`
- `target_runs`
- `runs_required`
- `balls_remaining`
- `wickets_remaining`
- `current_run_rate`
- `required_run_rate`
- `required_run_rate_gap`

### Context features
- `phase_powerplay`
- `phase_middle`
- `phase_death`
- `pressure_index`
- `momentum_last_6`
- `momentum_last_12`
- `momentum_last_2_overs`
- `batting_team`
- `bowling_team`
- `venue`

### 2026 enhancement features
- `batting_team_strength`
- `bowling_team_strength`
- `batting_strength`
- `bowling_strength`
- `all_rounder_strength`
- `top5_value`
- `strength_diff_normalized`

### Player intelligence features
- `striker_threat`
- `non_striker_support`
- `current_bowler_threat`
- `batting_pressure_buffer`

## Correct Modeling Logic

1. Clean historical ball-by-ball data.
2. Keep only legal T20 second-innings chase records.
3. Remove duplicate, invalid, DLS, and no-result states.
4. Build chase-state features using `team_balls`, `team_runs`, and `team_wicket`.
5. Split train/test by `match_id` so one match does not leak across splits.
6. Train Logistic Regression as the baseline.
7. Train XGBoost as the stronger advanced model.
8. Compare `accuracy`, `roc_auc`, `log_loss`, and `brier_score`.
9. Save every model plus the best model metadata.
10. At live inference time, enrich the base probability with 2026 team and player adjustments only.

## MVP vs Advanced

### MVP
- Historical cleaning pipeline
- Second-innings feature builder
- Logistic Regression baseline
- XGBoost advanced model
- Saved model artifacts
- Manual live predictor
- Streamlit dashboard

### Advanced
- Team strength engine from auction data
- Player intelligence layer
- JSON-first live scraper template
- HTML selector fallback template
- Hybrid probability adjustment engine

## Scraper Template Notes

Use `configs/live_scraper_template.json` as the starting point.

Selector replacement workflow:
1. Open the live match page in Chrome or Edge.
2. Press `F12` and go to `Network`.
3. Filter with `fetch` or `xhr`.
4. Reload the page.
5. Prefer the endpoint returning innings score, batters, bowler, and target as JSON.
6. If no JSON is available, inspect the visible scoreboard element and copy CSS selectors into the template.
7. Update `live_scraper.py` only where the provider JSON structure differs from `_parse_json_payload`.

## Assumptions
- `runs_target` in `IPL.csv` is the chase target for second innings.
- `match_won_by` identifies the match-winning team.
- `team_balls` already reflects valid progress better than raw `over` and `ball`.
- Auction price is used as a practical proxy for 2026 squad strength, not as a perfect talent measure.
- Default player threat values are used until real player-stat endpoints are configured.

## Limitations
- The live scrapers are templates because score-provider endpoints and selectors change frequently.
- Player context defaults are heuristic until you plug in a real provider.
- Auction-derived strength is a portfolio-friendly enhancement, not a causal truth.
- The hybrid adjustment weights are manually designed and should be tuned on held-out 2026-like validation data when available.
