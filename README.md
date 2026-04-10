# 🏏 ChaseIQ — Universal Cricket Match Prediction Engine

> Real-time win probability prediction for **T20, ODI & Test** cricket using XGBoost, Logistic Regression, and a Hybrid Intelligence Layer with momentum analysis, player role classification, and team strength profiling.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML%20Model-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## 🎯 What It Does

ChaseIQ predicts the **probability of the chasing team winning** any cricket match in real-time. Enter the current match state — score, wickets, overs, players — and get:

- ✅ **Win probability** for both teams (0–100%)
- 📈 **Momentum analysis** — is the match shifting towards batting or bowling?
- 👤 **Player role intelligence** — auto-classifies batsmen & bowlers from historical data
- 🌧️ **Rain/DLS support** — manual overs & target overrides
- 🏟️ **Format-aware** — separate models and rules for T20, ODI, and Test

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    5-LAYER PREDICTION ENGINE                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Layer 1: DATA INGESTION                                        │
│  └─ Cricsheet.org ball-by-ball JSON (21,000+ matches)           │
│                                                                 │
│  Layer 2: FEATURE ENGINEERING                                   │
│  └─ 27 numeric + 3 categorical features (format-aware)          │
│                                                                 │
│  Layer 3: BASE MODEL                                            │
│  └─ XGBoost (primary) + Logistic Regression (baseline)          │
│                                                                 │
│  Layer 4: HYBRID ENRICHMENT                                     │
│  └─ Team Strength + Player Roles + Momentum (logit-space)       │
│                                                                 │
│  Layer 5: OUTPUT                                                │
│  └─ Win %, Confidence, Momentum Score, Chase Difficulty          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/shkr1311/ipl_prediction_model.git
cd ipl_prediction_model
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Train T20 model (auto-downloads ~60MB from Cricsheet.org)
python train_model.py --format T20

# Train ODI model
python train_model.py --format ODI

# Train Test match model
python train_model.py --format Test

# Train with legacy IPL.csv data
python train_model.py --format legacy
```

### 3. Launch Dashboard

```bash
python -m streamlit run streamlit_app.py
```

### 4. CLI Prediction

```bash
python predict_live.py \
  --format T20 \
  --batting-team India \
  --bowling-team Australia \
  --team-runs 85 --team-wickets 3 --team-balls 60 \
  --target-runs 180 \
  --striker "Virat Kohli" \
  --bowler "Pat Cummins"
```

---

## 📊 Dashboard Preview

```
┌──────────┬──────────────────────────────────────────────────────┐
│ SIDEBAR  │  🎯 Win Prediction                                  │
│          │  ┌──────┬──────┬──────┬──────────────┐              │
│ Format:  │  │Bat%  │Bowl% │Conf  │Winner        │              │
│ [T20]    │  │59.9% │40.1% │19.8% │India         │              │
│ [ODI]    │  └──────┴──────┴──────┴──────────────┘              │
│ [Test]   │                                                      │
│          │  📈 Momentum Analysis                                │
│ 🌧️ Rain │  ┌──────────┬──────────┬──────────┐                 │
│          │  │Score:+0.3│Proj: 170 │Par: 90   │                 │
│ Teams    │  └──────────┴──────────┴──────────┘                 │
│ Score    │  Chase Difficulty: ████████░░ 49.3%                  │
│ Players  │                                                      │
│ Recent   │  👥 Player Analysis                                  │
│ Overs    │  Striker: V Kohli (🟢 Top Order, Threat 65%)        │
│          │  Bowler: P Cummins (💨 Pace, Threat 70%)            │
└──────────┴──────────────────────────────────────────────────────┘
```

**Key Controls:**
| Input | What It Does |
|-------|-------------|
| Format radio (T20/ODI/Test) | Switches all phase thresholds, defaults, max overs |
| 🌧️ Rain toggle | Opens revised overs & target inputs for DLS |
| Overs (e.g., 10.3) | Converts to 63 balls automatically |
| Player names | Looked up against Cricsheet historical data |
| Recent over runs | Feeds momentum shift detection engine |

---

## 🧠 How It Works

### Data Source

We use **[Cricsheet.org](https://cricsheet.org/)** — the largest free, structured cricket dataset with ball-by-ball JSON data for 21,000+ matches.

| Format | Matches | Auto-Download |
|--------|---------|---------------|
| T20 | 5,000+ | ~60 MB ZIP |
| ODI | 4,500+ | ~40 MB ZIP |
| Test | 2,500+ | ~30 MB ZIP |

Data downloads automatically on first training run. No API key needed. Cached as parquet for fast reloads.

### 30 Prediction Features

| Category | Count | Examples |
|----------|-------|---------|
| **Core chase-state** | 10 | runs_required, balls_remaining, current/required run rate |
| **Phase (format-aware)** | 3 | powerplay, middle, death — different thresholds for T20 vs ODI |
| **Momentum** | 5 | momentum_score (-1 to +1), momentum_shift_flag, last 6/12 ball runs |
| **Pressure & difficulty** | 5 | pressure_index, chase_difficulty (0–1), run_rate_deviation |
| **Depth** | 1 | runs_per_wicket — batting depth indicator |
| **Categorical** | 3 | batting_team, bowling_team, venue (one-hot encoded) |
| **Team strength** | 7 | win_rate, recent_form, head_to_head (applied in hybrid layer) |
| **Player context** | 4 | striker_threat, bowler_threat (applied in hybrid layer) |

### ML Algorithms

| Algorithm | Role | Key Metrics (Legacy T20) |
|-----------|------|-------------------------|
| **XGBoost** | Primary model | **83.9% ROC-AUC**, 75.9% accuracy |
| **Logistic Regression** | Baseline model | 83.7% ROC-AUC, 75.8% accuracy |

**XGBoost hyperparameters are tuned per format:**

| Parameter | T20 | ODI | Test |
|-----------|-----|-----|------|
| n_estimators | 350 | 400 | 300 |
| max_depth | 5 | 6 | 7 |
| learning_rate | 0.05 | 0.04 | 0.03 |

**Train/test split**: `GroupShuffleSplit` by `match_id` (80/20) — no data leakage between balls of the same match.

### Hybrid Fusion (What Makes It Special)

The base ML model gives a probability. The hybrid layer enriches it in **logit space**:

```
Base Probability (55%) → logit(0.55) = 0.20
  + Team Adjustment      (+0.08) — strength diff, H2H, recent form
  + Player Adjustment    (+0.05) — striker/bowler role-based threat
  + Momentum Adjustment  (-0.03) — recent over scoring patterns
  + Innings Finish Boost (+0.10) — close finish detection
= sigmoid(0.40)        = 59.9% Final Probability
```

---

## 👤 Player Role Intelligence

Players are **auto-classified** from their Cricsheet historical data:

### Batting Roles
| Role | How It's Classified | Phase Boost |
|------|-------------------|-------------|
| 🔵 **Opener** | Usually bats position 1–2 | +15% in powerplay |
| 🟢 **Top Order** | Bats 3–4, anchors innings | Neutral |
| 🟡 **Middle Order** | Bats 5–6, stabilizes | Neutral |
| 🟠 **Finisher** | Bats 5–7 with SR ≥ 130+ | +25% in death overs |
| 🔴 **Tail Ender** | Bats 8–11 | -40% in death overs |

### Bowling Types
| Type | Classification Criteria |
|------|----------------------|
| 💨 **Pace** | Economy < 7, Strike Rate < 20 |
| 🌀 **Spin** | Economy < 7, Strike Rate ≥ 20 |
| 🎯 **Medium** | Economy 7–9 |
| ⭐ **All-Rounder** | Good batting avg + 10+ wickets |

---

## 📈 Momentum Engine

Real-time momentum detection with format-specific rules:

```
Momentum Score = (avg_recent_over_runs / RRR - 1.0) × 0.7 + (run_trend / 12) × 0.3
```

| Shift Event | T20 Trigger | Direction |
|-------------|-------------|-----------|
| Big over scoring burst | ≥ 10 runs/over when behind RRR | → Batting ⬆️ |
| Batting collapse | 3+ wickets, ≤ 4 runs last over | → Bowling ⬆️ |
| High target pressure | Target ≥ 190, RRR > 10 | → Bowling ⬆️ |
| Low target cruising | Target ≤ 130, RRR < 6 | → Batting ⬆️ |

### Chase Difficulty Index (0–1)

```
Difficulty = 0.45 × min(RRR/18, 1) + 0.35 × (1 - wickets_left/10) + 0.20 × min(target/par, 1)
```

---

## 🏋️ Team Strength Engine

Performance-based (replaces auction price proxies):

```
Strength = 0.35 × WinRate + 0.25 × RecentForm + 0.20 × AvgBatScore + 0.20 × AvgWicketsTaken
```

Plus **head-to-head** analysis: `(wins_A - wins_B) / total_meetings` → -1.0 to +1.0

---

## 🌧️ Rain / DLS Support

Toggle "Rain-Affected Match" to enter:
- **Revised max overs** (e.g., 12 instead of 20)
- **Revised target** (DLS par score)

All features automatically recalculate against the reduced match.

---

## 📁 Project Structure

```
ipl_prediction_model/
├── chaseiq/                      # Core package
│   ├── config.py                 # CricketFormat enum, FormatRules
│   ├── schemas.py                # LiveMatchState dataclass
│   ├── data.py                   # Multi-format data loading
│   ├── modeling.py               # ML pipelines
│   └── utils.py                  # Logger, I/O helpers
│
├── cricsheet_loader.py           # Cricsheet download & JSON parser
├── momentum_engine.py            # Momentum analysis & shift detection
├── player_role_analyzer.py       # Player classification engine
├── feature_engineering.py        # 30 features, format-aware
├── team_strength.py              # Performance-based strength engine
├── player_stats_scraper.py       # Player context builder
├── train_model.py                # Multi-format training CLI
├── predict_live.py               # Hybrid prediction engine
├── streamlit_app.py              # Streamlit dashboard
├── live_scraper.py               # Live score scraper template
│
├── artifacts/models/             # Trained model files
├── data/cricsheet/               # Downloaded match data (gitignored)
├── requirements.txt              # Dependencies
└── PROJECT_OVERVIEW.md           # Detailed technical docs
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Models | XGBoost, scikit-learn (Logistic Regression) |
| Data Processing | pandas, numpy, pyarrow |
| Dashboard | Streamlit |
| Data Source | Cricsheet.org (free, structured JSON) |
| HTTP | requests, BeautifulSoup (scraper fallback) |

---

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| ROC-AUC | **83.9%** |
| Accuracy | 75.9% |
| Log Loss | 0.518 |
| Brier Score | 0.169 |
| Training Data | 131,957 ball states from 4,000+ matches |
| Split Method | GroupShuffleSplit by match_id (no leakage) |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ for cricket fans who love data
</p>
