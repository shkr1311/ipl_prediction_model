from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
CACHE_DIR = ARTIFACTS_DIR / "cache"

IPL_DATA_PATH = DATA_DIR / "IPL.csv"
AUCTION_DATA_PATH = DATA_DIR / "IPL_Mini_Auction_2026.csv"

DEFAULT_MODEL_NAME = "xgboost"
RANDOM_STATE = 42
T20_MAX_BALLS = 120
