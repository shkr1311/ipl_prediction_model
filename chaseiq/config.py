from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CRICSHEET_DIR = DATA_DIR / "cricsheet"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
CACHE_DIR = ARTIFACTS_DIR / "cache"

# Legacy paths (kept for backward compatibility)
LEGACY_IPL_DATA_PATH = ROOT_DIR / "IPL.csv"
LEGACY_AUCTION_DATA_PATH = ROOT_DIR / "IPL_Mini_Auction_2026.csv"

DEFAULT_MODEL_NAME = "xgboost"
RANDOM_STATE = 42


class CricketFormat(str, Enum):
    """Supported cricket match formats."""
    T20 = "T20"
    ODI = "ODI"
    TEST = "Test"


@dataclass(frozen=True)
class FormatRules:
    """Format-specific constants and rules for cricket match prediction."""
    format: CricketFormat
    max_overs: int | None          # None for Test (unlimited)
    max_balls: int | None          # None for Test
    powerplay_end_balls: int       # End of powerplay phase (in balls)
    middle_end_balls: int          # End of middle phase (in balls)
    death_start_balls: int         # Start of death phase (in balls)
    avg_first_innings_score: int   # Average first innings score for the format
    high_target_threshold: int     # What counts as a "big" target
    low_target_threshold: int      # What counts as a "small" target
    momentum_shift_runs: int       # Runs in an over to trigger momentum shift analysis
    chase_innings: int             # Which innings is the chase (2 for limited overs, 4 for Test)
    cricsheet_download_url: str    # URL to download Cricsheet data
    cricsheet_match_types: list[str]  # Cricsheet match_type values to filter


FORMAT_RULES: dict[CricketFormat, FormatRules] = {
    CricketFormat.T20: FormatRules(
        format=CricketFormat.T20,
        max_overs=20,
        max_balls=120,
        powerplay_end_balls=36,    # 6 overs
        middle_end_balls=90,       # 15 overs
        death_start_balls=96,      # 16 overs
        avg_first_innings_score=160,
        high_target_threshold=190,
        low_target_threshold=130,
        momentum_shift_runs=10,
        chase_innings=2,
        cricsheet_download_url="https://cricsheet.org/downloads/t20s_male_json.zip",
        cricsheet_match_types=["T20"],
    ),
    CricketFormat.ODI: FormatRules(
        format=CricketFormat.ODI,
        max_overs=50,
        max_balls=300,
        powerplay_end_balls=60,    # 10 overs
        middle_end_balls=240,      # 40 overs
        death_start_balls=246,     # 41 overs
        avg_first_innings_score=280,
        high_target_threshold=320,
        low_target_threshold=220,
        momentum_shift_runs=12,
        chase_innings=2,
        cricsheet_download_url="https://cricsheet.org/downloads/odis_male_json.zip",
        cricsheet_match_types=["ODI"],
    ),
    CricketFormat.TEST: FormatRules(
        format=CricketFormat.TEST,
        max_overs=None,
        max_balls=None,
        powerplay_end_balls=0,     # No powerplay in Tests
        middle_end_balls=0,        # No middle/death phases in Tests
        death_start_balls=0,
        avg_first_innings_score=350,
        high_target_threshold=350,
        low_target_threshold=150,
        momentum_shift_runs=8,
        chase_innings=4,
        cricsheet_download_url="https://cricsheet.org/downloads/tests_male_json.zip",
        cricsheet_match_types=["Test"],
    ),
}


def get_format_rules(fmt: CricketFormat | str) -> FormatRules:
    """Get format-specific rules. Accepts enum or string like 'T20', 'ODI', 'Test'."""
    if isinstance(fmt, str):
        fmt = CricketFormat(fmt)
    return FORMAT_RULES[fmt]


def get_max_balls(fmt: CricketFormat | str, overs_override: int | None = None) -> int:
    """Get max balls for a format, optionally with a reduced-overs override (rain)."""
    if overs_override is not None:
        return overs_override * 6
    rules = get_format_rules(fmt)
    if rules.max_balls is None:
        # For Tests, use a large default (5 days × ~90 overs/day)
        return 450 * 6
    return rules.max_balls


def get_model_dir(fmt: CricketFormat | str) -> Path:
    """Get the model directory for a specific format."""
    if isinstance(fmt, str):
        fmt = CricketFormat(fmt)
    return MODELS_DIR / fmt.value.lower()
