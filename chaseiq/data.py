from __future__ import annotations

from pathlib import Path

import pandas as pd

from chaseiq.config import (
    CRICSHEET_DIR,
    CricketFormat,
    LEGACY_AUCTION_DATA_PATH,
    LEGACY_IPL_DATA_PATH,
)


def load_match_data(fmt: CricketFormat, force_rebuild: bool = False) -> pd.DataFrame:
    """
    Load ball-by-ball match data for a given format.
    Uses cached parquet if available, otherwise triggers Cricsheet download + parse.
    """
    cache_path = CRICSHEET_DIR / f"{fmt.value.lower()}_ball_by_ball.parquet"

    if cache_path.exists() and not force_rebuild:
        return pd.read_parquet(cache_path)

    # Import here to avoid circular dependency
    from cricsheet_loader import build_ball_by_ball_dataset
    return build_ball_by_ball_dataset(fmt, force_download=force_rebuild)


def load_cached_dataset(fmt: CricketFormat) -> pd.DataFrame | None:
    """Load cached parquet dataset if it exists, otherwise return None."""
    cache_path = CRICSHEET_DIR / f"{fmt.value.lower()}_ball_by_ball.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    return None


# Legacy loaders (kept for backward compatibility)
def load_ipl_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or LEGACY_IPL_DATA_PATH
    return pd.read_csv(data_path, low_memory=False)


def load_auction_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or LEGACY_AUCTION_DATA_PATH
    return pd.read_csv(data_path)
