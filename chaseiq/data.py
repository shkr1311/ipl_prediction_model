from __future__ import annotations

from pathlib import Path

import pandas as pd

from chaseiq.config import AUCTION_DATA_PATH, IPL_DATA_PATH


def load_ipl_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or IPL_DATA_PATH
    return pd.read_csv(data_path, low_memory=False)


def load_auction_data(path: Path | None = None) -> pd.DataFrame:
    data_path = path or AUCTION_DATA_PATH
    return pd.read_csv(data_path)
