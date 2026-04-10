"""
Cricsheet Data Loader & Parser
Downloads, parses, and flattens Cricsheet JSON match data into
ball-by-ball DataFrames for model training.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from chaseiq.config import (
    CRICSHEET_DIR,
    CricketFormat,
    get_format_rules,
)
from chaseiq.utils import ensure_dir, get_logger

logger = get_logger(__name__)

DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ChaseIQ/2.0",
}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_cricsheet_data(fmt: CricketFormat, force: bool = False) -> Path:
    """Download Cricsheet JSON ZIP for a format and extract to data/cricsheet/<format>/."""
    rules = get_format_rules(fmt)
    target_dir = CRICSHEET_DIR / fmt.value.lower()

    if target_dir.exists() and any(target_dir.glob("*.json")) and not force:
        json_count = len(list(target_dir.glob("*.json")))
        logger.info("Cricsheet %s data already exists (%d files). Use force=True to re-download.", fmt.value, json_count)
        return target_dir

    ensure_dir(target_dir)
    url = rules.cricsheet_download_url
    logger.info("Downloading Cricsheet %s data from %s ...", fmt.value, url)

    response = requests.get(url, headers=DOWNLOAD_HEADERS, timeout=120, stream=True)
    response.raise_for_status()

    content = io.BytesIO(response.content)
    with zipfile.ZipFile(content) as zf:
        json_files = [f for f in zf.namelist() if f.endswith(".json")]
        logger.info("Extracting %d JSON files ...", len(json_files))
        for member in json_files:
            filename = Path(member).name
            with zf.open(member) as src, open(target_dir / filename, "wb") as dst:
                dst.write(src.read())

    logger.info("Cricsheet %s data ready at %s (%d files)", fmt.value, target_dir, len(json_files))
    return target_dir


# ---------------------------------------------------------------------------
# Parse single match
# ---------------------------------------------------------------------------

def parse_single_match(json_path: Path) -> list[dict[str, Any]]:
    """Parse one Cricsheet JSON match file into a list of ball-by-ball rows."""
    with open(json_path, "r", encoding="utf-8") as f:
        match_data = json.load(f)

    info = match_data.get("info", {})
    innings_list = match_data.get("innings", [])

    match_id = json_path.stem
    match_type = info.get("match_type", "")
    teams = info.get("teams", [])
    venue = info.get("venue", "")
    city = info.get("city", "")
    dates = info.get("dates", [])
    season = info.get("season", "")
    overs_limit = info.get("overs", None)
    gender = info.get("gender", "male")

    # Outcome
    outcome = info.get("outcome", {})
    winner = outcome.get("winner", "")
    result = outcome.get("result", "")
    method = outcome.get("method", "")

    # Players
    players_dict = info.get("players", {})

    rows: list[dict[str, Any]] = []

    for innings_idx, innings_obj in enumerate(innings_list, start=1):
        batting_team = innings_obj.get("team", "")
        bowling_team = _get_other_team(batting_team, teams)

        overs_data = innings_obj.get("overs", [])
        target_info = innings_obj.get("target", {})
        target_runs = target_info.get("runs", 0)
        target_overs = target_info.get("overs", overs_limit)

        # Cumulative state
        cum_runs = 0
        cum_wickets = 0
        cum_balls = 0

        for over_obj in overs_data:
            over_num = over_obj.get("over", 0)  # 0-indexed
            deliveries = over_obj.get("deliveries", [])

            for delivery in deliveries:
                batter = delivery.get("batter", "")
                bowler = delivery.get("bowler", "")
                non_striker = delivery.get("non_striker", "")
                runs = delivery.get("runs", {})
                runs_batter = runs.get("batter", 0)
                runs_extras = runs.get("extras", 0)
                runs_total = runs.get("total", 0)

                # Check for extras (wides/no-balls don't count as legal deliveries)
                extras = delivery.get("extras", {})
                is_wide = "wides" in extras
                is_noball = "noballs" in extras
                is_legal = not is_wide and not is_noball

                cum_runs += runs_total
                if is_legal:
                    cum_balls += 1

                # Wickets
                wickets = delivery.get("wickets", [])
                wicket_kind = ""
                wicket_player = ""
                if wickets:
                    cum_wickets += len(wickets)
                    wicket_kind = wickets[0].get("kind", "")
                    wicket_player = wickets[0].get("player_out", "")

                row = {
                    "match_id": match_id,
                    "match_type": match_type,
                    "innings": innings_idx,
                    "over": over_num,
                    "ball": cum_balls,
                    "batter": batter,
                    "bowler": bowler,
                    "non_striker": non_striker,
                    "runs_batter": runs_batter,
                    "runs_extras": runs_extras,
                    "runs_total": runs_total,
                    "is_legal": is_legal,
                    "is_wicket": len(wickets) > 0,
                    "wicket_kind": wicket_kind,
                    "wicket_player": wicket_player,
                    "cum_runs": cum_runs,
                    "cum_wickets": cum_wickets,
                    "cum_balls": cum_balls if is_legal else cum_balls,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue,
                    "city": city,
                    "season": season,
                    "date": dates[0] if dates else "",
                    "winner": winner,
                    "result": result,
                    "method": method,
                    "overs_limit": overs_limit,
                    "target_runs": target_runs,
                    "target_overs": target_overs,
                    "gender": gender,
                }
                rows.append(row)

    return rows


def _get_other_team(team: str, teams: list[str]) -> str:
    """Return the other team from a two-team list."""
    for t in teams:
        if t != team:
            return t
    return ""


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def build_ball_by_ball_dataset(
    fmt: CricketFormat,
    limit: int | None = None,
    force_download: bool = False
) -> pd.DataFrame:
    """
    Build a ball-by-ball DataFrame from Cricsheet data for a given format.
    Downloads data if not present. Caches as parquet for fast reloads.
    """
    cache_path = CRICSHEET_DIR / f"{fmt.value.lower()}_ball_by_ball.parquet"

    if cache_path.exists() and not force_download:
        logger.info("Loading cached dataset from %s", cache_path)
        return pd.read_parquet(cache_path)

    # Download if needed
    data_dir = download_cricsheet_data(fmt, force=force_download)

    # Parse all match files
    json_files = sorted(data_dir.glob("*.json"))
    if limit:
        json_files = json_files[:limit]

    logger.info("Parsing %d match files for %s ...", len(json_files), fmt.value)

    all_rows: list[dict[str, Any]] = []
    errors = 0
    for idx, json_path in enumerate(json_files):
        try:
            rows = parse_single_match(json_path)
            all_rows.extend(rows)
        except Exception as exc:
            errors += 1
            if errors <= 5:
                logger.warning("Failed to parse %s: %s", json_path.name, exc)

        if (idx + 1) % 500 == 0:
            logger.info("  Parsed %d / %d files ...", idx + 1, len(json_files))

    logger.info("Parsed %d files with %d errors. Total rows: %d", len(json_files), errors, len(all_rows))

    df = pd.DataFrame(all_rows)

    # Save cache
    ensure_dir(cache_path.parent)
    df.to_parquet(cache_path, index=False)
    logger.info("Cached dataset to %s", cache_path)

    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and parse Cricsheet data.")
    parser.add_argument("--format", type=str, default="T20", choices=["T20", "ODI", "Test"])
    parser.add_argument("--limit", type=int, default=None, help="Limit number of match files to parse")
    parser.add_argument("--force", action="store_true", help="Force re-download and re-parse")
    args = parser.parse_args()

    fmt = CricketFormat(args.format)
    df = build_ball_by_ball_dataset(fmt, limit=args.limit, force_download=args.force)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nSample rows:\n{df.head()}")
