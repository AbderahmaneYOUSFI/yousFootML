"""Cleaning and preparation of results.csv (step 2).

Pipeline: load -> drop unplayed matches -> drop exact duplicates -> fix types
-> add targets (result, total_goals, goal_diff) -> flag score outliers -> sort chronologically.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.download_data import PROJECT_ROOT, RAW_DIR

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_RESULTS_PATH = PROCESSED_DIR / "results_clean.csv"
SCORE_COLUMNS = ["home_score", "away_score"]
TEXT_COLUMNS = ["home_team", "away_team", "tournament", "city", "country"]
_BOOL_MAP = {"true": True, "false": False}


def load_raw_results(path: Path = RAW_DIR / "results.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with datetime dates, boolean `neutral`, integer scores and stripped text."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    if df["neutral"].dtype != bool:
        neutral = df["neutral"].astype(str).str.strip().str.lower().map(_BOOL_MAP)
        if neutral.isna().any():
            bad = df.loc[neutral.isna(), "neutral"].unique().tolist()
            raise ValueError(f"Unexpected values in 'neutral': {bad}")
        df["neutral"] = neutral.astype(bool)
    df[SCORE_COLUMNS] = df[SCORE_COLUMNS].astype(int)
    for column in TEXT_COLUMNS:
        df[column] = df[column].astype(str).str.strip()
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add `result` (H/D/A), `total_goals` and `goal_diff` (home - away)."""
    df = df.copy()
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["result"] = "D"
    df.loc[df["goal_diff"] > 0, "result"] = "H"
    df.loc[df["goal_diff"] < 0, "result"] = "A"
    return df


def flag_score_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Flag matches whose total goals lie above Q3 + k * IQR (Tukey's rule).

    Outliers are flagged, not removed: they are real matches (e.g. Australia 31-0 American Samoa).
    """
    df = df.copy()
    q1, q3 = df["total_goals"].quantile([0.25, 0.75])
    df["score_outlier"] = df["total_goals"] > q3 + k * (q3 - q1)
    return df


def clean_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Full step-2 cleaning. Does not modify ``raw``."""
    df = raw.dropna(subset=SCORE_COLUMNS)  # scheduled matches have no score yet
    df = df.drop_duplicates()
    df = fix_types(df)
    df = add_targets(df)
    df = flag_score_outliers(df)
    df["year"] = df["date"].dt.year.astype("int64")
    # stable sort keeps the original order of matches played on the same day
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def load_clean_results(path: Path = CLEAN_RESULTS_PATH) -> pd.DataFrame:
    """Load the processed CSV with proper types (used by later steps)."""
    return pd.read_csv(path, parse_dates=["date"])


def save_clean_results(df: pd.DataFrame, path: Path = CLEAN_RESULTS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return path
