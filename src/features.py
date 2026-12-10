"""Leak-free feature engineering (step 4).

Every feature of a match is computed **only from matches played on earlier dates**:
- rolling form: per team, values are shifted by one match before any rolling window, and matches
  played by the same team on the same day are given the state of the start of that day;
- Elo ratings: the pre-match rating of every match of a given day is read before any match of that
  day updates the ratings.
Final scores of the match itself are never used as features.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analysis import to_team_long

WINDOWS = (5, 10)
TRAIN_START = "2000-01-01"
TEST_START = "2024-01-01"

# --- competitions ------------------------------------------------------------------------------

CONTINENTAL_FINALS = {
    "UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup", "Gold Cup",
    "CONCACAF Championship", "Oceania Nations Cup", "Confederations Cup",
}
TOURNAMENT_CATEGORIES = ["friendly", "qualification", "nations_league", "continental", "world_cup", "other"]


def tournament_category(name: str) -> str:
    """Group the ~230 competitions into a few categories of comparable stakes."""
    if name == "Friendly":
        return "friendly"
    if "qualification" in name.lower():
        return "qualification"
    if name == "FIFA World Cup":
        return "world_cup"
    if "Nations League" in name:
        return "nations_league"
    if name in CONTINENTAL_FINALS:
        return "continental"
    return "other"


# --- Elo ratings -------------------------------------------------------------------------------

ELO_INITIAL = 1500.0
ELO_HOME_ADVANTAGE = 100.0
# K factor by stake, inspired by the World Football Elo Ratings (eloratings.net)
ELO_K = {"world_cup": 60, "continental": 50, "qualification": 40, "nations_league": 40,
         "other": 30, "friendly": 20}


@dataclass
class EloResult:
    pre_match: pd.DataFrame  # home_elo, away_elo before each match (same index as the input)
    ratings: dict[str, float]  # ratings after the last match


def _goal_margin_multiplier(goal_diff: int) -> float:
    goal_diff = abs(goal_diff)
    if goal_diff <= 1:
        return 1.0
    if goal_diff == 2:
        return 1.5
    return (11 + goal_diff) / 8


def compute_elo(matches: pd.DataFrame) -> EloResult:
    """Sequential Elo ratings, processed day by day (matches of the same day do not see each other)."""
    df = matches.reset_index(drop=True)
    home, away = df["home_team"].to_numpy(), df["away_team"].to_numpy()
    home_score, away_score = df["home_score"].to_numpy(), df["away_score"].to_numpy()
    neutral = df["neutral"].to_numpy()
    k_factor = df["tournament"].map(lambda t: ELO_K[tournament_category(t)]).to_numpy()

    ratings: dict[str, float] = defaultdict(lambda: ELO_INITIAL)
    pre_home = np.empty(len(df))
    pre_away = np.empty(len(df))
    for _, day_idx in sorted(df.groupby("date").indices.items()):
        for i in day_idx:
            pre_home[i], pre_away[i] = ratings[home[i]], ratings[away[i]]
        for i in day_idx:
            delta_rating = pre_home[i] - pre_away[i] + (0.0 if neutral[i] else ELO_HOME_ADVANTAGE)
            expected = 1.0 / (1.0 + 10 ** (-delta_rating / 400))
            actual = 1.0 if home_score[i] > away_score[i] else 0.5 if home_score[i] == away_score[i] else 0.0
            change = k_factor[i] * _goal_margin_multiplier(home_score[i] - away_score[i]) * (actual - expected)
            ratings[home[i]] += change
            ratings[away[i]] -= change

    pre_match = pd.DataFrame({"home_elo": pre_home, "away_elo": pre_away}, index=matches.index)
    return EloResult(pre_match=pre_match, ratings=dict(ratings))


# --- rolling form ------------------------------------------------------------------------------

FORM_STATS = {  # feature name -> (source column, aggregation)
    "wins": ("win", "sum"),
    "draws": ("draw", "sum"),
    "losses": ("loss", "sum"),
    "goals_for_avg": ("goals_for", "mean"),
    "goals_against_avg": ("goals_against", "mean"),
}


def form_feature_names(windows=WINDOWS) -> list[str]:
    return [f"{stat}_last{n}" for n in windows for stat in FORM_STATS] + ["matches_played"]


def team_form(matches: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """Rolling form of each team before each of its matches (one row per match and team)."""
    long = to_team_long(matches)
    long["win"] = (long["outcome"] == "W").astype(float)
    long["draw"] = (long["outcome"] == "D").astype(float)
    long["loss"] = (long["outcome"] == "L").astype(float)

    by_team = long.groupby("team", sort=False)
    names = []
    for source in {source for source, _ in FORM_STATS.values()}:
        long[f"prev_{source}"] = by_team[source].shift(1)  # exclude the current match
    for n in windows:
        for stat, (source, agg) in FORM_STATS.items():
            rolling = long.groupby("team", sort=False)[f"prev_{source}"].rolling(n, min_periods=1)
            long[f"{stat}_last{n}"] = getattr(rolling, agg)().reset_index(level=0, drop=True)
            names.append(f"{stat}_last{n}")
    long["matches_played"] = by_team.cumcount().astype(float)
    names.append("matches_played")

    # Same team, same day: every match gets the state of the first one (start of the day).
    later_same_day = long.duplicated(["team", "date"])
    long.loc[later_same_day, names] = np.nan
    long[names] = long.groupby(["team", "date"], sort=False)[names].ffill()
    return long[["match_id", "team"] + names]


# --- match-level feature table -----------------------------------------------------------------

def _side_columns(prefix: str, windows) -> list[str]:
    return [f"{prefix}_{name}" for name in form_feature_names(windows)]


def numeric_feature_names(windows=WINDOWS) -> list[str]:
    diffs = ["elo_diff"] + [f"goal_diff_avg_last{n}_diff" for n in windows]
    return (["home_elo", "away_elo"] + _side_columns("home", windows) + _side_columns("away", windows)
            + diffs + ["neutral"])


CATEGORICAL_FEATURES = ["tournament_category"]
NUMERIC_FEATURES = numeric_feature_names()
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "result"
META_COLUMNS = ["date", "year", "home_team", "away_team", "tournament"]


def build_match_features(matches: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """Feature table with one row per match, in the same order as ``matches``.

    ``matches`` must contain the full history (features of a match look back over all earlier
    matches); filter the period afterwards.
    """
    df = matches.reset_index(drop=True)
    form = team_form(df, windows)
    form_names = form_feature_names(windows)

    out = df[META_COLUMNS + ["neutral"]].copy()
    if TARGET in df:
        out[TARGET] = df[TARGET]
    out["tournament_category"] = df["tournament"].map(tournament_category)
    out[["home_elo", "away_elo"]] = compute_elo(df).pre_match.to_numpy()

    for side in ("home", "away"):
        side_form = form.set_index(["match_id", "team"])
        keys = pd.MultiIndex.from_arrays([df.index, df[f"{side}_team"]])
        values = side_form.reindex(keys)[form_names].to_numpy()
        out[[f"{side}_{name}" for name in form_names]] = values

    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    for n in windows:
        home_gd = out[f"home_goals_for_avg_last{n}"] - out[f"home_goals_against_avg_last{n}"]
        away_gd = out[f"away_goals_for_avg_last{n}"] - out[f"away_goals_against_avg_last{n}"]
        out[f"goal_diff_avg_last{n}_diff"] = home_gd - away_gd
    out["neutral"] = out["neutral"].astype(int)
    out.index = matches.index
    return out


def chronological_split(df: pd.DataFrame, train_start: str = TRAIN_START, test_start: str = TEST_START):
    """Train = [train_start, test_start), test = [test_start, ...). Never shuffled."""
    period = df[df["date"] >= pd.Timestamp(train_start)]
    train = period[period["date"] < pd.Timestamp(test_start)]
    test = period[period["date"] >= pd.Timestamp(test_start)]
    return train, test
