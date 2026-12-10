"""Descriptive statistics on cleaned matches (step 3), reused by the dashboard.

All functions expect the output of ``src.preprocessing.clean_results``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RESULT_ORDER = ["H", "D", "A"]
VENUE_LABELS = {False: "Domicile (terrain non neutre)", True: "Terrain neutre"}


def to_team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, team): the match seen from each team's point of view.

    Columns: match_id, date, team, opponent, goals_for, goals_against, outcome (W/D/L),
    venue (home/away/neutral), tournament, neutral.
    """
    base = matches.reset_index(drop=True).rename_axis("match_id").reset_index()
    common = ["match_id", "date", "tournament", "neutral"]
    home = base[common].assign(
        team=base["home_team"], opponent=base["away_team"],
        goals_for=base["home_score"], goals_against=base["away_score"], side="home",
    )
    away = base[common].assign(
        team=base["away_team"], opponent=base["home_team"],
        goals_for=base["away_score"], goals_against=base["home_score"], side="away",
    )
    long = pd.concat([home, away], ignore_index=True)
    long["outcome"] = np.select(
        [long["goals_for"] > long["goals_against"], long["goals_for"] < long["goals_against"]],
        ["W", "L"], default="D",
    )
    long["venue"] = np.where(long["neutral"], "neutral", long["side"])
    return long.drop(columns="side").sort_values(["date", "match_id"], kind="stable").reset_index(drop=True)


def team_records(matches: pd.DataFrame, min_matches: int = 1) -> pd.DataFrame:
    """Wins, draws, losses, goals and win rate per team, sorted by number of wins."""
    long = to_team_long(matches)
    grouped = long.groupby("team")
    records = pd.DataFrame({
        "matches": grouped.size(),
        "wins": grouped["outcome"].apply(lambda s: (s == "W").sum()),
        "draws": grouped["outcome"].apply(lambda s: (s == "D").sum()),
        "losses": grouped["outcome"].apply(lambda s: (s == "L").sum()),
        "goals_for": grouped["goals_for"].sum(),
        "goals_against": grouped["goals_against"].sum(),
    })
    records["win_rate"] = records["wins"] / records["matches"]
    records["goals_for_per_match"] = records["goals_for"] / records["matches"]
    records["goals_against_per_match"] = records["goals_against"] / records["matches"]
    records = records[records["matches"] >= min_matches]
    return records.sort_values(["wins", "win_rate"], ascending=False).rename_axis("team").reset_index()


def results_by_venue(matches: pd.DataFrame) -> pd.DataFrame:
    """Share of H/D/A outcomes for non-neutral vs neutral matches."""
    table = pd.crosstab(matches["neutral"], matches["result"], normalize="index")
    return table.reindex(columns=RESULT_ORDER).rename(index=VENUE_LABELS).rename_axis(index=None, columns=None)


def goals_by_tournament(matches: pd.DataFrame, min_matches: int = 100) -> pd.DataFrame:
    """Mean goals per match by competition, for competitions with at least ``min_matches`` matches."""
    table = matches.groupby("tournament")["total_goals"].agg(matches="size", mean_goals="mean")
    table = table[table["matches"] >= min_matches]
    return table.sort_values("mean_goals", ascending=False)


def goals_by_year(matches: pd.DataFrame) -> pd.DataFrame:
    """Number of matches, mean goals per match and home win rate per year."""
    return matches.groupby("year").agg(
        matches=("total_goals", "size"),
        mean_goals=("total_goals", "mean"),
        home_win_rate=("result", lambda s: (s == "H").mean()),
    )
