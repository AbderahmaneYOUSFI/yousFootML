"""Data preparation for the Streamlit dashboard (kept out of the UI so it can be tested)."""
from __future__ import annotations

import pandas as pd

from src import features as ft
from src.analysis import to_team_long

OUTCOMES = ["W", "D", "L"]


def team_long_with_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, team) with the pre-match Elo of the team and of its opponent."""
    df = matches.reset_index(drop=True)
    elo = ft.compute_elo(df).pre_match
    long = to_team_long(df)
    home = df["home_team"].reindex(long["match_id"]).to_numpy() == long["team"].to_numpy()
    home_elo = elo["home_elo"].reindex(long["match_id"]).to_numpy()
    away_elo = elo["away_elo"].reindex(long["match_id"]).to_numpy()
    long["elo"] = pd.Series(home_elo).where(home, away_elo).to_numpy()
    long["opponent_elo"] = pd.Series(away_elo).where(home, home_elo).to_numpy()
    long["year"] = long["date"].dt.year
    return long


def team_matches(long: pd.DataFrame, team: str, years: tuple[int, int] | None = None) -> pd.DataFrame:
    rows = long[long["team"] == team]
    if years is not None:
        rows = rows[rows["year"].between(*years)]
    return rows


def team_summary(rows: pd.DataFrame) -> dict[str, float]:
    n = len(rows)
    counts = rows["outcome"].value_counts()
    return {
        "matches": n,
        "wins": int(counts.get("W", 0)),
        "draws": int(counts.get("D", 0)),
        "losses": int(counts.get("L", 0)),
        "win_rate": counts.get("W", 0) / n if n else 0.0,
        "goals_for_per_match": rows["goals_for"].mean() if n else 0.0,
        "goals_against_per_match": rows["goals_against"].mean() if n else 0.0,
    }


def yearly_results(rows: pd.DataFrame) -> pd.DataFrame:
    """Wins, draws, losses, goals for / against per year."""
    outcomes = pd.crosstab(rows["year"], rows["outcome"]).reindex(columns=OUTCOMES, fill_value=0)
    goals = rows.groupby("year")[["goals_for", "goals_against"]].sum()
    return outcomes.join(goals)


def results_by_venue(rows: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(rows["venue"], rows["outcome"]).reindex(columns=OUTCOMES, fill_value=0)
    table["matches"] = table.sum(axis=1)
    table["win_rate"] = table["W"] / table["matches"]
    return table.reindex([v for v in ["home", "away", "neutral"] if v in table.index])


def head_to_head(matches: pd.DataFrame, team_a: str, team_b: str) -> pd.DataFrame:
    pair = {team_a, team_b}
    mask = matches["home_team"].isin(pair) & matches["away_team"].isin(pair) & (
        matches["home_team"] != matches["away_team"])
    return matches[mask]


def head_to_head_summary(h2h: pd.DataFrame, team_a: str, team_b: str) -> dict[str, int]:
    a_wins = ((h2h["home_team"] == team_a) & (h2h["result"] == "H")) | (
        (h2h["away_team"] == team_a) & (h2h["result"] == "A"))
    draws = h2h["result"] == "D"
    return {team_a: int(a_wins.sum()), "draws": int(draws.sum()), team_b: int((~a_wins & ~draws).sum())}
