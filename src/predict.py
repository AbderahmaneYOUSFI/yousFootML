"""Predict an upcoming match with a saved model (reused by the API and the dashboard).

The features of an upcoming match are built from the **current state** of each team (form over its
last matches, number of matches played, Elo rating after its last match). ``tests/test_predict.py``
checks that this gives exactly the same features as the leak-free historical computation of
``src.features.build_match_features``.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src import features as ft
from src.analysis import to_team_long
from src.download_data import PROJECT_ROOT
from src.preprocessing import load_clean_results

MODELS_DIR = PROJECT_ROOT / "models"
PROBA_MODEL_PATH = MODELS_DIR / "proba_model.joblib"


class UnknownTeamError(ValueError):
    """Raised when a team never appears in the historical data."""


def team_states(matches: pd.DataFrame, windows=ft.WINDOWS) -> dict[str, dict[str, float]]:
    """State of every team after its last match: form features (same names as in features.py) + elo."""
    long = to_team_long(matches)
    long["win"] = (long["outcome"] == "W").astype(float)
    long["draw"] = (long["outcome"] == "D").astype(float)
    long["loss"] = (long["outcome"] == "L").astype(float)
    by_team = long.groupby("team", sort=True)

    states = pd.DataFrame({"matches_played": by_team.size().astype(float)})
    for n in windows:
        last_n = long.groupby("team", sort=True).tail(n).groupby("team")
        for stat, (source, agg) in ft.FORM_STATS.items():
            states[f"{stat}_last{n}"] = getattr(last_n[source], agg)()
    states["elo"] = pd.Series(ft.compute_elo(matches).ratings)
    return states.to_dict(orient="index")


def _category(tournament: str) -> str:
    return tournament if tournament in ft.TOURNAMENT_CATEGORIES else ft.tournament_category(tournament)


def match_features(states: dict, home_team: str, away_team: str, neutral: bool = False,
                   tournament: str = "Friendly", windows=ft.WINDOWS) -> pd.DataFrame:
    """One-row feature table for an upcoming match. ``tournament`` is a competition name or category."""
    if home_team == away_team:
        raise ValueError("home_team and away_team must be different")
    for team in (home_team, away_team):
        if team not in states:
            raise UnknownTeamError(f"Unknown team: {team!r}")

    row = {"home_team": home_team, "away_team": away_team, "neutral": int(neutral),
           "tournament_category": _category(tournament)}
    for side, team in (("home", home_team), ("away", away_team)):
        state = states[team]
        row[f"{side}_elo"] = state["elo"]
        for name in ft.form_feature_names(windows):
            row[f"{side}_{name}"] = state[name]
    row["elo_diff"] = row["home_elo"] - row["away_elo"]
    for n in windows:
        home_gd = row[f"home_goals_for_avg_last{n}"] - row[f"home_goals_against_avg_last{n}"]
        away_gd = row[f"away_goals_for_avg_last{n}"] - row[f"away_goals_against_avg_last{n}"]
        row[f"goal_diff_avg_last{n}_diff"] = home_gd - away_gd
    return pd.DataFrame([row])


class Predictor:
    """Saved model + current team states, loaded once and reused for many predictions."""

    def __init__(self, model=None, matches: pd.DataFrame | None = None,
                 model_path: Path = PROBA_MODEL_PATH):
        if model is None:
            if not Path(model_path).exists():
                raise FileNotFoundError(
                    f"Model not found: {model_path}. Run `python -m src.pipeline` to train it.")
            model = joblib.load(model_path)
        self.model = model
        self.matches = load_clean_results() if matches is None else matches
        self.states = team_states(self.matches)
        self.last_match_date = self.matches["date"].max()

    @property
    def teams(self) -> list[str]:
        return sorted(self.states)

    def predict_proba(self, home_team: str, away_team: str, neutral: bool = False,
                      tournament: str = "Friendly") -> dict[str, float]:
        row = match_features(self.states, home_team, away_team, neutral, tournament)
        proba = self.model.predict_proba(row[ft.FEATURE_COLUMNS])[0]
        return {label: float(p) for label, p in zip(self.model.classes_, proba)}

    def team_state(self, team: str) -> dict[str, float]:
        if team not in self.states:
            raise UnknownTeamError(f"Unknown team: {team!r}")
        return self.states[team]
