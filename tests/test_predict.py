"""Tests for src.predict: features of an upcoming match from the current state of each team."""
import numpy as np
import pandas as pd
import pytest

from src import features as ft
from src import models, predict
from src.preprocessing import add_targets


def make_matches(rows):
    df = pd.DataFrame(
        rows, columns=["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"]
    )
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    return add_targets(df)


@pytest.fixture
def history():
    rng = np.random.default_rng(3)
    teams = ["A", "B", "C", "D"]
    rows = []
    for i, date in enumerate(pd.date_range("2019-01-01", periods=40, freq="7D")):
        home, away = rng.choice(teams, 2, replace=False)
        rows.append([date, home, away, int(rng.integers(0, 4)), int(rng.integers(0, 4)),
                     rng.choice(["Friendly", "FIFA World Cup qualification"]), bool(rng.integers(0, 2))])
    return make_matches(rows)


@pytest.mark.parametrize("home, away, neutral, tournament", [
    ("A", "B", False, "Friendly"),
    ("C", "A", True, "FIFA World Cup"),
    ("D", "C", False, "UEFA Euro qualification"),
])
def test_upcoming_match_features_equal_historical_computation(history, home, away, neutral, tournament):
    """The fast 'current state' path must give exactly the features the leak-free pipeline would give."""
    states = predict.team_states(history)
    fast = predict.match_features(states, home, away, neutral=neutral, tournament=tournament)

    upcoming = make_matches([[history["date"].max() + pd.Timedelta(days=3), home, away, 0, 0, tournament, neutral]])
    reference = ft.build_match_features(pd.concat([history, upcoming], ignore_index=True)).iloc[[-1]]

    pd.testing.assert_frame_equal(
        fast[ft.FEATURE_COLUMNS].reset_index(drop=True),
        reference[ft.FEATURE_COLUMNS].reset_index(drop=True),
        check_dtype=False,
    )


def test_match_features_accepts_a_tournament_category(history):
    states = predict.team_states(history)
    row = predict.match_features(states, "A", "B", tournament="world_cup")
    assert row.loc[0, "tournament_category"] == "world_cup"


def test_unknown_team_raises_a_clear_error(history):
    states = predict.team_states(history)
    with pytest.raises(predict.UnknownTeamError, match="Atlantis"):
        predict.match_features(states, "Atlantis", "A")


def test_same_team_twice_is_rejected(history):
    states = predict.team_states(history)
    with pytest.raises(ValueError):
        predict.match_features(states, "A", "A")


def test_predictor_returns_probabilities_summing_to_one(history):
    data = ft.build_match_features(history)
    model = models.make_pipeline(models.LogisticRegression(max_iter=500)).fit(
        data[ft.FEATURE_COLUMNS], data["result"])
    predictor = predict.Predictor(model=model, matches=history)
    proba = predictor.predict_proba("A", "B", neutral=True, tournament="Friendly")
    assert set(proba) == {"H", "D", "A"}
    assert sum(proba.values()) == pytest.approx(1)
    assert predictor.teams == ["A", "B", "C", "D"]
