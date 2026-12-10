"""Tests for the FastAPI application (model and data replaced by a small fixture)."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src import features as ft
from src import models
from src.predict import Predictor
from src.preprocessing import add_targets


@pytest.fixture(scope="module")
def predictor():
    rng = np.random.default_rng(4)
    teams = ["France", "Brazil", "Germany", "Spain"]
    rows = []
    for date in pd.date_range("2018-01-01", periods=60, freq="10D"):
        home, away = rng.choice(teams, 2, replace=False)
        rows.append([date, home, away, int(rng.integers(0, 4)), int(rng.integers(0, 3)), "Friendly", False])
    matches = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_score", "away_score",
                                          "tournament", "neutral"])
    matches["year"] = matches["date"].dt.year
    matches = add_targets(matches)
    data = ft.build_match_features(matches)
    model = models.make_pipeline(models.LogisticRegression(max_iter=500)).fit(
        data[ft.FEATURE_COLUMNS], data["result"])
    return Predictor(model=model, matches=matches)


@pytest.fixture
def client(predictor):
    api.app.dependency_overrides[api.get_predictor] = lambda: predictor
    with TestClient(api.app) as test_client:
        yield test_client
    api.app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["teams"] == 4


def test_predict_returns_probabilities_summing_to_one(client):
    response = client.post("/predict", json={"home_team": "France", "away_team": "Brazil",
                                             "neutral": True, "tournament": "FIFA World Cup"})
    assert response.status_code == 200
    body = response.json()
    proba = body["probabilities"]
    assert sum(proba.values()) == pytest.approx(1, abs=1e-3)
    assert body["prediction"] in {"H", "D", "A"}
    assert body["tournament_category"] == "world_cup"
    assert body["neutral"] is True


def test_predict_defaults_to_friendly_home_match(client):
    body = client.post("/predict", json={"home_team": "Spain", "away_team": "Germany"}).json()
    assert body["tournament_category"] == "friendly"
    assert body["neutral"] is False


def test_predict_unknown_team_returns_404_with_suggestions(client):
    response = client.post("/predict", json={"home_team": "Frnace", "away_team": "Brazil"})
    assert response.status_code == 404
    assert response.json()["detail"]["suggestions"] == ["France"]


def test_predict_same_team_returns_422(client):
    response = client.post("/predict", json={"home_team": "France", "away_team": "France"})
    assert response.status_code == 422


def test_predict_missing_field_returns_422(client):
    assert client.post("/predict", json={"home_team": "France"}).status_code == 422


def test_teams_list_and_filter(client):
    assert client.get("/teams").json() == ["Brazil", "France", "Germany", "Spain"]
    assert client.get("/teams", params={"q": "an"}).json() == ["France", "Germany"]


def test_team_state(client):
    body = client.get("/teams/France").json()
    assert body["team"] == "France"
    assert {"elo", "wins_last5", "matches_played"} <= set(body)
    assert client.get("/teams/Atlantis").status_code == 404


def test_tournaments(client):
    assert client.get("/tournaments").json()["categories"] == ft.TOURNAMENT_CATEGORIES
