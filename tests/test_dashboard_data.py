"""Tests for src.dashboard_data (data behind the Streamlit dashboard)."""
import pandas as pd
import pytest

from src import dashboard_data as dd
from src import features as ft
from src.preprocessing import add_targets


@pytest.fixture
def matches():
    df = pd.DataFrame(
        [
            ["2019-05-01", "France", "Italy", 2, 1, "Friendly", False],
            ["2020-01-01", "Italy", "France", 0, 0, "UEFA Euro", True],
            ["2020-06-01", "France", "Spain", 0, 2, "Friendly", False],
            ["2021-03-01", "Spain", "Italy", 1, 1, "Friendly", False],
            ["2021-09-01", "Spain", "France", 1, 3, "UEFA Euro qualification", False],
        ],
        columns=["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    return add_targets(df)


@pytest.fixture
def long(matches):
    return dd.team_long_with_elo(matches)


def test_team_long_with_elo_has_pre_match_ratings(long):
    france = long[long["team"] == "France"].reset_index(drop=True)
    assert france.loc[0, "elo"] == ft.ELO_INITIAL
    assert france.loc[1, "elo"] > ft.ELO_INITIAL  # won its first match
    assert {"opponent_elo", "year", "venue", "outcome"} <= set(long.columns)


def test_team_matches_filters_team_and_years(long):
    rows = dd.team_matches(long, "France", years=(2020, 2021))
    assert len(rows) == 3
    assert set(rows["team"]) == {"France"}


def test_team_summary(long):
    summary = dd.team_summary(dd.team_matches(long, "France"))
    assert summary["matches"] == 4
    assert (summary["wins"], summary["draws"], summary["losses"]) == (2, 1, 1)
    assert summary["win_rate"] == pytest.approx(0.5)
    assert summary["goals_for_per_match"] == pytest.approx(5 / 4)
    assert summary["goals_against_per_match"] == pytest.approx(4 / 4)


def test_team_summary_of_empty_selection_is_safe(long):
    summary = dd.team_summary(dd.team_matches(long, "France", years=(1900, 1901)))
    assert summary["matches"] == 0
    assert summary["win_rate"] == 0


def test_yearly_results_counts_outcomes_per_year(long):
    yearly = dd.yearly_results(dd.team_matches(long, "France"))
    assert yearly.loc[2020, ["W", "D", "L"]].tolist() == [0, 1, 1]
    assert yearly.loc[2021, "goals_for"] == 3


def test_results_by_venue(long):
    venue = dd.results_by_venue(dd.team_matches(long, "France"))
    assert venue.loc["home", "matches"] == 2
    assert venue.loc["neutral", "D"] == 1


def test_head_to_head(matches):
    h2h = dd.head_to_head(matches, "France", "Italy")
    assert len(h2h) == 2
    assert dd.head_to_head_summary(h2h, "France", "Italy") == {"France": 1, "draws": 1, "Italy": 0}
