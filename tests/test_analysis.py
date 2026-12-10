"""Tests for src.analysis."""
import pandas as pd
import pytest

from src import analysis
from src.preprocessing import add_targets


@pytest.fixture
def matches():
    df = pd.DataFrame(
        [
            ["2020-01-01", "France", "Italy", 2, 1, "Friendly", False],
            ["2020-02-01", "Italy", "France", 0, 0, "Friendly", False],
            ["2020-03-01", "Brazil", "France", 3, 1, "FIFA World Cup", True],
            ["2021-01-01", "France", "Brazil", 4, 0, "FIFA World Cup", True],
        ],
        columns=["date", "home_team", "away_team", "home_score", "away_score", "tournament", "neutral"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    return add_targets(df)


def test_to_team_long_has_two_rows_per_match_with_mirrored_scores(matches):
    long = analysis.to_team_long(matches)
    assert len(long) == 2 * len(matches)
    first = long[long["match_id"] == 0].set_index("team")
    assert first.loc["France", ["goals_for", "goals_against"]].tolist() == [2, 1]
    assert first.loc["Italy", ["goals_for", "goals_against"]].tolist() == [1, 2]
    assert first.loc["France", "outcome"] == "W"
    assert first.loc["Italy", "outcome"] == "L"
    assert first.loc["France", "venue"] == "home"
    assert first.loc["Italy", "venue"] == "away"


def test_to_team_long_marks_neutral_venue(matches):
    long = analysis.to_team_long(matches)
    assert set(long.loc[long["match_id"] == 2, "venue"]) == {"neutral"}


def test_team_records_counts_wins_draws_losses_and_goals(matches):
    records = analysis.team_records(matches).set_index("team")
    france = records.loc["France"]
    assert (france["matches"], france["wins"], france["draws"], france["losses"]) == (4, 2, 1, 1)
    assert (france["goals_for"], france["goals_against"]) == (7, 4)
    assert france["win_rate"] == pytest.approx(0.5)
    # sorted by wins, then win rate
    assert records.index[0] == "France"


def test_team_records_min_matches_filter(matches):
    records = analysis.team_records(matches, min_matches=3)
    assert records["team"].tolist() == ["France"]


def test_results_by_venue_shares_sum_to_one(matches):
    table = analysis.results_by_venue(matches)
    assert list(table.columns) == ["H", "D", "A"]
    assert table.sum(axis=1).round(6).eq(1).all()
    assert table.loc["Terrain neutre", "H"] == pytest.approx(1.0)
    assert table.loc["Domicile (terrain non neutre)", "D"] == pytest.approx(0.5)


def test_goals_by_tournament_filters_small_competitions(matches):
    table = analysis.goals_by_tournament(matches, min_matches=2)
    assert table.index.tolist() == ["FIFA World Cup", "Friendly"]
    assert table.loc["FIFA World Cup", "mean_goals"] == pytest.approx(4.0)


def test_goals_by_year(matches):
    table = analysis.goals_by_year(matches)
    assert table.loc[2020, "matches"] == 3
    assert table.loc[2020, "mean_goals"] == pytest.approx(7 / 3)
