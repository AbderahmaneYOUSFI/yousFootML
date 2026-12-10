"""Tests for src.features — above all, the absence of data leakage."""
import numpy as np
import pandas as pd
import pytest

from src import features as ft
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
    return make_matches([
        ["2020-01-01", "A", "B", 2, 0, "Friendly", False],
        ["2020-02-01", "B", "A", 1, 1, "Friendly", False],
        ["2020-03-01", "A", "C", 0, 3, "FIFA World Cup", True],
        ["2020-04-01", "C", "A", 0, 1, "UEFA Euro qualification", False],
        ["2020-05-01", "A", "B", 4, 2, "Friendly", False],
    ])


# --- tournament categories -------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("Friendly", "friendly"),
    ("FIFA World Cup", "world_cup"),
    ("FIFA World Cup qualification", "qualification"),
    ("UEFA Euro qualification", "qualification"),
    ("UEFA Euro", "continental"),
    ("Copa América", "continental"),
    ("African Cup of Nations", "continental"),
    ("UEFA Nations League", "nations_league"),
    ("Island Games", "other"),
])
def test_tournament_category(name, expected):
    assert ft.tournament_category(name) == expected


# --- rolling form ----------------------------------------------------------------------------

def test_form_features_only_use_previous_matches(history):
    feats = ft.build_match_features(history, windows=(2,))
    # match 0: no previous match for A or B
    assert np.isnan(feats.loc[0, "home_wins_last2"])
    assert feats.loc[0, "home_matches_played"] == 0
    # match 4 (A home): A's two previous matches are a 0-3 loss and a 1-0 win
    row = feats.loc[4]
    assert row["home_wins_last2"] == 1
    assert row["home_losses_last2"] == 1
    assert row["home_draws_last2"] == 0
    assert row["home_goals_for_avg_last2"] == pytest.approx(0.5)
    assert row["home_goals_against_avg_last2"] == pytest.approx(1.5)
    assert row["home_matches_played"] == 4
    # B (away): previous matches are 0-2 loss and 1-1 draw
    assert row["away_wins_last2"] == 0
    assert row["away_draws_last2"] == 1
    assert row["away_goals_for_avg_last2"] == pytest.approx(0.5)


def test_features_do_not_change_when_current_or_future_scores_change(history):
    before = ft.build_match_features(history)
    altered = history.copy()
    altered.loc[2:, ["home_score", "away_score"]] = [[9, 9], [7, 0], [0, 5]]
    altered = add_targets(altered)
    after = ft.build_match_features(altered)
    cols = ft.NUMERIC_FEATURES
    # match 2 depends only on matches 0 and 1, which were not altered
    pd.testing.assert_series_equal(before.loc[2, cols], after.loc[2, cols], check_names=False)
    pd.testing.assert_frame_equal(before.loc[:2, cols], after.loc[:2, cols])


def test_matches_on_the_same_day_do_not_see_each_other():
    matches = make_matches([
        ["2020-01-01", "A", "B", 1, 0, "Friendly", False],
        ["2020-06-01", "A", "C", 5, 0, "Friendly", False],
        ["2020-06-01", "A", "D", 0, 4, "Friendly", False],
    ])
    feats = ft.build_match_features(matches, windows=(5,))
    same_day = feats.loc[[1, 2], ["home_wins_last5", "home_goals_for_avg_last5", "home_matches_played", "home_elo"]]
    assert same_day.iloc[0].tolist() == same_day.iloc[1].tolist()
    assert feats.loc[2, "home_matches_played"] == 1


# --- Elo -------------------------------------------------------------------------------------

def test_elo_starts_at_initial_rating_and_is_zero_sum(history):
    elo = ft.compute_elo(history)
    assert elo.pre_match.loc[0, "home_elo"] == ft.ELO_INITIAL
    assert elo.pre_match.loc[0, "away_elo"] == ft.ELO_INITIAL
    assert sum(elo.ratings.values()) == pytest.approx(ft.ELO_INITIAL * 3)


def test_elo_winner_gains_and_loser_loses(history):
    elo = ft.compute_elo(history)
    # A beat B in match 0: at match 1, A (away) is above B (home)
    assert elo.pre_match.loc[1, "away_elo"] > ft.ELO_INITIAL > elo.pre_match.loc[1, "home_elo"]


def test_elo_bigger_margin_and_bigger_competition_give_bigger_update():
    small = make_matches([["2020-01-01", "A", "B", 1, 0, "Friendly", True]])
    large = make_matches([["2020-01-01", "A", "B", 4, 0, "Friendly", True]])
    world_cup = make_matches([["2020-01-01", "A", "B", 1, 0, "FIFA World Cup", True]])
    gain = lambda m: ft.compute_elo(m).ratings["A"] - ft.ELO_INITIAL
    assert gain(large) > gain(small) > 0
    assert gain(world_cup) > gain(small)


def test_elo_same_day_matches_use_ratings_from_start_of_day():
    matches = make_matches([
        ["2020-01-01", "A", "B", 3, 0, "Friendly", False],
        ["2020-01-01", "A", "C", 3, 0, "Friendly", False],
    ])
    pre = ft.compute_elo(matches).pre_match
    assert pre.loc[1, "home_elo"] == ft.ELO_INITIAL


# --- final feature table and split -----------------------------------------------------------

def test_feature_columns_never_include_final_scores(history):
    forbidden = {"home_score", "away_score", "total_goals", "goal_diff", "result", "score_outlier"}
    assert forbidden.isdisjoint(ft.FEATURE_COLUMNS)
    feats = ft.build_match_features(history)
    assert set(ft.FEATURE_COLUMNS) <= set(feats.columns)


def test_build_match_features_keeps_row_order_and_target(history):
    feats = ft.build_match_features(history)
    assert len(feats) == len(history)
    assert feats["result"].tolist() == history["result"].tolist()
    assert feats["home_team"].tolist() == history["home_team"].tolist()


def test_chronological_split():
    dates = pd.date_range("1998-01-01", "2026-01-01", freq="90D")
    df = pd.DataFrame({"date": dates, "x": range(len(dates))})
    train, test = ft.chronological_split(df, train_start="2000-01-01", test_start="2024-01-01")
    assert train["date"].min() >= pd.Timestamp("2000-01-01")
    assert train["date"].max() < pd.Timestamp("2024-01-01") <= test["date"].min()
    assert len(train) + len(test) == (df["date"] >= "2000-01-01").sum()
