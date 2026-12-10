"""Tests for src.preprocessing."""
import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp


def make_raw(rows):
    columns = ["date", "home_team", "away_team", "home_score", "away_score",
               "tournament", "city", "country", "neutral"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def raw():
    return make_raw([
        ["2020-01-02", "France", "Italy", 2, 1, "Friendly", "Paris", "France", "FALSE"],
        ["2020-01-01", "Spain", "Brazil", 0, 0, "Friendly", "Madrid", "Spain", "FALSE"],
        ["2020-01-03", "Brazil", "France", 1, 3, "FIFA World Cup", "Doha", "Qatar", "TRUE"],
        # exact duplicate of the first row
        ["2020-01-02", "France", "Italy", 2, 1, "Friendly", "Paris", "France", "FALSE"],
        # scheduled match, not played yet
        ["2026-12-20", "Spain", "Italy", np.nan, np.nan, "Friendly", "Madrid", "Spain", "FALSE"],
    ])


def test_fix_types_parses_dates_booleans_and_scores(raw):
    df = pp.fix_types(raw.dropna())
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["neutral"].dtype == bool
    assert df["neutral"].tolist() == [False, False, True, False]
    assert pd.api.types.is_integer_dtype(df["home_score"])


def test_fix_types_accepts_already_boolean_neutral(raw):
    raw["neutral"] = raw["neutral"] == "TRUE"
    assert pp.fix_types(raw.dropna())["neutral"].sum() == 1


def test_fix_types_rejects_unknown_neutral_value(raw):
    raw.loc[0, "neutral"] = "maybe"
    with pytest.raises(ValueError):
        pp.fix_types(raw.dropna())


def test_add_targets_computes_result_and_total_goals():
    df = pp.add_targets(make_raw([
        ["2020-01-01", "A", "B", 2, 1, "Friendly", "c", "c", False],
        ["2020-01-01", "C", "D", 1, 1, "Friendly", "c", "c", False],
        ["2020-01-01", "E", "F", 0, 3, "Friendly", "c", "c", False],
    ]))
    assert df["result"].tolist() == ["H", "D", "A"]
    assert df["total_goals"].tolist() == [3, 2, 3]
    assert df["goal_diff"].tolist() == [1, 0, -3]


def test_flag_score_outliers_uses_iqr_rule():
    scores = [1, 2, 1, 3, 2, 1, 2, 0, 1, 31]
    df = pd.DataFrame({"home_score": scores, "away_score": [0] * len(scores)})
    df["total_goals"] = df["home_score"] + df["away_score"]
    flagged = pp.flag_score_outliers(df)
    assert flagged["score_outlier"].tolist() == [False] * 9 + [True]


def test_clean_results_full_pipeline(raw):
    df = pp.clean_results(raw)
    # duplicate and unplayed match removed
    assert len(df) == 3
    assert df["home_score"].notna().all()
    # sorted chronologically with a clean index
    assert df["date"].is_monotonic_increasing
    assert df.index.tolist() == [0, 1, 2]
    assert {"result", "total_goals", "goal_diff", "year", "score_outlier"} <= set(df.columns)


def test_clean_results_keeps_same_day_rematch_with_different_score():
    raw = make_raw([
        ["1974-02-17", "Tahiti", "New Caledonia", 2, 1, "Friendly", "Papeete", "Tahiti", "FALSE"],
        ["1974-02-17", "Tahiti", "New Caledonia", 1, 2, "Friendly", "Papeete", "Tahiti", "FALSE"],
    ])
    assert len(pp.clean_results(raw)) == 2


def test_clean_results_does_not_mutate_input(raw):
    before = raw.copy()
    pp.clean_results(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_save_and_load_round_trip_keeps_types(raw, tmp_path):
    df = pp.clean_results(raw)
    path = pp.save_clean_results(df, tmp_path / "clean.csv")
    loaded = pp.load_clean_results(path)
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])
    assert loaded["neutral"].dtype == bool
    assert loaded["score_outlier"].dtype == bool
    assert (loaded.dtypes == df.dtypes).all()
    assert loaded["result"].tolist() == df["result"].tolist()
