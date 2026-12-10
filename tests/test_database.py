"""Tests for src.database (SQLite persistence and named SQL queries)."""
import sqlite3

import pandas as pd
import pytest

from src import database as db
from src.preprocessing import clean_results


@pytest.fixture
def db_path(tmp_path):
    raw = pd.DataFrame(
        [
            ["2001-04-11", "Australia", "American Samoa", 31, 0, "FIFA World Cup qualification", "Coffs Harbour", "Australia", "FALSE"],
            ["2010-06-01", "France", "Germany", 1, 1, "Friendly", "Paris", "France", "FALSE"],
            ["2014-07-04", "France", "Germany", 0, 1, "FIFA World Cup", "Rio", "Brazil", "TRUE"],
            ["2016-07-07", "Germany", "France", 0, 2, "UEFA Euro", "Marseille", "France", "FALSE"],
        ],
        columns=["date", "home_team", "away_team", "home_score", "away_score", "tournament", "city", "country", "neutral"],
    )
    return db.save_to_sqlite(clean_results(raw), tmp_path / "test.db")


def test_database_has_matches_table_view_and_indexes(db_path):
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM team_matches").fetchone()[0] == 8
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "idx_matches_home_team" in indexes


def test_save_is_idempotent(db_path, tmp_path):
    matches = pd.read_sql_query("SELECT * FROM matches", sqlite3.connect(db_path), parse_dates=["date"])
    matches["neutral"] = matches["neutral"].astype(bool)
    matches["score_outlier"] = matches["score_outlier"].astype(bool)
    db.save_to_sqlite(matches, db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 4


def test_every_query_file_entry_runs(db_path):
    params = {"team_results_by_year": {"team": "France"},
              "head_to_head": {"team_a": "France", "team_b": "Germany"}}
    queries = db.load_queries()
    assert len(queries) >= 5
    for name in queries:
        result = db.run_named_query(name, params.get(name), db_path=db_path)
        if name != "top_scoring_tournaments":  # needs >= 100 matches per competition
            assert not result.empty, name


def test_top_teams_by_wins(db_path):
    top = db.run_named_query("top_teams_by_wins", db_path=db_path).set_index("team")
    assert top.loc["France", "wins"] == 1 and top.loc["Germany", "wins"] == 1
    assert top.loc["France", "matches"] == 3


def test_head_to_head_and_biggest_win(db_path):
    h2h = db.run_named_query("head_to_head", {"team_a": "Germany", "team_b": "France"}, db_path=db_path)
    assert len(h2h) == 3
    biggest = db.run_named_query("biggest_wins", db_path=db_path)
    assert biggest.iloc[0]["home_score"] == 31


def test_unknown_query_and_missing_database(db_path, tmp_path):
    with pytest.raises(KeyError):
        db.run_named_query("nope", db_path=db_path)
    with pytest.raises(FileNotFoundError):
        db.run_named_query("biggest_wins", db_path=tmp_path / "missing.db")
