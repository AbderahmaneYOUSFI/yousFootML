"""Persistence of the cleaned matches in SQLite, and named SQL queries (bonus).

Usage:
    python -m src.database                        # build data/football.db from the cleaned CSV
    python -m src.database top_teams_by_wins      # run a named query from sql/queries.sql
    python -m src.database team_results_by_year --param team=France
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from src.download_data import PROJECT_ROOT
from src.preprocessing import load_clean_results

DB_PATH = PROJECT_ROOT / "data" / "football.db"
QUERIES_PATH = PROJECT_ROOT / "sql" / "queries.sql"

MATCH_COLUMNS = ["date", "year", "home_team", "away_team", "home_score", "away_score", "tournament", "city",
                 "country", "neutral", "result", "total_goals", "goal_diff", "score_outlier"]

# One row per (match, team): makes per-team statistics simple SQL aggregates.
TEAM_MATCHES_VIEW = """
CREATE VIEW team_matches AS
SELECT id AS match_id, date, year, tournament, neutral, home_team AS team, away_team AS opponent,
       home_score AS goals_for, away_score AS goals_against, 'home' AS side,
       CASE result WHEN 'H' THEN 'W' WHEN 'A' THEN 'L' ELSE 'D' END AS outcome
FROM matches
UNION ALL
SELECT id, date, year, tournament, neutral, away_team, home_team,
       away_score, home_score, 'away',
       CASE result WHEN 'A' THEN 'W' WHEN 'H' THEN 'L' ELSE 'D' END
FROM matches
"""


def save_to_sqlite(matches: pd.DataFrame, path: Path = DB_PATH) -> Path:
    """(Re)create the database: table `matches`, view `team_matches` and indexes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = matches[MATCH_COLUMNS].copy()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    table[["neutral", "score_outlier"]] = table[["neutral", "score_outlier"]].astype(int)
    table.insert(0, "id", range(1, len(table) + 1))
    with sqlite3.connect(path) as conn:
        conn.execute("DROP VIEW IF EXISTS team_matches")
        table.to_sql("matches", conn, if_exists="replace", index=False,
                     dtype={"id": "INTEGER PRIMARY KEY"})
        conn.execute(TEAM_MATCHES_VIEW)
        for column in ("date", "home_team", "away_team", "tournament"):
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_matches_{column} ON matches({column})")
    return path


def load_queries(path: Path = QUERIES_PATH) -> dict[str, str]:
    """Parse the ``-- name: <name>`` blocks of a .sql file."""
    text = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    return {name: sql.strip() for name, sql in zip(blocks[1::2], blocks[2::2])}


def run_named_query(name: str, params: dict | None = None, db_path: Path = DB_PATH,
                    queries_path: Path = QUERIES_PATH) -> pd.DataFrame:
    queries = load_queries(queries_path)
    if name not in queries:
        raise KeyError(f"Unknown query {name!r}. Available: {', '.join(queries)}")
    if not Path(db_path).exists():
        raise FileNotFoundError(f"{db_path} not found: run `python -m src.database` first.")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(queries[name], conn, params=params or {})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SQLite persistence and SQL queries.")
    parser.add_argument("query", nargs="?", help="named query to run (omit to build the database)")
    parser.add_argument("--param", action="append", default=[], help="query parameter, e.g. team=France")
    args = parser.parse_args(argv)
    try:
        if args.query is None:
            path = save_to_sqlite(load_clean_results())
            print(f"Database written: {path.relative_to(PROJECT_ROOT)}")
            print("Available queries:", ", ".join(load_queries()))
        else:
            params = dict(p.split("=", 1) for p in args.param)
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(run_named_query(args.query, params).to_string(index=False))
    except (KeyError, FileNotFoundError, ValueError, sqlite3.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
