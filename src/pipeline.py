"""Reproduce the whole workflow: download -> cleaning -> features -> training -> evaluation -> saving.

Usage:
    python -m src.pipeline                 # full run (~6 min, 20 configurations per algorithm)
    python -m src.pipeline --n-iter 5      # quicker search
    python -m src.pipeline --skip-download # reuse data/raw/ (offline)
    python -m src.pipeline --sqlite        # also store the cleaned data in data/football.db

Outputs: data/processed/results_clean.csv, models/best_model.joblib, models/proba_model.joblib,
models/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib

from src import features as ft
from src import preprocessing as pp
from src.download_data import PROJECT_ROOT, RAW_DIR, download
from src.training import train_and_evaluate

MODELS_DIR = PROJECT_ROOT / "models"


def run(n_iter: int = 20, skip_download: bool = False, sqlite: bool = False,
        models_dir: Path = MODELS_DIR, log=print) -> dict:
    start = time.perf_counter()

    log("1/5 Data")
    if not skip_download:
        download()
    raw_path = RAW_DIR / "results.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found: run without --skip-download first.")

    log("2/5 Cleaning")
    clean = pp.clean_results(pp.load_raw_results(raw_path))
    pp.save_clean_results(clean)
    log(f"  {len(clean)} matches -> {pp.CLEAN_RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    if sqlite:
        from src.database import save_to_sqlite
        log(f"  SQLite -> {save_to_sqlite(clean).relative_to(PROJECT_ROOT)}")

    log("3/5 Features")
    data = ft.build_match_features(clean)

    log(f"4/5 Training and evaluation (n_iter={n_iter})")
    final_model, proba_model, report = train_and_evaluate(data, n_iter=n_iter, log=log)

    log("5/5 Saving")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, models_dir / "best_model.joblib", compress=3)
    joblib.dump(proba_model, models_dir / "proba_model.joblib", compress=3)
    (models_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    after = report["test_metrics_after"][report["final_model"]]
    log(f"Done in {time.perf_counter() - start:.0f} s - final model: {report['final_model']} "
        f"(test accuracy {after['accuracy']:.3f}, F1 macro {after['f1_macro']:.3f})")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce cleaning, training and evaluation.")
    parser.add_argument("--n-iter", type=int, default=20, help="configurations tested per algorithm")
    parser.add_argument("--skip-download", action="store_true", help="reuse the CSV files in data/raw/")
    parser.add_argument("--sqlite", action="store_true", help="also store cleaned data in data/football.db")
    args = parser.parse_args(argv)
    if args.n_iter < 1:
        parser.error("--n-iter must be >= 1")
    try:
        run(n_iter=args.n_iter, skip_download=args.skip_download, sqlite=args.sqlite)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
