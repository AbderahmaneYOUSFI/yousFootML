"""Download the International Football Results dataset into data/raw/.

The dataset (Mart Jürisoo, CC0) is published on Kaggle and mirrored by its author on GitHub;
the GitHub mirror is used here because it requires no Kaggle account.

Usage:
    python -m src.download_data [--force]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests

BASE_URL = "https://raw.githubusercontent.com/martj42/international_results/master/"
DATASET_FILES = ("results.csv", "goalscorers.csv", "shootouts.csv", "former_names.csv")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TIMEOUT_SECONDS = 60


def download(dest_dir: Path = RAW_DIR, force: bool = False) -> list[Path]:
    """Download every dataset file into ``dest_dir`` and return their paths.

    Files already present are kept unless ``force`` is True. A file is only written once its
    download succeeded, so a failed request never leaves a truncated CSV behind.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in DATASET_FILES:
        path = dest_dir / name
        if force or not path.exists():
            response = requests.get(BASE_URL + name, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            path.write_bytes(response.content)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    for path in download(force=args.force):
        print(f"{path.relative_to(PROJECT_ROOT)} ({path.stat().st_size / 1024:.0f} Ko)")


if __name__ == "__main__":
    main()
