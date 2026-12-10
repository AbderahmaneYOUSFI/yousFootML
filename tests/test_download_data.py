"""Tests for src.download_data (network calls are mocked)."""
from pathlib import Path

import pytest

from src import download_data


class FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise download_data.requests.HTTPError(f"HTTP {self.status_code}")


def test_dataset_files_are_the_four_csv_of_the_dataset():
    assert download_data.DATASET_FILES == (
        "results.csv",
        "goalscorers.csv",
        "shootouts.csv",
        "former_names.csv",
    )


def test_download_writes_every_file(tmp_path: Path, monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return FakeResponse(b"date,home_team\n2000-01-01,France\n")

    monkeypatch.setattr(download_data.requests, "get", fake_get)

    paths = download_data.download(tmp_path)

    assert [p.name for p in paths] == list(download_data.DATASET_FILES)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert calls == [download_data.BASE_URL + name for name in download_data.DATASET_FILES]


def test_download_skips_existing_files_unless_forced(tmp_path: Path, monkeypatch):
    for name in download_data.DATASET_FILES:
        (tmp_path / name).write_text("already here")
    calls = []
    monkeypatch.setattr(
        download_data.requests, "get", lambda url, timeout: calls.append(url) or FakeResponse(b"new")
    )

    download_data.download(tmp_path)
    assert calls == []

    download_data.download(tmp_path, force=True)
    assert len(calls) == len(download_data.DATASET_FILES)
    assert (tmp_path / "results.csv").read_bytes() == b"new"


def test_download_raises_on_http_error(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(download_data.requests, "get", lambda url, timeout: FakeResponse(b"", 404))

    with pytest.raises(download_data.requests.HTTPError):
        download_data.download(tmp_path)
    assert not (tmp_path / "results.csv").exists()
