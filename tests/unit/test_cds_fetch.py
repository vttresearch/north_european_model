"""What ``copernicusAPI/cds.py``'s ``fetch`` reports, and what it never sends.

No request leaves this machine: the client is a stand-in. ``fetch`` is the only
way the scripts reach the Copernicus Climate Data Store, and two things about it
are worth holding:

- **"successful" means the files are in the folder.** ``download_timeseries.py``
  sends its next request only after a successful one, so a download that could
  not be unpacked must not read as success;
- **nothing the form would refuse is submitted, and nothing runs beside another
  fetch**: the store suspends accounts for both.
"""

import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class _Remote:
    request_id = "a-request-id"
    created_at = started_at = finished_at = None

    def __init__(self, status, download):
        self.status = status
        self._download = download

    @property
    def results_ready(self):
        if self.status != "successful":
            raise RuntimeError("the store says the request failed")
        return True

    def download(self, target):
        self._download(target)


class _Client:
    def __init__(self, status="successful", download=None, allowed=None):
        self.submitted = []
        self._remote = _Remote(status, download or _a_zip_with_one_csv)
        self._allowed = allowed or {}

    def apply_constraints(self, dataset, request):
        return self._allowed

    def submit(self, dataset, request):
        self.submitted.append(request)
        return self._remote


def _a_zip_with_one_csv(target):
    with zipfile.ZipFile(target, "w") as z:
        z.writestr("a_year.csv", "Date,FI00\n2013-01-01 00:00,0.5\n")


def _fails(target):
    raise FileNotFoundError("the path is too long")


@pytest.fixture
def cds(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("_cds_under_test", ROOT / "copernicusAPI" / "cds.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key_file = tmp_path / "API-key.txt"
    key_file.write_text("abc-123-def\n", encoding="utf-8")
    monkeypatch.setattr(module, "KEY_FILE", key_file)
    monkeypatch.setattr(module, "LOCK", tmp_path / ".fetch.lock")
    return module


REQUEST = {"year": ["2013"], "technology": ["30"]}


class TestFetch:
    def test_a_download_that_is_unpacked_is_successful(self, cds, tmp_path, monkeypatch):
        monkeypatch.setattr(cds, "client", lambda: _Client())
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert (row["status"], row["files"], row["detail"]) == ("successful", 1, "")
        assert (tmp_path / "out" / "a_year.csv").is_file()

    def test_a_finished_request_that_cannot_be_downloaded_is_an_error(self, cds, tmp_path, monkeypatch):
        monkeypatch.setattr(cds, "client", lambda: _Client(download=_fails))
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert row["status"] == "error"
        assert "too long" in row["detail"]

    def test_a_request_that_failed_at_the_store_keeps_the_stores_word(self, cds, tmp_path, monkeypatch):
        monkeypatch.setattr(cds, "client", lambda: _Client(status="failed"))
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert row["status"] == "failed"
        assert "the store says" in row["detail"]

    def test_what_the_form_refuses_is_never_submitted(self, cds, tmp_path, monkeypatch):
        client = _Client(allowed={"year": ["2012"]})
        monkeypatch.setattr(cds, "client", lambda: client)
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert row["status"] == "invalid"
        assert client.submitted == []

    def test_a_second_fetch_does_not_run_beside_the_first(self, cds, tmp_path, monkeypatch):
        client = _Client()
        monkeypatch.setattr(cds, "client", lambda: client)
        cds.LOCK.write_text("pid 1, since earlier", encoding="utf-8")
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert row["status"] == "locked"
        assert client.submitted == []
        assert cds.LOCK.is_file(), "the lock belongs to the other fetch and must stay"

    @pytest.mark.parametrize("download", (_a_zip_with_one_csv, _fails))
    def test_the_lock_is_gone_afterwards(self, cds, tmp_path, monkeypatch, download):
        monkeypatch.setattr(cds, "client", lambda: _Client(download=download))
        cds.fetch(REQUEST, tmp_path / "out")
        assert not cds.LOCK.exists()

    def test_an_error_never_carries_the_key(self, cds, tmp_path, monkeypatch):
        def leaks(target):
            raise RuntimeError("401 for key abc-123-def")

        monkeypatch.setattr(cds, "client", lambda: _Client(download=leaks))
        row = cds.fetch(REQUEST, tmp_path / "out")
        assert "abc-123-def" not in row["detail"]
