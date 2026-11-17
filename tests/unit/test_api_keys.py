"""The personal API keys of copernicusAPI/ and entsoeAPI/ must never reach git.

Each folder keeps one key in ``API-key/API-key.txt``. Three things hold it there,
and each has its tests here:

- **the ignore rules**: inside the two folders git sees scripts, READMEs and
  ``requirements.txt`` and nothing else, so a key under any name is ignored
  without a rule of its own. The rules are an allowlist; a broader ``!`` line
  added later would open them silently, which is what these tests catch;
- **what is tracked**: nothing in the two folders beyond the allowlisted kinds,
  and no file git tracks or would add holds the text of a key that is on this
  machine;
- **the readers**: ``cds.read_key`` and ``entsoe_key.read_key`` take one line from
  the key file and stop when the file is missing, malformed or tracked, and
  ``clean_error`` takes the key out of an error text.

No test prints a key, and no assertion message carries one: a failure names
files, never content.
"""

import fnmatch
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIENTS = {"copernicusAPI": "cds.py", "entsoeAPI": "entsoe_key.py"}
KEY_FILE = "API-key/API-key.txt"

#: What git may see inside a client folder, relative to it.
ALLOWED = ("*.py", "README.md", "requirements.txt", "API-key/README.md")

#: Names a key, a copy of one, or a by-product could have. All must be ignored.
MUST_BE_IGNORED = (
    KEY_FILE,
    "API-key/API-key.txt.bak",
    "API-key/API-key - Copy.txt",
    "API-key/key.txt",
    "API-key/old/API-key.txt",
    "API_key.txt",
    "key.txt",
    ".cdsapirc",
    ".env",
    ".fetch.lock",
    "pecd_fetch_log.csv",
    "2026-01-01-load.csv",
    "downloads/a.csv",
    "notes.md",
    "API-key.json",
)


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=120)


def _is_checkout():
    try:
        return _git("rev-parse", "--is-inside-work-tree").stdout.strip() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


needs_git = pytest.mark.skipif(not _is_checkout(), reason="not a git checkout, or git is not installed")


def _ignored(path):
    """Whether the ignore rules cover a path, tracked or not, existing or not."""
    return _git("check-ignore", "--no-index", "-q", path).returncode == 0


def _load(client):
    path = ROOT / client / CLIENTS[client]
    spec = importlib.util.spec_from_file_location(f"_api_client_{client}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_git
class TestIgnoreRules:
    @pytest.mark.parametrize("client", CLIENTS)
    @pytest.mark.parametrize("name", MUST_BE_IGNORED)
    def test_a_key_or_by_product_is_ignored(self, client, name):
        assert _ignored(f"{client}/{name}"), f"git would add {client}/{name}: the allowlist in .gitignore is open"

    @pytest.mark.parametrize("client", CLIENTS)
    @pytest.mark.parametrize("name", ("README.md", "requirements.txt", "API-key/README.md"))
    def test_readmes_and_requirements_are_visible(self, client, name):
        assert not _ignored(f"{client}/{name}")

    @pytest.mark.parametrize("client", CLIENTS)
    def test_the_scripts_are_visible(self, client):
        assert not _ignored(f"{client}/{CLIENTS[client]}")


@needs_git
class TestWhatGitHolds:
    @pytest.mark.parametrize("client", CLIENTS)
    def test_only_the_allowlisted_kinds_are_tracked(self, client):
        tracked = [line for line in _git("ls-files", "--", client).stdout.splitlines() if line]
        strangers = [
            path for path in tracked
            if not any(fnmatch.fnmatch(path[len(client) + 1:], pattern) and
                       ("/" not in path[len(client) + 1:] or pattern.startswith("API-key/"))
                       for pattern in ALLOWED)
        ]
        assert not strangers, f"tracked in {client}/ beyond scripts, READMEs and requirements.txt: {strangers}"

    @pytest.mark.parametrize("client", CLIENTS)
    def test_no_file_git_holds_or_would_add_carries_the_local_key(self, client):
        key_file = ROOT / client / KEY_FILE
        if not key_file.is_file():
            pytest.skip(f"no key file in {client}/ on this machine")
        lines = [line.strip() for line in key_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(lines) != 1 or len(lines[0]) < 8:
            pytest.skip(f"the key file in {client}/ is not one line holding a key")
        needle = lines[0].encode("utf-8")
        listed = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard").stdout.split("\0")
        carriers = []
        for name in listed:
            path = ROOT / name
            if not name or not path.is_file() or path.stat().st_size > 20_000_000:
                continue
            if needle in path.read_bytes():
                carriers.append(name)
        assert not carriers, (
            f"the key of {client}/ is written into {len(carriers)} file(s) git tracks or would add: {carriers}. "
            f"Take it out, and replace the key if any of them was ever pushed."
        )


class TestReaders:
    @pytest.mark.parametrize("client", CLIENTS)
    def test_reads_one_line_and_strips_it(self, client, tmp_path):
        module = _load(client)
        key_file = tmp_path / "API-key.txt"
        key_file.write_text("  abc-123-def  \n\n", encoding="utf-8")
        assert module.read_key(key_file) == "abc-123-def"

    @pytest.mark.parametrize("client", CLIENTS)
    def test_a_missing_file_says_where_the_key_goes(self, client, tmp_path):
        module = _load(client)
        with pytest.raises(module.KeyFileError, match="No key file"):
            module.read_key(tmp_path / "API-key.txt")

    @pytest.mark.parametrize("client", CLIENTS)
    @pytest.mark.parametrize("content", ("url: https://example.org\nkey: abc\n", "abc def\n", "\n\n"))
    def test_more_than_the_key_is_refused(self, client, tmp_path, content):
        module = _load(client)
        key_file = tmp_path / "API-key.txt"
        key_file.write_text(content, encoding="utf-8")
        with pytest.raises(module.KeyFileError, match="nothing else"):
            module.read_key(key_file)

    @pytest.mark.parametrize("client", CLIENTS)
    def test_a_tracked_key_file_is_refused(self, client, tmp_path, monkeypatch):
        module = _load(client)
        key_file = tmp_path / "API-key.txt"
        key_file.write_text("abc-123-def\n", encoding="utf-8")
        monkeypatch.setattr(module, "_tracked_by_git", lambda path: True)
        with pytest.raises(module.KeyFileError, match="tracked by git"):
            module.read_key(key_file)

    @pytest.mark.parametrize("client", CLIENTS)
    def test_the_refusals_never_quote_the_key(self, client, tmp_path, monkeypatch):
        module = _load(client)
        key_file = tmp_path / "API-key.txt"
        key_file.write_text("abc-123-def extra\n", encoding="utf-8")
        with pytest.raises(module.KeyFileError) as caught:
            module.read_key(key_file)
        assert "abc-123-def" not in str(caught.value)

    @pytest.mark.parametrize("client", CLIENTS)
    def test_clean_error_takes_the_key_out(self, client, tmp_path, monkeypatch):
        module = _load(client)
        key_file = tmp_path / "API-key.txt"
        key_file.write_text("abc-123-def\n", encoding="utf-8")
        monkeypatch.setattr(module, "KEY_FILE", key_file)
        text = module.clean_error(RuntimeError("403 for https://example.org/api?securityToken=abc-123-def&x=1"))
        assert "abc-123-def" not in text
        assert "***" in text

    @pytest.mark.parametrize("client", CLIENTS)
    def test_clean_error_works_without_a_key_file(self, client, tmp_path, monkeypatch):
        module = _load(client)
        monkeypatch.setattr(module, "KEY_FILE", tmp_path / "absent.txt")
        assert "boom" in module.clean_error(RuntimeError("boom"))

    @pytest.mark.parametrize("client", CLIENTS)
    def test_the_key_file_is_next_to_the_module(self, client):
        module = _load(client)
        assert module.KEY_FILE == ROOT / client / "API-key" / "API-key.txt"
