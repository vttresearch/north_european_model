"""The one place the ENTSO-E key is read, and the clients built with it.

The key is one line in API-key/API-key.txt next to this file. It is private: nothing here prints it, clean_error
scrubs it from error text, and read_key refuses a key file that git tracks. README.md says how to get a key.

Every query script in this folder starts with

    import entsoe_key
    client = entsoe_key.pandas_client()

and reports errors through entsoe_key.clean_error, because the transparency platform takes the key as part of the
request address, so an error message can carry it.
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY_FILE = HERE / "API-key" / "API-key.txt"


class KeyFileError(RuntimeError):
    """The key file is missing, malformed, or tracked by git."""


def _tracked_by_git(path):
    """Whether git tracks the file. False when git is absent or the folder is not a checkout."""
    try:
        done = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=path.parent,
                              capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def read_key(path=None):
    """The key from the key file: one line and nothing else. Stops if the file is missing, malformed or in git."""
    path = Path(path) if path else KEY_FILE
    if not path.is_file():
        raise KeyFileError(f"No key file at {path}. README.md next to entsoe_key.py says how to get a key; "
                           f"save it there as one line.")
    if _tracked_by_git(path):
        raise KeyFileError(f"{path} is tracked by git, and a key must never be. Take it out of the index with "
                           f"'git rm --cached \"{path}\"', and replace the key if it was ever pushed.")
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) != 1 or any(c.isspace() for c in lines[0]):
        raise KeyFileError(f"{path} must hold the key and nothing else, on one line.")
    return lines[0]


def clean_error(e):
    """An error as one short line, with the key taken out of it."""
    text = f"{type(e).__name__}: {e}"
    if isinstance(e, KeyFileError):
        return text[:400]
    try:
        text = text.replace(read_key(), "***")
    except KeyFileError:
        pass
    return text[:300]


def pandas_client(**kwargs):
    """entsoe-py's EntsoePandasClient with the key from the key file. kwargs go to the client, e.g. retry_count."""
    from entsoe import EntsoePandasClient
    return EntsoePandasClient(api_key=read_key(), **kwargs)


def raw_client(**kwargs):
    """entsoe-py's EntsoeRawClient with the key from the key file."""
    from entsoe import EntsoeRawClient
    return EntsoeRawClient(api_key=read_key(), **kwargs)
