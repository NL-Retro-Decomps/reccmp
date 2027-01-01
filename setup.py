import re
import subprocess
from pathlib import Path

from setuptools import setup

HERE = Path(__file__).resolve().parent


def get_version() -> str:
    """The version of reccmp, with the commit behind it: 0.1.9+g3c83dfb00998.
    pip only replaces an installed package by one with another version, and the
    projects that use this fork install a commit of it."""
    text = (HERE / "reccmp" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^VERSION = "([^"]+)"', text, flags=re.MULTILINE)
    assert match is not None
    version = match.group(1)
    # Not the commit of another repository that this folder happens to be in.
    if not (HERE / ".git").exists():
        return version
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=HERE,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return version
    return f"{version}+g{commit}"


setup(version=get_version())
