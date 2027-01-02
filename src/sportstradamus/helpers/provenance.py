"""Code-version provenance for stamping training artifacts."""

from __future__ import annotations

import subprocess
from pathlib import Path


def git_sha() -> str:
    """Return the short git SHA of this code's HEAD, or ``"unknown"`` outside a repo.

    Asked in the package's own folder, not the process's: a job started from anywhere else
    stamped "unknown".
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=Path(__file__).parent,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"
