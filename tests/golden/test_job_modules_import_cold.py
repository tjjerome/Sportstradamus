"""Each cron job's command module imports in a fresh interpreter.

The CLI imports a job's module on use, so a module that loads only after some other one (a
circular import a luckier import order hides) fails the job and no in-process test.
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "sportstradamus.prediction.cli",
        "sportstradamus.moneylines",
        "sportstradamus.training.cli",
        "sportstradamus.nightly",
    ],
)
def test_a_jobs_module_imports_on_its_own(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr[-2000:]
