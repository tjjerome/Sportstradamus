"""Each cron job's module, and each pillar module the jobs reach, imports in a fresh interpreter.

The CLI imports a job's module on use, so a module that loads only after some other one (a
circular import a luckier import order hides) fails the job and no in-process test.
"""

import subprocess
import sys

import pytest

# A fresh interpreter per module costs 2-8 s each.
pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "module",
    [
        "sportstradamus.prediction.cli",
        "sportstradamus.moneylines",
        "sportstradamus.training.cli",
        "sportstradamus.nightly",
        "sportstradamus.upkeep",
        "sportstradamus.strategies.ledger",
        "sportstradamus.helpers.stages",
        "sportstradamus.model.model_prob",
        "sportstradamus.model.serve",
        "sportstradamus.blend.ev_stamp",
        "sportstradamus.simulation",
    ],
)
def test_a_jobs_module_imports_on_its_own(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr[-2000:]
