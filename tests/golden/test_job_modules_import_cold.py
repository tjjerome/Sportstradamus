"""Each cron job's module, and each pillar module the jobs reach, imports in a fresh interpreter.

The CLI imports a job's module on use, so a module that loads only after some other one (a
circular import a luckier import order hides) fails the job and no in-process test.
"""

import subprocess
import sys
from pathlib import Path

import pytest

# A fresh interpreter per module costs 2-8 s each.
pytestmark = pytest.mark.slow

_DASHBOARD = Path(__file__).resolve().parents[2] / "src/sportstradamus/dashboard/app.py"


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


# torch and the training command cost a serving process about 2.5 s of import and train nothing.
@pytest.mark.parametrize(
    "load",
    [
        "import sportstradamus.prediction.cli",
        "import sportstradamus.nightly",
        # Run as Streamlit serves it: 1.69 refuses a page that a bare import builds.
        "from streamlit.testing.v1 import AppTest;"
        f" AppTest.from_file(r'{_DASHBOARD}', default_timeout=30).run()",
    ],
    ids=["prediction", "nightly", "dashboard"],
)
def test_a_process_that_never_trains_loads_neither_torch_nor_the_training_command(load):
    training_stack = {"torch", "lightgbmlss", "sportstradamus.training.cli"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; {load}; print(sorted({training_stack} & set(sys.modules)))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.splitlines()[-1] == "[]"


def test_importing_the_training_command_silences_nothing():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import warnings, numpy, sportstradamus.training.cli;"
            "print([f[0] for f in warnings.filters if f[2] is UserWarning and f[1] is None],"
            " numpy.geterr()['divide'], numpy.geterr()['invalid'])",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.splitlines()[-1] == "[] warn warn"


def test_every_job_gets_a_stack_when_a_native_library_kills_it():
    """Also where something has swapped ``sys.stderr`` for a stream with no file descriptor (a
    test runner's capture, a notebook) before the first import: the stack goes to the real one."""
    for before_import in ("", "import io, sys; sys.stderr = io.StringIO(); "):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"{before_import}import faulthandler, sportstradamus.cli;"
                " print(faulthandler.is_enabled())",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert result.stdout.splitlines()[-1] == "True"
