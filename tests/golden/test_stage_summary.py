"""A job's Healthchecks ping opens with the stages that failed, were skipped or never ended.

``scripts/stage_summary.sh`` reads the STAGE lines ``helpers/stages.py`` prints, and
``scripts/run_job.sh`` puts its summary first in the ping body.
"""

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from sportstradamus.helpers.stages import DEADLINE_ENV, Stages

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _summary(log: str) -> list[str]:
    result = subprocess.run(
        ["bash", SCRIPTS / "stage_summary.sh"],
        input=log,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_the_summary_names_failed_skipped_unfinished_and_slowest_stages():
    log = (
        "STAGE\tstart\tload NBA\t\t\n"
        "STAGE\tok\tload NBA\t12\t\n"
        "STAGE\tstart\tscore Underdog\t\t\n"
        # tqdm redraws with carriage returns, so a STAGE line can follow a bar frame.
        "\r 50%|##| 5/10 [00:01<00:01, 3.2it/s]STAGE\tfail\tscore Underdog\t630\tKeyError: 'x'\n"
        "STAGE\tskip\tentries Underdog\t\tneeds score Underdog\n"
        "STAGE\tstart\thistory\t\t\n"
        "Traceback (most recent call last):\n"
    )

    assert _summary(log) == [
        "failed: score Underdog (KeyError: 'x')",
        "skipped: entries Underdog (needs score Underdog)",
        "unfinished: history",
        "slowest: score Underdog 630s, load NBA 12s",
    ]


def test_a_log_without_stages_has_no_summary():
    assert _summary("plain output\n") == []


def _missing_actual():
    raise KeyError("Actual")


def test_the_summary_reads_what_the_stage_runner_prints(monkeypatch, capsys):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    stages = Stages("job")
    stages.run("grade history", _missing_actual)
    stages.run("live gap", lambda: None, needs=["grade history"])

    assert _summary(capsys.readouterr().out)[:2] == [
        "failed: grade history (KeyError: 'Actual')",
        "skipped: live gap (needs grade history)",
    ]


@pytest.fixture
def fake_box(tmp_path, monkeypatch):
    """run_job.sh with stand-in poetry and curl on PATH: the job prints FAKE_LOG and exits FAKE_EXIT."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "poetry").write_text(
        '#!/usr/bin/env bash\nprintf "deadline=%s\\n" "$SPORTSTRADAMUS_JOB_DEADLINE"\n'
        'printf "%b" "$FAKE_LOG"\nexit "$FAKE_EXIT"\n'
    )
    (bin_dir / "curl").write_text(
        '#!/usr/bin/env bash\nn=$(ls "$PINGS" | wc -l)\n{ printf "%s\\n" "${@: -1}"; cat; } > "$PINGS/$n"\n'
    )
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    (tmp_path / "pings").mkdir()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PINGS": str(tmp_path / "pings"),
        "GIT_PULL": "0",
        "LOG_DIR": str(tmp_path / "logs"),
        "LOCK_DIR": str(tmp_path),
        "SPORTSTRADAMUS_DIR": str(tmp_path),
        "HEALTHCHECK_URL_PROPHECIZE": "https://hc.invalid/check",
    }

    def run(fake_log: str, fake_exit: int) -> tuple[int, str, str]:
        result = subprocess.run(
            ["bash", SCRIPTS / "run_job.sh", "prophecize"],
            env={**env, "FAKE_LOG": fake_log, "FAKE_EXIT": str(fake_exit)},
            check=False,
        )
        final_ping = (tmp_path / "pings" / "1").read_text()
        return result.returncode, final_ping, (tmp_path / "logs" / "prophecize.log").read_text()

    return run


@pytest.mark.parametrize(
    ("fake_log", "fake_exit", "url_suffix", "status", "summary_line"),
    [
        (
            "STAGE\\tstart\\tpublish\\t\\t\\nSTAGE\\tok\\tpublish\\t5\\t\\n",
            0,
            "/check?",
            "ok",
            "slowest: publish 5s",
        ),
        (
            "STAGE\\tstart\\tscore Sleeper\\t\\t\\nSTAGE\\tfail\\tscore Sleeper\\t9\\tKeyError: 'x'\\n",
            1,
            "/check/fail?",
            "fail",
            "failed: score Sleeper (KeyError: 'x')",
        ),
        ("STAGE\\tstart\\thistory\\t\\t\\n", 124, "/check/fail?", "killed", "unfinished: history"),
    ],
)
def test_the_ping_opens_with_the_verdict_and_the_stage_summary(
    fake_box, fake_log, fake_exit, url_suffix, status, summary_line
):
    returncode, ping, log = fake_box(fake_log, fake_exit)

    url, verdict, summary = ping.splitlines()[:3]
    assert returncode == fake_exit
    assert url_suffix in url
    assert "job=prophecize host=" in verdict
    assert f"status={status} " in verdict
    assert "limit=1200s" in verdict
    assert summary == summary_line
    deadline = int(re.search(r"deadline=(\d+)", log).group(1))
    assert abs(deadline - time.time() - 1200) < 60
