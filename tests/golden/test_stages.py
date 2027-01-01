"""The stage runner keeps a job going past a failed stage and names it in the job log.

A job's Healthchecks ping opens with the stages that failed, were skipped or never ended:
``scripts/stage_summary.sh`` reads the STAGE lines ``helpers/stages.py`` prints, and
``scripts/run_job.sh`` puts its summary first in the ping body.
"""

import os
import re
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from sportstradamus.helpers import stages as stages_module
from sportstradamus.helpers.locks import ARCHIVE_LOCK_FILE, LOCK_DIR_ENV
from sportstradamus.helpers.stages import DEADLINE_ENV, Stages


def _boom():
    raise ValueError("bad\tinput\nsecond line")


def _stage_lines(capsys):
    return [line.split("\t") for line in capsys.readouterr().out.splitlines()]


def test_a_failed_stage_is_logged_and_the_next_still_runs(monkeypatch, capsys):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    stages = Stages("job")

    assert stages.run("a", _boom) is None
    assert stages.run("b", lambda x: x + 1, 1) == 2

    assert stages.failed == {"a": "ValueError: bad\tinput\nsecond line"}
    assert _stage_lines(capsys) == [
        ["STAGE", "start", "a", "", ""],
        ["STAGE", "fail", "a", "0", "ValueError: bad input second line"],
        ["STAGE", "start", "b", "", ""],
        ["STAGE", "ok", "b", "0", ""],
    ]


def test_a_stage_whose_needs_failed_or_were_skipped_is_skipped(monkeypatch, capsys):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    stages = Stages("job")
    stages.run("a", _boom)
    ran = []

    stages.run("b", ran.append, "b", needs=["a"])
    stages.run("c", ran.append, "c", needs=["b"])

    assert ran == []
    assert stages.skipped == {"b": "needs a", "c": "needs b"}


def test_only_past_the_deadline_is_an_optional_stage_dropped(monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    assert Stages("job").run("extra", lambda: 1, optional=True) == 1

    monkeypatch.setenv(DEADLINE_ENV, str(time.time() - 1))
    stages = Stages("job")

    assert stages.run("extra", lambda: 1, optional=True) is None
    assert stages.run("core", lambda: 2) == 2
    assert stages.skipped == {"extra": "past the job's time limit"}


def test_a_due_stage_runs_once_per_scheduled_date_unless_it_failed(monkeypatch, tmp_path):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    monkeypatch.setattr(stages_module, "STAGE_STAMPS_PATH", tmp_path / "stamps.json")
    today = date.today()
    ran = []

    Stages("job").run_due("weekly", today - timedelta(days=7), ran.append, "first sight")
    Stages("job").run_due("weekly", today, ran.append, "due")
    Stages("job").run_due("weekly", today, ran.append, "again")

    Stages("job").run_due("monthly", today - timedelta(days=30), ran.append, "first sight")
    Stages("job").run_due("monthly", today, _boom)
    Stages("job").run_due("monthly", today, ran.append, "retried")

    assert ran == ["due", "retried"]


def test_finish_exits_1_only_when_a_stage_failed_or_was_skipped(monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    clean = Stages("job")
    clean.run("a", lambda: None)
    clean.finish()

    broken = Stages("job")
    broken.run("a", _boom)
    with pytest.raises(SystemExit) as exit_info:
        broken.finish()
    assert exit_info.value.code == 1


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
        "\r 80%|##| 8/10 [00:02<00:01, 3.2it/s]NOTE\t2 captures not written: NBA lineup, MLB weather\n"
        "STAGE\tstart\thistory\t\t\n"
        "Traceback (most recent call last):\n"
    )

    assert _summary(log) == [
        "failed: score Underdog (KeyError: 'x')",
        "skipped: entries Underdog (needs score Underdog)",
        "unfinished: history",
        "notes: 2 captures not written: NBA lineup, MLB weather",
        "slowest: score Underdog 630s, load NBA 12s",
    ]


def test_the_summary_keeps_the_first_notes_and_counts_the_rest():
    """meditate's ship-gate table is a note per row: the ping names it, the log holds it."""
    log = "".join(f"NOTE\t| NFL market {row} | g4 |\n" for row in range(1, 8))

    assert _summary("NOTE\tSHIP-GATE WARNINGS\nNOTE\t\n" + log) == [
        "notes: SHIP-GATE WARNINGS; | NFL market 1 | g4 |; | NFL market 2 | g4 |; and 5 more"
    ]


def test_the_plan_and_progress_lines_leave_the_summary_alone_and_the_notes_join_it(capsys):
    stages_module.plan("train NFL tds")
    stages_module.progress("hyperparameter search", 12, 150, 300.0)
    stages_module.progress("matrix")
    stages_module.note("SHIP-GATE WARNINGS\n| cell |")
    out = capsys.readouterr().out

    assert [line.split("\t") for line in out.splitlines()] == [
        ["PLAN", "train NFL tds"],
        ["PROGRESS", "hyperparameter search", "12", "150", "300"],
        ["PROGRESS", "matrix", "", "", ""],
        ["NOTE", "SHIP-GATE WARNINGS"],
        ["NOTE", "| cell |"],
    ]
    assert _summary(out + "STAGE\tstart\ta\t\t\nSTAGE\tok\ta\t3\t\n") == [
        "notes: SHIP-GATE WARNINGS; | cell |",
        "slowest: a 3s",
    ]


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
        LOCK_DIR_ENV: str(tmp_path),
        "SPORTSTRADAMUS_DIR": str(tmp_path),
        "HEALTHCHECK_URL_PROPHECIZE": "https://hc.invalid/check",
    }

    def run(fake_log: str, fake_exit: int) -> tuple[int, str, str]:
        for ping in (tmp_path / "pings").iterdir():
            ping.unlink()
        (tmp_path / "logs" / "prophecize.log").unlink(missing_ok=True)
        result = subprocess.run(
            ["bash", SCRIPTS / "run_job.sh", "prophecize"],
            env={**env, "FAKE_LOG": fake_log, "FAKE_EXIT": str(fake_exit)},
            check=False,
        )
        final_ping = (tmp_path / "pings" / "1").read_text()
        return result.returncode, final_ping, (tmp_path / "logs" / "prophecize.log").read_text()

    return run


def test_the_ping_opens_with_the_verdict_and_the_stage_summary(fake_box):
    cases = [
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
    ]
    for fake_log, fake_exit, url_suffix, status, summary_line in cases:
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


def test_the_shell_takes_its_locks_in_the_folder_python_takes_its_own(fake_box, tmp_path):
    """Under two variable names, setting one left the shell and Python locking different files."""
    fake_box("", 0)

    assert (tmp_path / Path(ARCHIVE_LOCK_FILE).name).exists()
    assert (tmp_path / "sportstradamus-prophecize.lock").exists()


def test_the_ping_blanks_an_api_key_a_failed_request_left_in_the_log(fake_box):
    """A requests error names its URL, query string and all, and the ping goes to a third party."""
    error = "ConnectionError: Max retries exceeded with url: /v4/sports?apiKey=s3cret&regions=us"
    fake_log = (
        f"STAGE\\tstart\\todds\\t\\t\\nSTAGE\\tfail\\todds\\t2\\t{error}\\n"
        "GET https://proxy.invalid/headers?api_key=0ther failed\\n"
    )

    _, ping, log = fake_box(fake_log, 1)

    assert "s3cret" in log
    assert "s3cret" not in ping
    assert "0ther" not in ping
    assert "/v4/sports?apiKey=***&regions=us" in ping
