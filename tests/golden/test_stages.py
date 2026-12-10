"""The stage runner keeps a job going past a failed stage and names it in the job log."""

import time
from datetime import date, timedelta

import pytest

from sportstradamus.helpers import stages as stages_module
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


def test_past_the_deadline_only_core_stages_run(monkeypatch):
    monkeypatch.setenv(DEADLINE_ENV, str(time.time() - 1))
    stages = Stages("job")

    assert stages.run("extra", lambda: 1, optional=True) is None
    assert stages.run("core", lambda: 2) == 2
    assert stages.skipped == {"extra": "past the job's time limit"}


def test_without_a_deadline_an_optional_stage_runs(monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)

    assert Stages("job").run("extra", lambda: 1, optional=True) == 1


def test_a_due_stage_runs_once_per_scheduled_date(monkeypatch, tmp_path):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    monkeypatch.setattr(stages_module, "STAGE_STAMPS_PATH", tmp_path / "stamps.json")
    today = date.today()
    ran = []

    Stages("job").run_due("weekly", today - timedelta(days=7), ran.append, "first sight")
    Stages("job").run_due("weekly", today, ran.append, "due")
    Stages("job").run_due("weekly", today, ran.append, "again")

    assert ran == ["due"]


def test_a_failed_due_stage_runs_again_next_time(monkeypatch, tmp_path):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    monkeypatch.setattr(stages_module, "STAGE_STAMPS_PATH", tmp_path / "stamps.json")
    today = date.today()
    ran = []

    Stages("job").run_due("weekly", today - timedelta(days=7), ran.append, "first sight")
    Stages("job").run_due("weekly", today, _boom)
    Stages("job").run_due("weekly", today, ran.append, "retried")

    assert ran == ["retried"]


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
