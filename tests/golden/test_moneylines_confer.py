"""``confer``'s stages: a failed one does not stop the rest, a budget skip is no failure, and a
due ledger slot commits after the fetches, never from a fixture run."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from click.testing import CliRunner

from sportstradamus import moneylines
from sportstradamus.helpers.stages import DEADLINE_ENV


class _FakeArchive:
    def __init__(self):
        self.writes = 0

    def write(self):
        self.writes += 1


def _wire(monkeypatch, tmp_path, admission, slot=None):
    """Stub confer's collaborators; return its archive and the ledger slots it committed."""
    # get_logger writes its logs/ under the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    archive = _FakeArchive()
    committed = []
    monkeypatch.setattr(moneylines, "_resolve_broad_run_leagues", lambda keys, log: admission)
    monkeypatch.setattr(moneylines, "Archive", lambda: archive)
    monkeypatch.setattr(moneylines, "get_moneylines", lambda archive, keys, leagues: archive)
    monkeypatch.setattr(moneylines, "get_props", lambda archive, *args, **kwargs: archive)
    # confer imports the ledger when it reaches the slot, so a stand-in module serves it.
    ledger = SimpleNamespace(due_slot=lambda now: slot, commit_slot=committed.append)
    monkeypatch.setitem(sys.modules, "sportstradamus.strategies.ledger", ledger)
    return archive, committed


def _ended(output):
    """``(status, name)`` of each stage as it ended, in order."""
    lines = [line.split("\t") for line in output.splitlines() if line.startswith("STAGE\t")]
    return [(status, name) for _, status, name, *_ in lines if status != "start"]


def test_a_failed_game_lines_stage_still_fetches_and_archives_the_props(
    monkeypatch, tmp_path
) -> None:
    archive, _ = _wire(monkeypatch, tmp_path, admission=(None, None, False))

    def _down(archive, keys, leagues):
        raise RuntimeError("odds api down")

    monkeypatch.setattr(moneylines, "get_moneylines", _down)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 1
    assert _ended(result.output) == [
        ("ok", "governor"),
        ("fail", "game lines"),
        ("ok", "archive write"),
        ("ok", "props"),
        ("ok", "archive write props"),
    ]
    assert archive.writes == 2


def test_a_budget_skip_exits_clean_and_still_commits_the_due_ledger_slot(
    monkeypatch, tmp_path
) -> None:
    _, committed = _wire(monkeypatch, tmp_path, admission=(None, None, True), slot="morning")

    def _no_archive():
        raise AssertionError("a budget skip opened the archive")

    monkeypatch.setattr(moneylines, "Archive", _no_archive)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 0, result.output
    assert _ended(result.output) == [("ok", "governor"), ("ok", "ledger morning")]
    assert committed == ["morning"]


def test_a_failed_governor_skips_the_fetches_and_fails_the_job(monkeypatch, tmp_path) -> None:
    _, committed = _wire(monkeypatch, tmp_path, admission=None, slot="afternoon")

    def _probe_down(keys, log):
        raise RuntimeError("sports index unreachable")

    monkeypatch.setattr(moneylines, "_resolve_broad_run_leagues", _probe_down)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 1
    assert _ended(result.output) == [
        ("fail", "governor"),
        ("skip", "game lines"),
        ("ok", "archive write"),
        ("skip", "props"),
        ("ok", "archive write props"),
        ("ok", "ledger afternoon"),
    ]
    assert committed == ["afternoon"]


def test_a_fixture_run_fetches_props_only_and_commits_no_ledger_slot(monkeypatch, tmp_path) -> None:
    _, committed = _wire(monkeypatch, tmp_path, admission=None, slot="afternoon")

    result = CliRunner().invoke(moneylines.confer, ["--fixture-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert _ended(result.output) == [("ok", "props"), ("ok", "archive write props")]
    assert committed == []
