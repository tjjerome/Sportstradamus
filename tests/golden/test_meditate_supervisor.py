"""meditate's live view and its --sync round trip.

The view reads the job log the training child writes (``training/monitor.py``); the supervisor
pulls from prod, runs the child, and pushes by the owner's policy: a clean run pushes, a run with
failed stages asks, a crash never pushes (``training/supervisor.py``).
"""

import sys
from pathlib import Path

from click.testing import CliRunner
from rich.console import Console

from sportstradamus.training import supervisor
from sportstradamus.training.cli import meditate
from sportstradamus.training.monitor import RunState, stage_history

LOG = "\n".join(
    [
        "PLAN\tupdate NFL",
        "PLAN\ttrain NFL rushing yards",
        "PLAN\ttrain NFL receptions",
        "PLAN\ttrain NFL tds",
        "STAGE\tstart\tupdate NFL\t\t",
        "Updating NFL games: 40%|####      | 4/10 [00:02<00:03, 2.0it/s]\r",
        "STAGE\tok\tupdate NFL\t181\t",
        "STAGE\tstart\ttrain NFL rushing yards\t\t",
        "STAGE\tok\ttrain NFL rushing yards\t390\t",
        "WARNING sportstradamus.training.fit_diagnostics: no authentic book evidence",
        "STAGE\tstart\ttrain NFL receptions\t\t",
        "STAGE\tfail\ttrain NFL receptions\t12\tKeyError: 'Platform'",
        "STAGE\tstart\ttrain NFL tds\t\t",
        "PROGRESS\thyperparameter search\t12\t150\t300",
        "NOTE\tSHIP-GATE WARNINGS",
        "",
    ]
)


def _render(state: RunState) -> str:
    console = Console(record=True, width=110, color_system=None)
    console.print(state)
    return console.export_text()


def test_the_view_shows_progress_the_running_step_failures_and_an_eta(tmp_path):
    state = RunState("NFL", tmp_path / "meditate.log")
    state.phase("train", "running")
    # The log arrives in pieces, a line cut mid-write among them.
    state.feed(LOG[:100])
    state.feed(LOG[100:])

    shown = _render(state)

    assert "2/3" in shown
    assert "1 failed" in shown
    assert "update NFL 3m01s" in shown
    assert "▸ tds" in shown
    assert "hyperparameter search trial 12" in shown
    assert "5m00s" in shown
    assert "KeyError: 'Platform'" in shown
    assert "ETA" in shown
    assert "warnings 1" in shown
    assert state.notes == ["SHIP-GATE WARNINGS"]


def test_the_eta_reads_each_stage_median_over_the_last_runs(tmp_path):
    log = tmp_path / "meditate.log"
    runs = [("train NFL tds", secs) for secs in (100, 300, 200, 250)]
    log.write_text(
        "".join(f"[t] START job=meditate\nSTAGE\tok\t{name}\t{secs}\t\n" for name, secs in runs)
    )

    # The oldest of the four runs falls outside the last three.
    assert stage_history(log, log.stat().st_size) == {"train NFL tds": 250}


def _fake_run(codes, calls):
    def run(cmd, log_path, on_text):
        kind = next((k for k in ("sync_from_prod", "sync_to_prod") if k in " ".join(cmd)), "train")
        calls.append((kind, cmd))
        if kind == "train":
            on_text(
                "STAGE\tstart\ttrain NFL tds\t\t\nSTAGE\tfail\ttrain NFL tds\t3\tValueError: x\n"
            )
        return codes[kind]

    return run


def test_sync_pulls_trains_and_pushes_by_the_owners_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor, "LOGS", tmp_path)
    cases = [
        # (pull, train, answer, kinds run, exit code)
        (1, 0, "", ["sync_from_prod"], 1),
        (0, 0, "", ["sync_from_prod", "train", "sync_to_prod"], 0),
        (0, 1, "n\n", ["sync_from_prod", "train"], 1),
        (0, 1, "y\n", ["sync_from_prod", "train", "sync_to_prod"], 1),
        (0, 1, "", ["sync_from_prod", "train"], 1),
        (0, 134, "", ["sync_from_prod", "train"], 134),
    ]
    for pull, train, answer, kinds, exit_code in cases:
        calls = []
        codes = {"sync_from_prod": pull, "train": train, "sync_to_prod": 0}
        monkeypatch.setattr(supervisor, "run_child", _fake_run(codes, calls))

        result = CliRunner().invoke(
            meditate, ["--sync", "--league", "NFL", "--force"], input=answer
        )

        assert [kind for kind, _ in calls] == kinds, (pull, train, answer, result.output)
        assert result.exit_code == exit_code, result.output
        commands = dict(calls)
        if "train" in commands:
            child = commands["train"]
            assert child[-4:] == ["--plain", "--force", "--league", "NFL"]
            assert "--sync" not in child
        if "sync_to_prod" in commands:
            assert commands["sync_to_prod"][1:] == ["--league", "NFL"]
            assert Path(commands["sync_to_prod"][0]).name == "sync_to_prod.sh"


def test_child_output_reaches_the_log_and_the_view(tmp_path):
    """A captured child appends to the log after what it held, and the view sees only the new text."""
    log_path = tmp_path / "meditate.log"
    log_path.write_text("earlier run\n")
    seen = []

    code = supervisor.run_child(
        [sys.executable, "-c", "import sys; print('trained'); sys.exit(3)"], log_path, seen.append
    )

    assert code == 3
    assert "".join(seen) == "trained\n"
    assert log_path.read_text() == "earlier run\ntrained\n"
