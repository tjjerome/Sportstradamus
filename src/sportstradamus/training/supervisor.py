"""Run meditate as a child process under a live view, with the prod pull and push around it.

``meditate`` in a terminal, or with ``--sync``, lands here. The training itself is the same
command re-run with ``--plain``; in a terminal its output goes to ``logs/meditate.log`` and
``training/monitor.py`` draws the run from that log. ``--sync`` pulls production's data first
(``scripts/sync_from_prod.sh``; a failed pull trains nothing) and pushes the results after
(``scripts/sync_to_prod.sh``): a clean run pushes, a run with failed or skipped stages asks,
and a crash or Ctrl+C never pushes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import click
from click.core import ParameterSource
from rich.console import Console
from rich.live import Live

from sportstradamus.training.monitor import RunState, stage_history

REPO = Path(__file__).resolve().parents[3]
LOGS = REPO / "logs"
SCRIPTS = REPO / "scripts"
# The dev cron's own lock for the weekly pull: a run that meets the cron's pull waits for it.
PULL_LOCK = "/tmp/sportstradamus-sync-from-prod.lock"  # noqa: S108 - the lock cron's sync also takes
# Two hours: the cron line's own bound on a pull, prod's archive flock included.
PULL_WAIT_S = 7200
# How long a training child gets to exit on Ctrl+C before it is terminated.
STOP_GRACE_S = 60
# Redraws a second; also how often the log is read.
REFRESH_HZ = 4
# Characters of the pull's current step the view shows: one row's worth beside the phase name.
STEP_CHARS = 70
# Slowest stages named in the closing summary, as stage_summary.sh names them in a ping.
SLOWEST = 5
# meditate's exit code when the run finished but a stage failed or was skipped (Stages.finish).
STAGES_FAILED = 1


def child_args(ctx: click.Context) -> list[str]:
    """The options this run was given on its command line, as flags, without ``--sync``."""
    args = []
    for param in ctx.command.params:
        if param.name in ("sync", "plain") or not isinstance(param, click.Option):
            continue
        if ctx.get_parameter_source(param.name) is not ParameterSource.COMMANDLINE:
            continue
        value = ctx.params[param.name]
        if param.is_flag:
            args.append(param.opts[0] if value else param.secondary_opts[0])
        else:
            args += [param.opts[0], str(value)]
    return args


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_child(cmd: list[str], log_path: Path | None, on_text: Callable[[str], None]) -> int:
    """Run ``cmd`` to its end, appending its output to ``log_path`` and handing new text to
    ``on_text`` every tick; with no log, its output goes to this terminal.

    Ctrl+C reaches the child too (one process group); it gets ``STOP_GRACE_S`` to exit.
    """
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if log_path is None:
        proc = subprocess.Popen(cmd, env=env)
        return _wait(proc, lambda: on_text(""))
    # The child writes ``log``; ``reader`` follows it from where the log stood at the start.
    with open(log_path, "ab") as log, open(log_path, "rb") as reader:
        reader.seek(0, os.SEEK_END)

        def drain() -> None:
            on_text(reader.read().decode(errors="replace"))

        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)
        try:
            return _wait(proc, drain)
        finally:
            drain()


def _wait(proc: subprocess.Popen, tick: Callable[[], None]) -> int:
    """Call ``tick`` every refresh until ``proc`` exits; its exit code."""
    try:
        while proc.poll() is None:
            tick()
            time.sleep(1 / REFRESH_HZ)
    except KeyboardInterrupt:
        try:
            proc.wait(STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
        raise
    return proc.returncode


def _scope(league: str, market: str | None, sync: bool) -> str:
    scope = "All leagues" if league == "All" else league
    return scope + (f" · {market}" if market else "") + (" · sync" if sync else "")


def supervise(ctx: click.Context, *, league: str, market: str | None, sync: bool) -> int:
    """Run this meditate under a live view with the ``--sync`` phases; its exit code.

    In a terminal the child's output goes to ``logs/meditate.log``; elsewhere (``run_job.sh``)
    it goes where this process's does, and the view prints once, at the end.
    """
    argv = [sys.executable, "-m", "sportstradamus", "meditate", "--plain", *child_args(ctx)]
    state = _new_state(_scope(league, market, sync), sync)
    console = Console()
    log_path = state.log_path if console.is_terminal else None
    code, interrupted = None, False
    with Live(state, console=console, auto_refresh=False) as view:
        try:
            if not sync or _pull(state, console.is_terminal, view.refresh):
                code = _train(state, argv, log_path, view.refresh)
        except KeyboardInterrupt:
            interrupted = True
    if code is None and not interrupted:
        console.print(f"[red]pull from prod failed; nothing trained.[/red] log: {LOGS}")
        return 1
    _summary(console, state, code, interrupted)
    return _finish(console, state, code, interrupted, league=league, sync=sync)


def _finish(console, state, code, interrupted, *, league: str, sync: bool) -> int:
    """Push by the policy when ``--sync`` asked for it; the run's exit code."""
    if sync and _should_push(console, state, code, interrupted):
        return _push(console, league) or code
    return 1 if interrupted else code


def _new_state(scope: str, sync: bool) -> RunState:
    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / "meditate.log"
    before = log_path.stat().st_size if log_path.is_file() else 0
    state = RunState(scope, log_path, stage_history(log_path, before))
    for phase in ["sync from prod", "train", "sync to prod"] if sync else ["train"]:
        state.phase(phase)
    return state


def _pull(state: RunState, capture: bool, tick: Callable[[], None]) -> bool:
    state.phase("sync from prod", "running")
    cmd = ["flock", "-w", str(PULL_WAIT_S), PULL_LOCK, str(SCRIPTS / "sync_from_prod.sh")]
    log_path = LOGS / "sync_from_prod.log"
    if capture:
        with open(log_path, "a") as log:
            log.write(f"start {_stamp()}\n")

    def show_step(text: str) -> None:
        steps = [line for line in text.splitlines() if line.startswith(("+ ", ">> "))]
        if steps:
            state.phase("sync from prod", "running", steps[-1][:STEP_CHARS])
        tick()

    code = run_child(cmd, log_path if capture else None, show_step)
    if capture:
        with open(log_path, "a") as log:
            log.write(f"exit={code}\n")
    state.phase("sync from prod", "ok" if code == 0 else "fail", f"exit {code}, see {log_path}")
    tick()
    return code == 0


def _train(state: RunState, argv: list[str], log_path: Path | None, tick) -> int:
    state.phase("train", "running")
    start = time.time()
    if log_path:
        with open(log_path, "a") as log:
            log.write(f"[{_stamp()}] START job=meditate cmd={' '.join(argv)}\n")

    def fold(text: str) -> None:
        state.feed(text)
        tick()

    code = run_child(argv, log_path, fold)
    if log_path:
        verdict = "OK" if code == 0 else "FAIL"
        with open(log_path, "a") as log:
            log.write(
                f"[{_stamp()}] {verdict} job=meditate duration={round(time.time() - start)}s exit={code}\n"
            )
    state.phase("train", "ok" if code == 0 else "fail")
    tick()
    return code


def _summary(console: Console, state: RunState, code: int | None, interrupted: bool) -> None:
    trained = [s for s in state.stages.values() if s.name.startswith("train ")]
    counts = {status: sum(s.status == status for s in trained) for status in ("ok", "fail", "skip")}
    verdict = "interrupted" if interrupted else ("finished" if code == 0 else f"exit {code}")
    console.rule(f"meditate {verdict}")
    console.print(
        f"cells: {counts['ok']} trained, {counts['fail']} failed, {counts['skip']} skipped"
    )
    slowest = sorted((s for s in state.stages.values() if s.secs), key=lambda s: -s.secs)[:SLOWEST]
    if slowest:
        console.print("slowest: " + ", ".join(f"{s.name} {round(s.secs)}s" for s in slowest))
    for stage in state.failures():
        console.print(f"[red]{stage.status}[/red] {stage.name}: {stage.detail}")
    if state.notes:
        console.rule("notes")
        console.print("\n".join(state.notes), markup=False, highlight=False)
    if code not in (0, STAGES_FAILED, None) and state.tail:
        console.rule("last log lines")
        console.print("\n".join(state.tail), markup=False, highlight=False)
    console.print(f"log: {state.log_path}")


def _should_push(console: Console, state: RunState, code: int | None, interrupted: bool) -> bool:
    if interrupted or code not in (0, STAGES_FAILED):
        console.print("[yellow]not pushing to prod:[/yellow] the training did not finish")
        return False
    if code == 0:
        return True
    try:
        return click.confirm(f"{len(state.failures())} stage(s) failed or skipped; push anyway?")
    except click.Abort:
        console.print("[yellow]not pushing to prod:[/yellow] stages failed and no answer to read")
        return False


def _push(console: Console, league: str) -> int:
    cmd = [str(SCRIPTS / "sync_to_prod.sh"), *(["--league", league] if league != "All" else [])]
    log_path = LOGS / "sync_to_prod.log"
    console.print(f"pushing to prod ({' '.join(cmd[1:]) or 'full sync'}), log: {log_path}")
    start = time.time()
    with open(log_path, "a") as log:
        log.write(f"start {_stamp()}\n")
    code = run_child(cmd, log_path, lambda _text: None)
    took = round(time.time() - start)
    if code == 0:
        console.print(f"[green]pushed[/green] in {took}s")
    else:
        console.print(f"[red]push failed[/red] (exit {code}) after {took}s; see {log_path}")
    return code
