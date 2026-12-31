"""meditate's live terminal view: folds the job log's protocol lines into a run's state and draws it.

The training child writes everything to ``logs/meditate.log``; this module reads the lines
``helpers/stages.py`` prints there (``STAGE``, ``PLAN``, ``PROGRESS``, ``NOTE``) plus tqdm's bar
frames, and renders one screen: the supervisor's phases, the league updates, a bar of trained
cells per league with the running cell's step, the refits, and what failed. The ETA reads each
stage's duration in the last runs of the same log.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich.console import Group
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

# Earlier runs whose stage durations feed the ETA: enough to ride out one odd week.
HISTORY_RUNS = 3
# Bytes of the log read back for that history; a week's run writes a few MB once tqdm is counted.
HISTORY_BYTES = 64 * 1024 * 1024
# Non-protocol log lines kept for the summary of a run that crashed.
TAIL_LINES = 15
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
BAR_WIDTH = 24
# A tqdm frame: "<desc>: 45%|####      | 9/20 [...]".
_TQDM = re.compile(r"^(?P<desc>.*?):?\s*(?P<pct>\d+)%\|.*?\|\s*(?P<done>\d+)/(?P<total>\d+)")
_TAGS = ("STAGE\t", "PLAN\t", "PROGRESS\t", "NOTE\t")
_REFITS = (
    "ship gate warnings",
    "pair fit ",
    "sim refit ",
    "game simulation fit ",
    "game score fit ",
)
_ICONS = {
    "ok": ("✓", "green"),
    "fail": ("✗", "red"),
    "skip": ("⊘", "yellow"),
    "planned": ("·", "dim"),
}


@dataclass
class Stage:
    name: str
    status: str = "planned"
    secs: float | None = None
    detail: str = ""
    started: float | None = None


@dataclass
class Step:
    label: str
    started: float
    done: int | None = None
    total: int | None = None
    limit_s: int | None = None


def _clock(secs: float) -> str:
    secs = int(secs)
    hours, rest = divmod(secs, 3600)
    if hours:
        return f"{hours}h{rest // 60:02d}m"
    return f"{rest // 60}m{rest % 60:02d}s" if rest >= 60 else f"{rest}s"


def _ints(fields: list[str]) -> list[int | None]:
    return [int(value) if value else None for value in fields]


def stage_history(log_path: Path, before: int) -> dict[str, float]:
    """Median ``ok`` seconds of each stage over the last runs logged before byte ``before``."""
    if not log_path.is_file() or before == 0:
        return {}
    with open(log_path, "rb") as log:
        start = max(0, before - HISTORY_BYTES)
        log.seek(start)
        text = log.read(before - start).decode(errors="replace")
    runs: list[dict[str, float]] = [{}]
    for line in text.replace("\r", "\n").splitlines():
        if "START job=meditate" in line:
            runs.append({})
        elif (at := line.find("STAGE\tok\t")) >= 0:
            _, _, name, secs, *_ = line[at:].split("\t")
            runs[-1][name] = float(secs or 0)
    seen: dict[str, list[float]] = {}
    for run in runs[-HISTORY_RUNS:]:
        for name, secs in run.items():
            seen.setdefault(name, []).append(secs)
    return {name: statistics.median(values) for name, values in seen.items()}


@dataclass
class RunState:
    """One run as the log tells it; ``feed`` the log's new text, render with ``rich``."""

    scope: str
    log_path: Path
    history: dict[str, float] = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    phases: dict[str, Stage] = field(default_factory=dict)
    stages: dict[str, Stage] = field(default_factory=dict)
    current: str | None = None
    step: Step | None = None
    bar: str = ""
    warnings: int = 0
    notes: list[str] = field(default_factory=list)
    tail: deque[str] = field(default_factory=lambda: deque(maxlen=TAIL_LINES))
    _partial: str = ""

    def phase(self, name: str, status: str = "planned", detail: str = "") -> None:
        """Set a supervisor phase (the pull, the training, the push)."""
        entry = self.phases.setdefault(name, Stage(name))
        if status == "running" and entry.started is None:
            entry.started = time.time()
        if status in ("ok", "fail", "skip") and entry.started is not None:
            entry.secs = time.time() - entry.started
        entry.status, entry.detail = status, detail

    def feed(self, text: str) -> None:
        """Fold newly logged text in; a line cut off mid-write waits for the rest."""
        pieces = re.split(r"[\r\n]", self._partial + text)
        self._partial = pieces.pop()
        for piece in pieces:
            self._line(piece)

    def _line(self, line: str) -> None:
        at = min((i for tag in _TAGS if (i := line.find(tag)) >= 0), default=-1)
        if at < 0:
            self._plain(line)
            return
        kind, *fields = line[at:].split("\t")
        if kind == "PLAN":
            self.stages.setdefault(fields[0], Stage(fields[0]))
        elif kind == "NOTE":
            self.notes.append(fields[0] if fields else "")
        elif kind == "PROGRESS":
            self._progress(fields[0], *_ints([*fields[1:], "", "", ""][:3]))
        else:
            self._stage(*[*fields, "", "", "", ""][:4])

    def _progress(self, label: str, done, total, limit_s) -> None:
        if self.step is None or self.step.label != label:
            self.step = Step(label, time.time())
        self.step.done, self.step.total, self.step.limit_s = done, total, limit_s

    def _stage(self, status: str, name: str, secs: str, detail: str) -> None:
        stage = self.stages.setdefault(name, Stage(name))
        if status == "start":
            stage.status, stage.started = "running", time.time()
            self.current, self.step, self.bar = name, None, ""
            return
        stage.status, stage.detail = status, detail
        stage.secs = float(secs) if secs else None
        if self.current == name:
            self.current, self.step = None, None

    def _plain(self, line: str) -> None:
        if match := _TQDM.match(line.strip()):
            self.bar = f"{match['desc'].strip()} {match['pct']}% {match['done']}/{match['total']}"
            return
        if line.startswith(("WARNING ", "ERROR ")):
            self.warnings += 1
        if line.strip():
            self.tail.append(line)

    def estimate(self, name: str) -> float:
        """Seconds stage ``name`` should take: its history, else its league's cells this run."""
        if name in self.history:
            return self.history[name]
        if not name.startswith("train "):
            return 0.0
        trained = [
            s for s in self.stages.values() if s.status == "ok" and s.name.startswith("train ")
        ]
        same = [s.secs for s in trained if s.name.split()[1] == name.split()[1]]
        pool = same or [s.secs for s in trained]
        return statistics.median(pool) if pool else 0.0

    def remaining(self) -> float:
        """Seconds left: every planned stage's estimate plus what the running one has to go."""
        left = sum(self.estimate(s.name) for s in self.stages.values() if s.status == "planned")
        running = self.stages.get(self.current) if self.current else None
        if running is not None and running.started is not None:
            left += max(0.0, self.estimate(running.name) - (time.time() - running.started))
        return left

    def failures(self) -> list[Stage]:
        return [s for s in self.stages.values() if s.status in ("fail", "skip")]

    def __rich__(self) -> Group:
        """The whole view, redrawn on every tick."""
        return Group(self._header(), self._body(), *self._problems(), self._footer())

    def _header(self) -> Text:
        elapsed = time.time() - self.started
        header = Text.assemble(("meditate ", "bold"), (self.scope, "cyan"))
        header.append(
            f" · started {datetime.fromtimestamp(self.started):%H:%M} · {_clock(elapsed)}"
        )
        if self.stages and (left := self.remaining()):
            header.append(
                f" · ETA {datetime.fromtimestamp(time.time() + left):%H:%M} (~{_clock(left)})"
            )
        return header

    def _icon(self, status: str) -> Text:
        if status == "running":
            return Text(SPINNER[int(time.time() * 8) % len(SPINNER)], "cyan")
        icon, style = _ICONS[status]
        return Text(icon, style)

    def _body(self) -> Table:
        grid = Table.grid(padding=(0, 1))
        for _ in range(3):
            grid.add_column()
        for phase in self.phases.values():
            if phase.name == "train" and self.stages:
                self._training_rows(grid)
                continue
            shown = _clock(phase.secs) if phase.secs else phase.detail
            grid.add_row(self._icon(phase.status), Text(phase.name), Text(shown, "dim"))
        return grid

    def _inline(self, stages: list[Stage]) -> Text:
        line = Text()
        for stage in stages:
            line.append_text(self._icon(stage.status))
            took = _clock(stage.secs) if stage.secs else ""
            line.append(f" {stage.name} {took}  ", "dim" if stage.status == "planned" else "")
        return line

    def _training_rows(self, grid: Table) -> None:
        groups: dict[str, list[Stage]] = {}
        for stage in self.stages.values():
            groups.setdefault(_group_of(stage.name), []).append(stage)
        for group, stages in groups.items():
            if group in ("data", "refits", "other"):
                grid.add_row(self._icon(_group_status(stages)), Text(group), self._inline(stages))
            else:
                self._league_row(grid, group, stages)
        if self.current and _group_of(self.current) in ("data", "refits", "other"):
            grid.add_row("", "", self._step_text(self.current))

    def _league_row(self, grid: Table, league: str, stages: list[Stage]) -> None:
        cells = [s for s in stages if s.name.startswith("train ")]
        done = sum(s.status not in {"planned", "running"} for s in cells)
        bar = ProgressBar(total=max(len(cells), 1), completed=done, width=BAR_WIDTH)
        took = sum(s.secs or 0 for s in stages)
        status = _group_status(stages)
        summary = Text(f"{done}/{len(cells)}" + (f"  {_clock(took)}" if took else ""), "dim")
        if failed := sum(s.status in {"fail", "skip"} for s in cells):
            summary.append(f"  {failed} failed", "red")
        meter = Table.grid(padding=(0, 1))
        meter.add_row(bar, summary)
        grid.add_row(self._icon(status), Text(league, "bold"), meter)
        if self.current in {s.name for s in stages}:
            grid.add_row("", "", self._step_text(self.current))

    def _step_text(self, name: str) -> Table:
        stage = self.stages[name]
        label = name.split(maxsplit=2)[2] if name.startswith("train ") else name
        line = Table.grid(padding=(0, 1))
        elapsed = time.time() - (stage.started or time.time())
        parts = [Text(f"▸ {label}", "cyan"), Text(_clock(elapsed), "dim")]
        if self.step is not None:
            parts.append(Text(self.step.label))
            parts.extend(_step_meter(self.step))
        elif self.bar:
            parts.append(Text(self.bar, "dim"))
        line.add_row(*parts)
        return line

    def _problems(self) -> list[Text]:
        return [
            Text.assemble(self._icon(s.status), f" {s.name}  ", (s.detail, "dim"))
            for s in self.failures()
        ]

    def _footer(self) -> Text:
        return Text(f"warnings {self.warnings} · log {self.log_path} · Ctrl+C stops", "dim")


_LEAGUE_STAGES = ("book weights ", "correlate ", "trim gamelog ", "report ")


def _group_of(name: str) -> str:
    """The view's row for stage ``name``: ``data``, ``refits``, ``other`` or its league."""
    if name == "savant fetch" or name.startswith("update "):
        return "data"
    if name.startswith(_REFITS):
        return "refits"
    if name.startswith("train "):
        return name.split()[1]
    return name.split()[-1] if name.startswith(_LEAGUE_STAGES) else "other"


def _group_status(stages: list[Stage]) -> str:
    statuses = {s.status for s in stages}
    if "running" in statuses:
        return "running"
    if "planned" in statuses:
        return "planned" if statuses == {"planned"} else "running"
    return "fail" if statuses & {"fail", "skip"} else "ok"


def _step_meter(step: Step) -> list:
    """A step's bar: against its time cap when time binds it, else against its count."""
    if step.limit_s:
        spent = min(time.time() - step.started, step.limit_s)
        trial = f"trial {step.done}" if step.done is not None else ""
        bar = ProgressBar(total=step.limit_s, completed=spent, width=BAR_WIDTH // 2)
        return [Text(trial, "dim"), bar, Text(f"{_clock(spent)} / {_clock(step.limit_s)}", "dim")]
    if step.total:
        done = step.done or 0
        return [
            ProgressBar(total=step.total, completed=done, width=BAR_WIDTH // 2),
            Text(f"{done}/{step.total}"),
        ]
    return []
