"""Reflect's last stages: the odds backfill, the stat-site collectors and the monthly jobs.

Each once had a cron line of its own. Now each is an optional stage of ``reflect``
(``helpers/stages.py``), so a late night drops it rather than holding up the job, and a
weekly or monthly one whose day was missed runs on the next night.
"""

from __future__ import annotations

import subprocess
from datetime import date, timedelta
from pathlib import Path

from sportstradamus.collectors.cleaningtheglass.cli import ctg_fetch
from sportstradamus.collectors.fantasypoints.cli import fp_fetch
from sportstradamus.collectors.headshots import headshots
from sportstradamus.helpers import odds_budget
from sportstradamus.helpers.stages import Stages
from sportstradamus.scripts.backfill_historical_odds import backfill_early_windows
from sportstradamus.scripts.backfill_historical_odds import main as backfill_historical_odds

# The pull pays from the key live polling spends: without --surplus-only the same pull buys its
# whole range at once on it.
BACKFILL_KEY_NAME = "odds_api_plus"
BACKFILL_FLAGS = ("--props-only", "--newest-first", "--surplus-only")
# Thursday: the first night after the Wednesday-morning fetch the weekly cron made, once
# Fantasy Points has posted the NFL week.
FP_WEEKDAY = 3
# Monday, the day the weekly cron fetched Cleaning the Glass.
CTG_WEEKDAY = 0
# The NBA regular season Cleaning the Glass tables cover.
CTG_MONTHS = frozenset({11, 12, 1, 2, 3, 4})
GATE_STATUS_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gate_status_update.sh"


def latest_weekday(today: date, weekday: int) -> date:
    """The latest ``weekday`` (Monday is 0) on or before ``today``."""
    return today - timedelta(days=(today.weekday() - weekday) % 7)


def run_upkeep(stages: Stages, today: date) -> None:
    """Run the odds backfills, then each collector and monthly job that is due by ``today``.

    The backfills run every night. The props pull buys nothing until the credit cycle's
    last day; the early-window pull buys what the day's game-market share left. The
    gate-status PR reads the live metrics reflect wrote, so it waits on them.
    """
    pull = odds_budget.BUDGET_CFG["backfill"]
    stages.run(
        "odds backfill",
        backfill_historical_odds,
        [
            "--key-name",
            BACKFILL_KEY_NAME,
            *BACKFILL_FLAGS,
            "--league",
            pull["league"],
            "--markets",
            ",".join(pull["markets"]),
            "--start",
            pull["start"],
            "--end",
            pull["end"],
            "--dates-from",
            ",".join(pull["dates_from"]),
        ],
        standalone_mode=False,
        optional=True,
    )
    stages.run(
        "early window backfill", backfill_early_windows, BACKFILL_KEY_NAME, today, optional=True
    )
    stages.run_due(
        "fp fetch", latest_weekday(today, FP_WEEKDAY), fp_fetch, ["run"], standalone_mode=False
    )
    if today.month in CTG_MONTHS:
        stages.run_due(
            "ctg fetch",
            latest_weekday(today, CTG_WEEKDAY),
            ctg_fetch,
            ["run"],
            standalone_mode=False,
        )
    month_start = today.replace(day=1)
    stages.run_due(
        "gate status",
        month_start,
        subprocess.run,
        ["bash", str(GATE_STATUS_SCRIPT)],
        check=True,
        needs=("live metrics",),
    )
    stages.run_due("headshots", month_start, headshots, [], standalone_mode=False)
