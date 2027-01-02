"""How far games land from the books' lines, and the score a posted line and its price imply.

A total or spread priced off even says the book leans past its line. How far past depends on
how widely results scatter: at 52 % to go over, an NBA total of 220.5 is an even bet at 221.4,
18 points being the scatter. ``refit`` measures the scatter of each league's totals and home
margins about the gamelog's own pregame lines; reflect runs it nightly into
``data/runtime/game_line_spread.json``, which ``spreads`` reads.
"""

from __future__ import annotations

import functools
import importlib.resources as pkg_resources
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

import pandas as pd
from scipy.stats import norm

from sportstradamus import data
from sportstradamus.helpers.io import GAME_LINE_SPREAD_PATH, read_json

if TYPE_CHECKING:
    # `confer` reads the spreads and has no other use for the stats package.
    from sportstradamus.stats import Stats

# The scatter is measured over this many years of games, enough for the NFL's 280 a season to
# pin it within 3 %. A spread 20 % off moves an NBA total priced at 52 % by 0.2 points.
FIT_YEARS = 3
# A league keeps the spreads it had until it has this many games, which pin one within 5 %.
MIN_GAMES = 200
# A stored spread is rounded to this many places, under a thousandth of a point on a line.
_PLACES = 2


class Spread(TypedDict):
    """One league's standard deviations of a result about its line, in points."""

    total: float
    margin: float


def stored() -> dict[str, Spread]:
    """Every league's spreads: reflect's last fit over the committed ones it started from."""
    committed = pkg_resources.files(data) / "config" / "game_line_spread.json"
    return json.loads(committed.read_text()) | read_json(GAME_LINE_SPREAD_PATH, {})


@functools.cache
def spreads() -> dict[str, Spread]:
    """:func:`stored`, read once a run."""
    return stored()


def even_line(line: float, p_over: float, spread: float) -> float:
    """The line at which a book that prices ``line`` at ``p_over`` would price both sides alike."""
    return float(line + spread * norm.ppf(p_over))


def line_errors(stat_data: Stats) -> pd.DataFrame:
    """Each lined game's ``total`` and home ``margin`` less what the gamelog's lines said."""
    keys = stat_data.log_strings
    columns = {
        keys["game"]: "game",
        keys["date"]: "day",
        keys["team"]: "team",
        keys["home"]: "home",
        keys["score"]: "score",
    }
    lines, scores = (
        log.rename(columns=columns).assign(
            day=lambda rows: pd.to_datetime(rows["day"].astype(str).str[:10])
        )
        for log in (stat_data.gamelog, stat_data.teamlog)
    )
    sides = lines.drop_duplicates(["game", "team"])[["game", "day", "team", "home", "totals"]]
    sides = sides.astype({"home": bool})
    sides = sides.merge(scores.drop_duplicates(["day", "team"])[["day", "team", "score"]])
    games = sides[sides["home"]].merge(
        sides[~sides["home"]], on=["game", "day"], suffixes=("", "_away")
    )
    # Both teams of a game no book quoted hold the league's average.
    games = games[games["totals"] != games["totals_away"]]
    home, away = games["score"] - games["totals"], games["score_away"] - games["totals_away"]
    return pd.DataFrame({"day": games["day"], "total": home + away, "margin": home - away})


def refit(stats: Mapping[str, Stats]) -> dict[str, Spread]:
    """The spreads with the leagues in ``stats`` measured afresh, past ``MIN_GAMES`` games."""
    fitted = stored()
    for league, stat_data in stats.items():
        errors = line_errors(stat_data)
        recent = errors[errors["day"] > errors["day"].max() - pd.DateOffset(years=FIT_YEARS)]
        if len(recent) < MIN_GAMES:
            continue
        fitted[league] = {
            "total": round(float(recent["total"].std()), _PLACES),
            "margin": round(float(recent["margin"].std()), _PLACES),
        }
    return fitted
