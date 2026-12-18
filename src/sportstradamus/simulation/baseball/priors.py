"""How hard baseball's rates are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. A park is read the same way, beside what its
team's road games gave of the same plate appearances.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from sportstradamus.simulation import roles
from sportstradamus.simulation.baseball.history import (
    BATTER_RATES,
    KINDS,
    PARK_PULLS,
    PEN_RATES,
    PITCHER_RATES,
    TEAM_RATES,
    History,
    beside_road,
)
from sportstradamus.simulation.baseball.lineups import order_error
from sportstradamus.simulation.baseball.pilots import LOADS
from sportstradamus.simulation.rates import (
    PRIOR_RANGE,
    Fits,
    best_half_lives,
    decayed_before,
    decayed_sums,
    multiplier,
    pull_error,
    shrunk,
)
from sportstradamus.simulation.weekly import at_end, book_weight_at_end, settings

# Half-lives tried, in games: from a hot week to a skill, or a park, that holds for seasons.
HALF_LIVES = (3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0)
# Those tried of a starter's pitches and of a side's batting orders, which turn over in days:
# a role changes, and yesterday's lineup says most of today's.
RECENT_HALF_LIVES = (1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 12.0, 25.0)
# The settings read at them.
_RECENT = ("pitches", "order")


def fit_parks(parks: pd.DataFrame, since: pd.Timestamp) -> dict:
    """Each park's multiple of the league's rate of each kind, and how it is read.

    Args:
        parks: ``History.parks``; the games before ``since`` only warm the sums.
        since: The first game date foretold.

    Returns:
        ``half_life`` and ``prior`` by ``PARK_PULLS`` name, and ``park``: by kind, each home
        team's multiple as of the last game.
    """
    later = (parks["game_date"] >= since) & parks["home"]
    night = parks[later]
    road = [name for name in parks if name.startswith("road ")]

    def at(half_life: float) -> dict[str, Callable[[float], float]]:
        before = decayed_before(parks, "team", half_life)[later]
        # A home game's own road columns are empty: what its team did away before it stands in.
        game = beside_road(night.assign(**before[road]))
        return _errors(beside_road(before), game)

    fits = best_half_lives(HALF_LIVES, at)
    park = {}
    for kind in KINDS:
        half_life, prior, _ = fits[f"park_{kind}"]
        sums = beside_road(decayed_sums(parks, "team", half_life))
        park[kind] = multiplier(sums, PARK_PULLS[f"park_{kind}"], prior).to_dict()
    return _settings(fits) | {"park": park}


def _errors(before: pd.DataFrame, game: pd.DataFrame) -> dict[str, Callable[[float], float]]:
    def error_of(pull: tuple[str, str, None]) -> Callable[[float], float]:
        return lambda prior: pull_error(before, game, pull, prior)

    return {name: error_of(pull) for name, pull in PARK_PULLS.items()}


def fit_pulls(history: History, league: dict, since: pd.Timestamp) -> dict:
    """The half-lives and priors read off each game from ``since``.

    Args:
        history: The games, what was due of each scaled by its park (``history.parked``);
            those before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.
        since: The first game date foretold.

    Returns:
        ``half_life`` and ``prior`` by rate (``BATTER_RATES``, ``PITCHER_RATES``,
        ``PEN_RATES`` and ``TEAM_RATES``) and of a starter's ``pitches``, and the
        ``half_life`` of a side's ``order`` (``lineups.projected``).
    """
    fits = {}
    for frame, entity, rates in (
        (history.players, "player id", BATTER_RATES),
        (history.pitchers, "player id", PITCHER_RATES),
        (history.pens, "team", PEN_RATES),
        (history.teams, "team", TEAM_RATES),
    ):
        fits |= roles.league_fits(frame, entity, rates, league["rate"], since, HALF_LIVES)
    starts = history.pitchers[history.pitchers["started"]]
    later = starts["game_date"] >= since
    thrown = starts.loc[later, "pitches thrown"]

    def at(half_life: float) -> dict[str, Callable[[float], float]]:
        sums = decayed_before(starts, "player id", half_life)[later]
        # A pitch count is no count of chances: a start's miss weighs the same whoever threw it.
        return {
            "pitches": lambda prior: float(
                ((thrown - _usual(sums, league["new_pitches"], prior)) ** 2).sum()
            )
        }

    pulls = _settings(fits | best_half_lives(RECENT_HALF_LIVES, at))
    pulls["half_life"]["order"] = min(
        RECENT_HALF_LIVES, key=lambda half_life: order_error(history, since, half_life)
    )
    return pulls


def _settings(fits: Fits) -> dict[str, dict[str, float]]:
    half_life, prior = ({name: fit[at] for name, fit in fits.items()} for at in (0, 1))
    return {"half_life": half_life, "prior": prior}


def _usual(sums: pd.DataFrame, toward: float, prior: float) -> pd.Series:
    return shrunk(sums["pitches thrown"], sums["games"], toward, prior)


def usual_before(history: History, rates: dict) -> pd.Series:
    """By game and starter's id, his usual pitches of a start going into it.

    A postseason start's are the ``postseason_leash`` share of them.
    """
    starts = history.pitchers[history.pitchers["started"]]
    sums = decayed_before(starts, "player id", rates["half_life"]["pitches"])
    usual = _usual(sums, rates["new_pitches"], rates["prior"]["pitches"])
    usual = usual * np.where(starts["playoff"], rates["postseason_leash"], 1.0)
    return usual.set_axis(pd.MultiIndex.from_frame(starts[["game_id", "player id"]]))


def fit_leash(history: History, rates: dict) -> float:
    """The share of his usual pitches a starter throws of a postseason start.

    A postseason's starts are few, so every one the store holds is read.
    """
    starts = history.pitchers[history.pitchers["started"]]
    october = starts["playoff"].to_numpy()
    usual = usual_before(history, rates | {"postseason_leash": 1.0}).to_numpy()
    return float(starts.loc[october, "pitches thrown"].sum() / usual[october].sum())


def fitted_settings(rates: dict, plays: dict) -> pd.DataFrame:
    """The settings a weekly table's fits chose (``weekly.settings``).

    The home edge, the margin's two numbers and the postseason's leash are searched in no
    range.

    Args:
        rates: The table's ``league`` rates.
        plays: Its ``plays`` tables.
    """
    half_lives = rates["half_life"]
    chosen = {
        "half_life": {name: games for name, games in half_lives.items() if name not in _RECENT},
        "recent_half_life": {name: half_lives[name] for name in _RECENT},
        "prior": rates["prior"],
        "home_edge": {"": rates["home_edge"]},
        "book_weight": {"": rates["book_weight"]},
        "margin_spread": {"": rates["margin_spread"]},
        "margin_home": {"": rates["margin_home"]},
        "postseason_leash": {"": rates["postseason_leash"]},
        "load": dict(zip(KINDS, np.asarray(plays["loads"], dtype=float), strict=True)),
    }
    ran_out = {
        "half_life": lambda games: games in (min(HALF_LIVES), max(HALF_LIVES)),
        "recent_half_life": lambda games: games in (RECENT_HALF_LIVES[0], RECENT_HALF_LIVES[-1]),
        "prior": lambda prior: at_end(prior, PRIOR_RANGE),
        "book_weight": book_weight_at_end,
        "load": lambda load: at_end(load - LOADS[0], (0, LOADS[1] - LOADS[0])),
    }
    return settings(chosen, ran_out)
