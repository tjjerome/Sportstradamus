"""How hard hockey's rates are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. The same games say how far a night's ice time
spreads around a skater's usual.
"""

from collections.abc import Callable
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from sportstradamus.simulation import roles
from sportstradamus.simulation.anchor import FORM_RANGE
from sportstradamus.simulation.hockey import levels
from sportstradamus.simulation.hockey.history import (
    GOALIE_RATES,
    PLAYER_RATES,
    TEAM_RATES,
    TIER_MINUTES,
    TIERS,
    History,
    group,
)
from sportstradamus.simulation.hockey.inputs import COUNTS
from sportstradamus.simulation.hockey.pilots import LEAN_START, SAVE_LOADS
from sportstradamus.simulation.rates import (
    PRIOR_RANGE,
    Fits,
    best_prior,
    best_setting,
    decayed_before,
    game_clock,
    pull_error,
    shrunk,
)
from sportstradamus.simulation.weekly import at_end, book_weight_at_end, settings

# Half-lives tried, in games: from a role that turns over in days to a skill, or a rink's
# scorekeeper, that holds for seasons.
HALF_LIVES = (2.0, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 200.0, 400.0)
# Games a new season, or a new team, is tried as worth on a skater's clock.
STALE_GAMES = (0.0, 10.0, 25.0)
# A normal spread is this many times the gap between its quartiles. The quartiles leave out
# the night a skater is hurt on his first shift, which no spread should be widened for.
_SPREAD_OF_QUARTILES = 1 / 1.349


def fit_pulls(history: History, league: dict, since: pd.Timestamp) -> dict:
    """The half-lives, priors, clock settings and ice-time spread read off each game from ``since``.

    Args:
        history: The games; those before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.
        since: The first game date foretold.

    Returns:
        ``half_life`` and ``prior`` by rate (``PLAYER_RATES``, ``ice``, ``TEAM_RATES`` and
        ``GOALIE_RATES``); ``stale``: the games a new season and a new team each age a
        skater's ``ice`` by, and his every ``rate`` (``rates.game_clock``); and
        ``ice_spread`` by tier.
    """
    players = history.players
    scored = players["game_date"] >= since
    rows = players[["player id", "season", "team", *COUNTS]]
    nights, position = rows[scored], players.loc[scored, "position"]
    played = pd.Series(True, rows.index)
    toward = pd.Series(group(position), position.index).map(league["new_ice"])
    changes = tuple(product(STALE_GAMES, STALE_GAMES))

    def before(half_life: float, stale: tuple[float, float]) -> pd.DataFrame:
        clock = game_clock(rows, "player id", played, *stale)
        return decayed_before(rows, "player id", half_life, clock)[scored]

    def ice_error(sums: pd.DataFrame) -> Callable[[float], float]:
        # Ice time is no count: a regular's nights spread no wider than a reserve's.
        return lambda prior: float(((nights["ice"] - _usual_ice(sums, toward, prior)) ** 2).sum())

    ice_stale, ice = best_setting(
        changes, lambda stale: _best_of(lambda games: {"ice": ice_error(before(games, stale))})
    )
    # A skater's role is his part of late, so his ice time's own half-life reads it for every
    # rate. Read at each rate's, a half-life would be judged by the roles it dealt as well.
    usual = before(ice["ice"][0], ice_stale)
    role = roles.roles(position, usual, "minutes", TIER_MINUTES, league["minutes"])
    beside = partial(roles.beside_role, role=role, rates=PLAYER_RATES, rate=league["rate"])
    game = beside(nights)
    stale, skaters = best_setting(
        changes,
        lambda stale: _best_of(
            lambda games: _errors(beside(before(games, stale)), game, PLAYER_RATES)
        ),
    )

    def league_wide(frame: pd.DataFrame, entity: str, rates: roles.Rates) -> Fits:
        later = frame["game_date"] >= since
        game = roles.beside_league(frame[later], rates, league["rate"])

        def at(half_life: float) -> dict[str, Callable[[float], float]]:
            sums = decayed_before(frame, entity, half_life)[later]
            return _errors(roles.beside_league(sums, rates, league["rate"]), game, rates)

        return _best_of(at)

    fits = (
        skaters
        | ice
        | league_wide(history.teams, "team", TEAM_RATES)
        | league_wide(history.goalies, "player id", GOALIE_RATES)
    )
    half_life, prior = ({name: fit[at] for name, fit in fits.items()} for at in (0, 1))
    return {
        "half_life": half_life,
        "prior": prior,
        "stale": {
            name: dict(zip(("new_season", "new_team"), games, strict=True))
            for name, games in (("ice", ice_stale), ("rate", stale))
        },
        "ice_spread": ice_spread(nights, _usual_ice(usual, toward, prior["ice"]), usual),
    }


def _usual_ice(sums: pd.DataFrame, toward: pd.Series, prior: float) -> pd.Series:
    return shrunk(sums["ice"], sums["games"], toward, prior)


def _best_of(errors_at: Callable[[float], dict[str, Callable[[float], float]]]) -> Fits:
    """Each rate's best half-life of its own, with its prior and its error there."""
    found = {}
    for half_life in HALF_LIVES:
        for name, error in errors_at(half_life).items():
            fit = half_life, *best_prior(error)
            if name not in found or fit[-1] < found[name][-1]:
                found[name] = fit
    return found


def _errors(
    before: pd.DataFrame, game: pd.DataFrame, rates: roles.Rates
) -> dict[str, Callable[[float], float]]:
    return {name: _error_of(before, game, roles.pull(rates, name)) for name in rates}


def _error_of(
    before: pd.DataFrame, game: pd.DataFrame, pull: tuple[str, str, str | None]
) -> Callable[[float], float]:
    return lambda prior: pull_error(before, game, pull, prior)


def ice_spread(nights: pd.DataFrame, usual: pd.Series, sums: pd.DataFrame) -> list[float]:
    """The spread of a night's ice time around the usual, on the log scale, by tier of it."""
    moved = np.log(nights["ice"].clip(lower=usual / 100) / usual)
    by_tier = pd.Series(
        roles.tiers((sums["minutes"] / sums["games"]).fillna(0.0), TIER_MINUTES), moved.index
    )
    quartiles = moved.groupby(by_tier).quantile([0.25, 0.75]).unstack()
    spread = (quartiles[0.75] - quartiles[0.25]).reindex(range(TIERS))
    whole = moved.quantile(0.75) - moved.quantile(0.25)
    return (spread.fillna(whole) * _SPREAD_OF_QUARTILES).tolist()


def fitted_settings(rates: dict, plays: dict) -> pd.DataFrame:
    """The settings a weekly table's fits chose (``weekly.settings``).

    A game-time status's play share, and that of a named goalie who starts, are grouped by the
    hours before a start its report was read. The home edge and those shares are searched in
    no range; a lean's spread is held inside ``anchor.FORM_RANGE`` of the start it is drawn at
    in the pilots.

    Args:
        rates: The table's ``league`` rates.
        plays: Its ``plays`` tables.
    """
    shares, starts = rates["play_share"], rates["starts"]
    chosen = {
        "half_life": rates["half_life"],
        "level_half_life": rates["level"]["half_life"],
        "prior": rates["prior"],
        "stale": {
            f"{name} {change}": games
            for name, clock in rates["stale"].items()
            for change, games in clock.items()
        },
        "home_edge": {"": rates["home_edge"]},
        "book_weight": {"": rates["book_weight"]},
        "save_load": {"": float(plays["save_load"])},
        **{name: {"": float(plays[name])} for name in LEAN_START},
        "play_share": {
            f"{status}, {hours:g} h": share
            for hours, at_lead in zip(shares["lead_hours"], shares["by_lead"], strict=True)
            for status, share in at_lead["listed"].items()
        },
        "start_share": {
            f"{hours:g} h": share
            for hours, share in zip(starts["lead_hours"], starts["by_lead"], strict=True)
        },
    }

    def leant(start: float) -> Callable[[float], bool]:
        return lambda spread: at_end(spread, (start * FORM_RANGE[0], start * FORM_RANGE[1]))

    ran_out = {
        "half_life": lambda games: games in (min(HALF_LIVES), max(HALF_LIVES)),
        "level_half_life": lambda games: games in (min(levels.HALF_LIVES), max(levels.HALF_LIVES)),
        "prior": lambda prior: at_end(prior, PRIOR_RANGE),
        # A change worth no game at all is a real answer.
        "stale": lambda games: games == max(STALE_GAMES),
        "book_weight": book_weight_at_end,
        "save_load": lambda load: at_end(load - SAVE_LOADS[0], (0, np.ptp(SAVE_LOADS))),
        **{name: leant(start) for name, start in LEAN_START.items()},
    }
    return settings(chosen, ran_out)
