"""How hard basketball's rates are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. The same games say how a night's court time
moves around a player's usual share: how widely, and how far a short-handed team's lift
carries each tier.
"""

from functools import cache

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    TEAM_RATES,
    TIERS,
    History,
    expected_of_players,
    expected_of_teams,
    pull,
    roles,
    tiers,
)
from sportstradamus.simulation.basketball.inputs import COUNTS
from sportstradamus.simulation.basketball.plays import ON_COURT
from sportstradamus.simulation.basketball.pregame import LIFT_STEPS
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

# Half-lives tried, in games: from a role that turns over in days to one that holds for a
# season and more.
HALF_LIVES = (1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0)
# Games a new season, or a new team, is tried as worth on a player's usage clock.
STALE_GAMES = (0.0, 5.0, 10.0, 20.0)
# The least and the most of a regulation game a court share is read as, in log odds: a
# player on for seconds, or for all of it, would otherwise sit at infinity.
_SHARE_ENDS = (0.01, 0.99)
# A normal spread is this many times the gap between its quartiles. The quartiles leave out
# the night a player is hurt in his first minutes, which no spread should be widened for.
_SPREAD_OF_QUARTILES = 1 / 1.349


def fit_pulls(history: History, league: dict, since: pd.Timestamp, regulation: int) -> dict:
    """The half-lives, priors and court-time settings that best foretold each game from ``since``.

    Args:
        history: The games; those before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.
        since: The first game date foretold.
        regulation: Seconds of a regulation game.

    Returns:
        ``half_life`` by family (``usage``, ``seconds``, ``skill``, ``team``); ``prior`` by
        rate, and for a player's usual ``seconds``; ``stale``: the games a new season and a
        new team each age a player's usage and court time by (``rates.game_clock``); and
        ``minutes_spread`` and ``minutes_stretch`` by tier (``court_time``).
    """
    players, teams = history.players, history.teams
    scored = players["game_date"] >= since
    position = players.loc[scored, "position"]
    rows = players[["player id", "season", "team", *COUNTS]]
    played = pd.Series(True, rows.index)

    def beside_league(sums: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The sums before each game and the game's own counts, at the role the sums show."""
        role = roles(position, sums, league)
        return (
            expected_of_players(sums, role, league),
            expected_of_players(rows[scored], role, league),
        )

    def usual(before: pd.DataFrame, prior: float) -> pd.Series:
        return shrunk(before["regulation seconds"], before["games"], league["seconds"], prior)

    @cache
    def before_at(
        half_life: float, new_season: float, new_team: float
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        clock = game_clock(rows, "player id", played, new_season, new_team)
        return beside_league(decayed_before(rows, "player id", half_life, clock)[scored])

    def usage_at(half_life: float, new_season: float, new_team: float) -> Fits:
        before, game = before_at(half_life, new_season, new_team)
        usage = pull(PLAYER_RATES, "usage")
        return {"usage": best_prior(lambda prior: pull_error(before, game, usage, prior))}

    def seconds_at(half_life: float, new_season: float, new_team: float) -> Fits:
        before, game = before_at(half_life, new_season, new_team)
        # Court time is no count: a starter's nights spread no wider than a reserve's, and
        # weighed by their size the reserves' would pull every starter toward them.
        played = game["regulation seconds"]
        return {
            "seconds": best_prior(lambda prior: float(((played - usual(before, prior)) ** 2).sum()))
        }

    def skills_at(half_life: float) -> Fits:
        before, game = beside_league(decayed_before(rows, "player id", half_life)[scored])
        return {
            name: best_prior(
                lambda prior, name=name: pull_error(before, game, pull(PLAYER_RATES, name), prior)
            )
            for name in PLAYER_RATES
            if name != "usage"
        }

    team_scored = teams["game_date"] >= since
    team_game = expected_of_teams(teams[team_scored], league)

    def teams_at(half_life: float) -> Fits:
        before = expected_of_teams(decayed_before(teams, "team", half_life)[team_scored], league)
        return {
            name: best_prior(
                lambda prior, name=name: pull_error(
                    before, team_game, pull(TEAM_RATES, name), prior
                )
            )
            for name in TEAM_RATES
        }

    half_life = {}
    half_life["skill"], skills = best_setting(HALF_LIVES, skills_at)
    half_life["team"], of_teams = best_setting(HALF_LIVES, teams_at)
    # Usage and court time each keep their own half-life: a role's minutes turn over in
    # days, its share of the plays over weeks, and one half-life for both leaves a star's
    # usage read off too few games. Each is searched on a plain count of games; then what a
    # new season adds to the one clock both are read on, then a new team.
    half_life["usage"], _ = best_setting(HALF_LIVES, lambda games: usage_at(games, 0.0, 0.0))
    half_life["seconds"], _ = best_setting(HALF_LIVES, lambda games: seconds_at(games, 0.0, 0.0))

    def clocked(new_season: float, new_team: float) -> Fits:
        return usage_at(half_life["usage"], new_season, new_team) | seconds_at(
            half_life["seconds"], new_season, new_team
        )

    new_season, _ = best_setting(STALE_GAMES, lambda games: clocked(games, 0.0))
    new_team, usage = best_setting(STALE_GAMES, lambda games: clocked(new_season, games))
    before, _ = before_at(half_life["seconds"], new_season, new_team)
    foretold = usual(before, usage["seconds"][0])
    return {
        "half_life": half_life,
        "prior": {name: fit[0] for fits in (usage, skills, of_teams) for name, fit in fits.items()},
        "stale": {"new_season": new_season, "new_team": new_team},
        **court_time(foretold, players[scored], regulation),
    }


def court_time(usual: pd.Series, played: pd.DataFrame, regulation: int) -> dict[str, list[float]]:
    """How a night's court shares moved around the usual ones, by tier.

    Each team's lift is the one that brings its players' usual shares to five on the court,
    every player moved alike. A tier's stretch is how far its players in fact moved per
    unit of that lift, and its spread what was left of their nights around it, both in the
    log odds of a share (``pregame.court_shares`` deals a game's shares by them). A night
    is read before its last period, which a game out of reach moves again.

    Args:
        usual: Each row's usual seconds of a regulation game, as foretold before it.
        played: The rows' ``game_id``, ``team`` and ``early seconds``.
        regulation: Seconds of a regulation game.

    Returns:
        ``minutes_spread`` and ``minutes_stretch``, each by tier of ``usual``; a tier nobody
        was in reads a stretch of 1 and the spread of all.
    """
    level = logit((usual / regulation).clip(*_SHARE_ENDS).to_numpy())
    slot = played.groupby(["game_id", "team"]).ngroup().to_numpy()
    lift = np.zeros(slot.max() + 1)
    for _ in range(LIFT_STEPS):
        share = expit(level + lift[slot])
        lift += (ON_COURT - np.bincount(slot, share)) / np.bincount(slot, share * (1 - share))
    moved = logit((played["early seconds"] / regulation).clip(*_SHARE_ENDS)) - level
    lifted = pd.Series(lift[slot], moved.index)
    by_tier = pd.Series(tiers(usual), moved.index)
    # A tier's nights sit a little off its usual share whatever the lift (the minutes
    # before the last period are not a quarter under the game's), so the slope is read
    # around the tier's own means.
    off = pd.DataFrame({"moved": moved, "lifted": lifted})
    off -= off.groupby(by_tier).transform("mean")
    stretch = (
        ((off["moved"] * off["lifted"]).groupby(by_tier).sum())
        / (off["lifted"] ** 2).groupby(by_tier).sum()
    ).reindex(range(TIERS))
    stretch = stretch.fillna(1.0).clip(lower=0.0)
    left = off["moved"] - stretch[by_tier].to_numpy() * off["lifted"]
    quartiles = left.groupby(by_tier).quantile([0.25, 0.75]).unstack()
    spread = (quartiles[0.75] - quartiles[0.25]).reindex(range(TIERS))
    spread = spread.fillna(left.quantile(0.75) - left.quantile(0.25)) * _SPREAD_OF_QUARTILES
    return {"minutes_spread": spread.tolist(), "minutes_stretch": stretch.tolist()}


def fitted_settings(rates: dict) -> pd.DataFrame:
    """The settings a weekly table's fits chose (``weekly.settings``).

    A game-time status's play share is grouped by the hours before a tip its report was
    read. The home edge and the play shares are searched in no range.

    Args:
        rates: The table's ``league`` rates.
    """
    shares = rates["play_share"]
    chosen = {
        "half_life": rates["half_life"],
        "prior": rates["prior"],
        "stale": rates["stale"],
        "home_edge": {"": rates["home_edge"]},
        "book_weight": {"": rates["book_weight"]},
        "play_share": {
            f"{status}, {hours:g} h": share
            for hours, at_lead in zip(shares["lead_hours"], shares["by_lead"], strict=True)
            for status, share in at_lead["listed"].items()
        },
    }
    ran_out = {
        "half_life": lambda games: games in (min(HALF_LIVES), max(HALF_LIVES)),
        "prior": lambda prior: at_end(prior, PRIOR_RANGE),
        # A change worth no game at all is a real answer.
        "stale": lambda games: games == max(STALE_GAMES),
        "book_weight": book_weight_at_end,
    }
    return settings(chosen, ran_out)
