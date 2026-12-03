"""How hard the NFL's shares and multipliers are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. A share's prior carries its own league rate by
position too: what a player nobody has seen is expected to take, which is less than the mean
of those who play every week.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from sportstradamus.simulation.football.history import (
    SHARED,
    History,
    expected_of_players,
    expected_of_teams,
)
from sportstradamus.simulation.football.inputs import PASSER_LIFT, PLAYER_PULLS, TEAM_PULLS
from sportstradamus.simulation.rates import (
    PRIOR_RANGE,
    best_prior,
    chance_error,
    decayed_before,
    multiplier,
    pull_error,
    shrunk,
)

# Half-lives tried, in games: from a role that turns over in a fortnight to one that holds
# for seasons.
HALF_LIVES = (2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0)
# A share's league rate by position is searched between these, as log odds.
_SHARE_LOGIT_RANGE = (-12.0, 4.0)
# Where the search for a share's prior starts, in team trials.
_FIRST_PRIOR = 10.0

Fits = dict[str, tuple]


def fit_pulls(history: History, league: dict, since: pd.Timestamp) -> dict:
    """The half-lives, priors and new-player shares that best foretold each game from ``since``.

    Args:
        history: The usage history; games before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.

    Returns:
        ``half_life`` by family (``usage``, ``skill``, ``team``), ``prior`` by share stat and
        by multiplier, and ``share``: ``league["share"]`` with each position's rate replaced
        by the fitted one.
    """
    players, teams = history.players, history.teams
    scored = players["game_date"] >= since
    position = players.loc[scored, "position"]
    game = expected_of_players(players[scored], position, league)

    def shares_at(half_life: float) -> Fits:
        before = decayed_before(players, "player id", half_life)[scored]
        return {stat: _fit_share(before, game, stat) for stat in SHARED}

    def skills_at(half_life: float) -> Fits:
        sums = decayed_before(players, "player id", half_life)[scored]
        before = expected_of_players(sums, position, league)
        fits = {
            name: best_prior(lambda prior, pull=pull: pull_error(before, game, pull, prior))
            for name, pull in PLAYER_PULLS.items()
            if name != "catch_odds"
        }
        lift = multiplier(before, PASSER_LIFT, fits["completion_odds"][0])
        catch = PLAYER_PULLS["catch_odds"]
        fits["catch_odds"] = best_prior(lambda prior: pull_error(before, game, catch, prior, lift))
        return fits

    team_scored = teams["game_date"] >= since
    team_game = expected_of_teams(teams[team_scored], league)

    def teams_at(half_life: float) -> Fits:
        before = expected_of_teams(decayed_before(teams, "team", half_life)[team_scored], league)
        return {
            name: best_prior(lambda prior, pull=pull: pull_error(before, team_game, pull, prior))
            for name, pull in TEAM_PULLS.items()
        }

    half_life, prior = {}, {}
    fitted = {}
    for family, fits_at in (("usage", shares_at), ("skill", skills_at), ("team", teams_at)):
        half_life[family], fitted[family] = _best_half_life(fits_at)
        prior |= {name: fit[0] for name, fit in fitted[family].items()}
    share = {stat: league["share"][stat] | fitted["usage"][stat][1] for stat in SHARED}
    return {"half_life": half_life, "prior": prior, "share": share}


def _best_half_life(fits_at: Callable[[float], Fits]) -> tuple[float, Fits]:
    """The half-life whose fits err least, each fit's error beside its own best."""
    by_half_life = {half_life: fits_at(half_life) for half_life in HALF_LIVES}
    names = by_half_life[HALF_LIVES[0]].keys()
    least = {name: min(fits[name][-1] for fits in by_half_life.values()) for name in names}
    best = min(
        HALF_LIVES,
        key=lambda half_life: sum(
            by_half_life[half_life][name][-1] / least[name] for name in names
        ),
    )
    return best, by_half_life[best]


def _fit_share(
    before: pd.DataFrame, game: pd.DataFrame, stat: str
) -> tuple[float, dict[str, float], float]:
    """A share's prior, its league rate by position and the error of the two.

    Every player-game's count out of his team's is foretold from his decayed share before
    it, pulled toward his position's rate by the prior; the prior and the rates that foretell
    best are found together.
    """
    seen, trials_seen = before[stat].to_numpy(), before[f"team {stat}"].to_numpy()
    events, trials = game[stat].to_numpy(), game[f"team {stat}"].to_numpy()
    codes, positions = pd.factorize(game["position"])

    def error(guess: np.ndarray) -> float:
        toward = expit(guess[1:])[codes]
        return chance_error(events, trials, shrunk(seen, trials_seen, toward, np.exp(guess[0])))

    plain = pd.Series(events).groupby(codes).sum() / pd.Series(trials).groupby(codes).sum()
    start = np.append(np.log(_FIRST_PRIOR), logit(plain.clip(*expit(_SHARE_LOGIT_RANGE))))
    found = minimize(
        error,
        start,
        method="L-BFGS-B",
        bounds=[tuple(np.log(PRIOR_RANGE)), *[_SHARE_LOGIT_RANGE] * len(positions)],
    )
    rates = dict(zip(positions, expit(found.x[1:]).tolist(), strict=True))
    return float(np.exp(found.x[0])), rates, float(found.fun)
