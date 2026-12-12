"""How hard the NFL's shares and multipliers are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. A share is fitted as the engine deals it: each
listed player's own pulled toward the league's for his position and rank, a sitting player's
handed to his teammates, and a team's made to sum to 1. So the same fit says what a player
nobody has seen is expected to take, how far a new season or a new team ages a role, and how
much of a sitting player's share stays in his position group.
"""

from collections.abc import Callable
from functools import cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from sportstradamus.simulation import roster
from sportstradamus.simulation.anchor import FORM_RANGE
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.history import (
    RECENT_GAMES,
    SHARED,
    History,
    expected_of_players,
    expected_of_teams,
    games_of,
)
from sportstradamus.simulation.football.inputs import (
    PASSER_LIFT,
    PLAYER_PULLS,
    RANKS,
    TEAM_PULLS,
    position_rank,
)
from sportstradamus.simulation.football.pregame import FORM_START, PASS_LEAN_START
from sportstradamus.simulation.rates import (
    PRIOR_RANGE,
    Fits,
    best_prior,
    best_setting,
    chance_error,
    decayed_before,
    game_clock,
    multiplier,
    pull_error,
    shared_variance,
    shrunk,
    spread_absent,
)
from sportstradamus.simulation.weekly import at_end, book_weight_at_end, settings

# Half-lives tried, in games: from a role that turns over in a fortnight to one that holds
# for seasons.
HALF_LIVES = (2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0)
# Games a new season, or a new team, is tried as worth on a player's usage clock: from
# nothing to most of a season.
STALE_GAMES = (0.0, 3.0, 6.0, 12.0)
# A share's league rate by position and rank is searched between these, as log odds.
_SHARE_LOGIT_RANGE = (-12.0, 4.0)
# Where the search for a share's prior starts, in team trials.
_FIRST_PRIOR = 10.0
# The span a share's same-group weight is searched over, and where the search starts: from
# a sitting player's share passing mostly to other groups to nearly all of it staying in his.
_SAME_GROUP_RANGE = (0.2, 200.0)
_FIRST_SAME_GROUP = 3.0
# The position groups a sitting player's share of each stat passes among, as the engine
# passes it (``pregame.draw_pregame``).
_GROUPS = {
    "targets": sit.RECEIVER_GROUP,
    "red zone targets": sit.RECEIVER_GROUP,
    "designed carries": sit.RUSHER_GROUP,
    "red zone carries": sit.RUSHER_GROUP,
}
_LISTING = ["player id", "game_id", "game_date", "season", "team", "position"]


def fit_pulls(history: History, league: dict, since: pd.Timestamp) -> dict:
    """The half-lives, priors and usage rates that best foretold each game from ``since``.

    Args:
        history: The usage history; games before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.

    Returns:
        ``half_life`` by family (``usage``, ``skill``, ``team``); ``prior`` by share stat and
        by multiplier; ``share``: ``league["share"]`` with each position's rate replaced by
        the fitted ones, by rank; ``stale``: the games a new season and a new team each age
        a player's usage by (``rates.game_clock``); ``same_position`` by share stat
        (``rates.spread_absent``); and ``usage_focus`` by share stat, how tightly a game's
        shares hold to those dealt (``_fit_share``).
    """
    players, teams = history.players, history.teams
    scored = players["game_date"] >= since
    position = players.loc[scored, "position"]
    game = expected_of_players(players[scored], position, league)
    listed = listings(history, since)
    late = listed["game_date"] >= since

    @cache
    def shares_at(half_life: float, new_season: float, new_team: float) -> Fits:
        clock = game_clock(listed, "player id", ~listed["sat"], new_season, new_team)
        before = decayed_before(listed, "player id", half_life, clock)[late]
        return {
            stat: _fit_share(listed[late], before, stat, league["share"][stat]["other"])
            for stat in SHARED
        }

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

    half_life = {}
    half_life["skill"], skills = best_setting(HALF_LIVES, skills_at)
    half_life["team"], of_teams = best_setting(HALF_LIVES, teams_at)
    # The usage clock one setting at a time: the half-life on a plain count of games, then
    # what a new season adds to it, then a new team.
    half_life["usage"], _ = best_setting(HALF_LIVES, lambda games: shares_at(games, 0.0, 0.0))
    new_season, _ = best_setting(
        STALE_GAMES, lambda games: shares_at(half_life["usage"], games, 0.0)
    )
    new_team, shares = best_setting(
        STALE_GAMES, lambda games: shares_at(half_life["usage"], new_season, games)
    )
    return {
        "half_life": half_life,
        "prior": {
            name: fit[0] for fits in (shares, skills, of_teams) for name, fit in fits.items()
        },
        "share": {stat: league["share"][stat] | shares[stat][1] for stat in SHARED},
        "stale": {"new_season": new_season, "new_team": new_team},
        "same_position": {stat: shares[stat][2] for stat in SHARED},
        "usage_focus": {stat: shares[stat][3] for stat in SHARED},
    }


def fitted_settings(rates: dict) -> pd.DataFrame:
    """The settings a weekly table's fits chose.

    Args:
        rates: The table's ``league`` rates.

    Returns:
        ``setting``; ``group``, the family, prior, change, stat, report status or weather
        term it was fitted for, "" where the league has one; ``value``; and ``at_bound``,
        whether it ran to an end of the range it was searched in. The home edge, the usage
        focus, the play shares and the weather's pulls are searched in none.
    """
    chosen = {
        "half_life": rates["half_life"],
        "prior": rates["prior"],
        "stale": rates["stale"],
        "same_position": rates["same_position"],
        "usage_focus": rates["usage_focus"],
        "home_edge": {"": rates["home_edge"]},
        "form_spread": {"": rates["form_sd"]},
        "pass_lean": {"": rates["pass_lean_sd"]},
        "book_weight": {"": rates["book_weight"]},
        "play_share": rates["play_share"]["listed"],
        "weather": rates["weather"],
    }
    ran_out = {
        "half_life": lambda games: games in (min(HALF_LIVES), max(HALF_LIVES)),
        "prior": lambda prior: at_end(prior, PRIOR_RANGE),
        # A change worth no game at all is a real answer.
        "stale": lambda games: games == max(STALE_GAMES),
        "same_position": lambda weight: at_end(weight, _SAME_GROUP_RANGE),
        "book_weight": book_weight_at_end,
        "form_spread": lambda spread: at_end(
            spread, (FORM_START * FORM_RANGE[0], FORM_START * FORM_RANGE[1])
        ),
        "pass_lean": lambda spread: at_end(
            spread, (PASS_LEAN_START * FORM_RANGE[0], PASS_LEAN_START * FORM_RANGE[1])
        ),
    }
    return settings(chosen, ran_out)


def listings(history: History, since: pd.Timestamp) -> pd.DataFrame:
    """Every player's games, and from ``since`` the games he was listed for and sat out.

    A game sat out is a row of zeros (``sat``) for each player ``roster.past`` lists beside
    those who played: his is the share handed round.

    Returns:
        ``_LISTING``, ``sat`` and every ``SHARED`` stat with its team total, oldest first.
    """
    counted = [*SHARED, *(f"team {stat}" for stat in SHARED)]
    late = history.teams[history.teams["game_date"] >= since]
    sat = pd.concat(
        [
            roster.past(history.players, game, RECENT_GAMES)
            .loc[lambda rows: rows["play_chance"] == 0]
            .assign(
                game_id=game.game_id,
                game_date=game.date,
                season=game.season,
                team=lambda rows, game=game: np.take((game.away, game.home), rows["side"]),
            )
            for game in games_of(late)
        ]
    )
    sat = sat.assign(position=sat["player id"].map(history.positions), sat=True)
    played = history.players[[*_LISTING, *counted]].assign(sat=False)
    rows = pd.concat([played, sat[[*_LISTING, "sat"]]], ignore_index=True)
    rows[counted] = rows[counted].fillna(0.0)
    return rows.sort_values("game_date", kind="stable", ignore_index=True)


def dealer(
    listed: pd.DataFrame, stat: str, other: float
) -> Callable[[np.ndarray, float], np.ndarray]:
    """How the engine deals a team's count of ``stat`` among the players listed for a game.

    Args:
        listed: ``listings`` rows of the games dealt.
        stat: The ``SHARED`` stat.
        other: The usual share of a team's unlisted players.

    Returns:
        A function of every listed player's usual share and the stat's same-group weight
        that gives each playing player's share of his team's count: a sitting player's
        handed round (``rates.spread_absent``) and a team's, ``other`` with them, made to
        sum to 1.
    """
    playing = ~listed["sat"].to_numpy()
    slot = listed.groupby(["game_id", "team"]).ngroup().to_numpy()
    group = listed["position"].map(_GROUPS[stat]).fillna(0).to_numpy(int)
    # A team's unlisted players are one more who always plays, in the first group, as the
    # engine's ``other`` slot is.
    teams = np.arange(slot.max() + 1)
    team = np.append(slot, teams)
    group = np.append(group, np.zeros_like(teams))
    active = np.append(playing, np.ones(teams.size, dtype=bool))[None, :]
    others = np.full(teams.size, other)

    def deal(usual: np.ndarray, same_group: float) -> np.ndarray:
        spread = spread_absent(np.append(usual, others), active, team, group, same_group)[0]
        return (spread / np.bincount(team, spread)[team])[: playing.size][playing]

    return deal


def _fit_share(
    listed: pd.DataFrame, before: pd.DataFrame, stat: str, other: float
) -> tuple[float, dict[str, list[float]], float, float, float]:
    """A share's prior, rates by position and rank, same-group weight, focus, and their error.

    Every listed player's decayed share before a game is pulled toward the rate of his
    position and rank by the prior, and his team's shares are dealt as the engine deals them
    (``dealer``). The prior, the rates and the weight under which each player's count out of
    his team's was best foretold are found together. The focus is then read off how far the
    counts spread around the shares dealt: a game's shares drawn as a Dirichlet of that
    focus around them spread the counts as widely (``rates.shared_variance``).

    Args:
        listed: ``listings`` rows of the games foretold.
        before: Their ``decayed_before``.
        stat: The ``SHARED`` stat.
        other: The usual share of a team's unlisted players.
    """
    playing = ~listed["sat"].to_numpy()
    events, trials = listed[stat].to_numpy()[playing], listed[f"team {stat}"].to_numpy()[playing]
    codes, positions = pd.factorize(listed["position"])
    of_position = [listed["game_id"], listed["team"], listed["position"]]
    cell = codes * RANKS + position_rank(before[stat], before[f"team {stat}"], of_position)
    seen, team_seen = before[stat].to_numpy(), before[f"team {stat}"].to_numpy()
    deal = dealer(listed, stat, other)

    def error(guess: np.ndarray) -> float:
        usual = shrunk(seen, team_seen, expit(guess[2:])[cell], np.exp(guess[0]))
        return chance_error(events, trials, deal(usual, np.exp(guess[1])))

    cells = len(positions) * RANKS
    counted = np.bincount(cell[playing], trials, cells)
    plain = np.divide(
        np.bincount(cell[playing], events, cells), counted, out=np.zeros(cells), where=counted > 0
    )
    found = minimize(
        error,
        [
            np.log(_FIRST_PRIOR),
            np.log(_FIRST_SAME_GROUP),
            *logit(plain.clip(*expit(_SHARE_LOGIT_RANGE))),
        ],
        method="L-BFGS-B",
        bounds=[
            tuple(np.log(PRIOR_RANGE)),
            tuple(np.log(_SAME_GROUP_RANGE)),
            *[_SHARE_LOGIT_RANGE] * cells,
        ],
    )
    rates = expit(found.x[2:]).reshape(len(positions), RANKS).tolist()
    usual = shrunk(seen, team_seen, expit(found.x[2:])[cell], np.exp(found.x[0]))
    shared = shared_variance(events, trials, deal(usual, np.exp(found.x[1])))
    return (
        float(np.exp(found.x[0])),
        dict(zip(positions, rates, strict=True)),
        float(np.exp(found.x[1])),
        1 / shared - 1 if shared else np.inf,
        float(found.fun),
    )
