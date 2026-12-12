"""How hard basketball's rates are pulled toward the league's, read off its games.

Each half-life and prior is the one under which a game's counts were best foretold by the
games before it, so nothing here is hand-set. The same games say how a night's court time
moves around a player's usual share: how widely, and how far a short-handed team's lift
carries each tier; and how far a night's share of the plays and a game's pace spread around
the ones foretold.
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus.simulation.anchor import FORM_RANGE
from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    RECENT_GAMES,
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
from sportstradamus.simulation.basketball.plays import ON_COURT, Rules
from sportstradamus.simulation.basketball.pregame import FORM_START, LIFT_STEPS
from sportstradamus.simulation.rates import (
    PRIOR_RANGE,
    Fits,
    best_prior,
    best_setting,
    decayed_before,
    excess_spread,
    game_clock,
    multiplier,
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


def fit_pulls(history: History, league: dict, since: pd.Timestamp, rules: Rules) -> dict:
    """The half-lives, priors, court-time settings and spreads read off each game from ``since``.

    Args:
        history: The games; those before ``since`` only warm the sums.
        league: ``history.baselines`` of the same history.
        since: The first game date foretold.
        rules: What the league's games are played to.

    Returns:
        ``half_life`` by family (``usage``, ``seconds``, ``skill``, ``team``); ``prior`` by
        rate, and for a player's usual ``seconds``; ``stale``: the games a new season and a
        new team each age a player's usage and court time by (``rates.game_clock``);
        ``minutes_spread``, ``minutes_stretch`` and ``minutes_cover`` by tier
        (``court_time``); and ``usage_sd`` and ``pace_sd`` (``usage_spread``,
        ``pace_spread``), each around what the best settings foretold.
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

    def on_clock(stale: tuple[float, float]) -> Fits:
        """Usage and court time on one clock: each one's best half-life, its prior and error."""
        clock = game_clock(rows, "player id", played, *stale)
        found = {}
        for half_life in HALF_LIVES:
            sums = decayed_before(rows, "player id", half_life, clock)[scored]
            for name, fit in _clocked_fits(*beside_league(sums), league["seconds"]).items():
                if name not in found or fit[-1] < found[name][-1]:
                    found[name] = (half_life, *fit)
        return found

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
    # usage read off too few games. Both are read on one clock, and every clock is tried
    # with every half-life: searched a setting at a time, a short half-life stands in for
    # a season's turn and the clock found after it is no longer the best.
    stale, clocked = best_setting(tuple(product(STALE_GAMES, STALE_GAMES)), on_clock)
    half_life |= {name: fit[0] for name, fit in clocked.items()}
    clock = game_clock(rows, "player id", played, *stale)
    before = decayed_before(rows, "player id", half_life["seconds"], clock)
    foretold = _usual(before, league["seconds"], clocked["seconds"][1])
    nights = players[scored].assign(covers=covering(players, foretold)[scored])
    usage_before, usage_game = beside_league(
        decayed_before(rows, "player id", half_life["usage"], clock)[scored]
    )
    lean = multiplier(usage_before, pull(PLAYER_RATES, "usage"), clocked["usage"][1])
    paces = multiplier(
        expected_of_teams(decayed_before(teams, "team", half_life["team"])[team_scored], league),
        pull(TEAM_RATES, "pace"),
        of_teams["pace"][0],
    )
    by_game = team_game.assign(pace=paces).groupby("game_id")
    plays = pd.DataFrame(
        {
            "played": by_game["game plays"].first(),
            "foretold": by_game["pace"].prod() * by_game["expected game plays"].first(),
        }
    )
    return {
        "half_life": half_life,
        # A fit ends in its prior and its error.
        "prior": {
            name: fit[-2] for fits in (clocked, skills, of_teams) for name, fit in fits.items()
        },
        "stale": dict(zip(("new_season", "new_team"), stale, strict=True)),
        **court_time(foretold[scored], nights, rules.regulation_seconds),
        "usage_sd": usage_spread(usage_game, lean * usage_game["expected plays"]),
        "pace_sd": pace_spread(plays, half_plays(history.periods, rules)),
    }


def usage_spread(game: pd.DataFrame, foretold: pd.Series) -> float:
    """How far a night's lean on a player's share of the plays spreads, on the log scale.

    The plays he ended are set beside those foretold of his court plays, the count's own
    noise taken out (``rates.excess_spread``). A night's share moves with the leans of the
    four on the court with him as with his own, each a quarter of the rest of the plays, so
    one player's lean spreads by that share's spread over sqrt(1 + 1 / 4).

    Args:
        game: Each player's ``plays`` and ``court plays`` of a game.
        foretold: Row for row, the plays foretold of him.
    """
    tries = game["court plays"]
    spread = excess_spread(game["plays"], tries, foretold / tries)
    return spread / np.sqrt(1 + 1 / (ON_COURT - 1))


def half_plays(periods: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    """Each game's plays over its ``first`` and its ``second`` half of regulation.

    Args:
        periods: The store's box by player and period.
        rules: The league's periods.
    """
    box = periods[periods["period"] <= rules.periods]
    half = np.where(box["period"] <= rules.first_periods, "first", "second")
    ended = box["FGA"] + box["TOV"] + box["trips"]
    return ended.groupby([box["game_id"], half]).sum().unstack()


def pace_spread(plays: pd.DataFrame, halves: pd.DataFrame) -> float:
    """How far a game's pace spreads around the one foretold of its two teams, on the log scale.

    A game's plays miss those foretold by its pace and by the count's own noise. Its two
    halves share the pace and differ by the noise alone, and a game's count carries a
    quarter of the variance of their log ratio. It reads 0 where the games are too few to
    say, or spread no wider than their noise.

    Args:
        plays: By game, the plays ``played`` and those ``foretold`` of its seconds.
        halves: By game, the plays of its ``first`` and ``second`` half (``half_plays``).
    """
    halves = halves.reindex(plays.index)
    missed = np.log(plays["played"] / plays["foretold"]).var()
    noise = np.log(halves["first"] / halves["second"]).var() / 4
    return float(np.sqrt(np.nanmax([missed - noise, 0.0])))


def _usual(before: pd.DataFrame, toward: float, prior: float) -> pd.Series:
    """A player's usual seconds of a regulation game, off the sums before a game."""
    return shrunk(before["regulation seconds"], before["games"], toward, prior)


def _clocked_fits(before: pd.DataFrame, game: pd.DataFrame, toward: float) -> Fits:
    """Usage's and court time's best priors off one half-life's sums on one clock."""
    usage, night = pull(PLAYER_RATES, "usage"), game["regulation seconds"]
    return {
        "usage": best_prior(lambda prior: pull_error(before, game, usage, prior)),
        # Court time is no count: a starter's nights spread no wider than a reserve's, and
        # weighed by their size the reserves' would pull every starter toward them.
        "seconds": best_prior(
            lambda prior: float(((night - _usual(before, toward, prior)) ** 2).sum())
        ),
    }


def covering(players: pd.DataFrame, usual: pd.Series) -> pd.Series:
    """Whether one of the team's top five by usual court time, of the row's position, sat its game.

    A team's listed players of a game are those who played it and those of its last
    ``RECENT_GAMES`` games who did not, as ``roster.past`` lists them; one who sat is ranked
    by the usual seconds his last game found.

    Args:
        players: One row per player and game, oldest first: ``team``, ``game_id``,
            ``player id`` and ``position``.
        usual: Each row's usual seconds of a regulation game, as foretold before it.
    """
    turn = players[["team", "game_id"]].drop_duplicates()
    turn["turn"] = turn.groupby("team").cumcount()
    on = players[["team", "game_id", "player id", "position"]].merge(turn, how="left")
    on = on.assign(usual=usual.to_numpy(), plays=True)
    sat = [on.assign(turn=on["turn"] + later, plays=False) for later in range(1, RECENT_GAMES + 1)]
    # A player's row of a game he played comes first, then that of his latest game before it.
    listed = pd.concat([on, *sat]).drop_duplicates(["team", "turn", "player id"])
    place = listed.groupby(["team", "turn"])["usual"].rank(ascending=False, method="first")
    sitting = listed.loc[(place <= ON_COURT) & ~listed["plays"], ["team", "turn", "position"]]
    covered = on.merge(sitting.drop_duplicates(), how="left", indicator=True)["_merge"] == "both"
    return covered.set_axis(players.index)


def court_time(usual: pd.Series, played: pd.DataFrame, regulation: int) -> dict[str, list[float]]:
    """How a night's court shares moved around the usual ones, by tier.

    Each team's lift is the one that brings its players' usual shares to five on the court,
    every player moved alike. A tier's stretch is how far its players in fact moved per
    unit of that lift, its cover how much further those moved whose position a sitting
    top-five teammate plays, and its spread what was left of their nights around both, all
    in the log odds of a share (``pregame.court_shares`` deals a game's shares by them). A
    night is read before its last period, which a game out of reach moves again.

    Args:
        usual: Each row's usual seconds of a regulation game, as foretold before it.
        played: The rows' ``game_id``, ``team``, ``early seconds`` and ``covers``
            (``covering``).
        regulation: Seconds of a regulation game.

    Returns:
        ``minutes_spread``, ``minutes_stretch`` and ``minutes_cover``, each by tier of
        ``usual``; a tier nobody was in reads a stretch of 1, no cover and the spread of all.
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
    off = pd.DataFrame({"moved": moved, "lifted": lifted, "covers": played["covers"].astype(float)})
    off -= off.groupby(by_tier).transform("mean")
    # The stretch and the cover are fitted together: a team short a starter is both lifted
    # and covered for, and either read alone would take the other's part.
    slopes = off.groupby(by_tier)[["lifted", "covers", "moved"]].apply(
        lambda tier: pd.Series(
            np.linalg.lstsq(tier[["lifted", "covers"]], tier["moved"], rcond=None)[0],
            ["stretch", "cover"],
        )
    )
    slopes = slopes.reindex(range(TIERS)).fillna({"stretch": 1.0, "cover": 0.0}).clip(lower=0.0)
    stretch, cover = slopes["stretch"], slopes["cover"]
    left = off["moved"] - (off[["lifted", "covers"]] * slopes.loc[by_tier].to_numpy()).sum(axis=1)
    quartiles = left.groupby(by_tier).quantile([0.25, 0.75]).unstack()
    spread = (quartiles[0.75] - quartiles[0.25]).reindex(range(TIERS))
    spread = spread.fillna(left.quantile(0.75) - left.quantile(0.25)) * _SPREAD_OF_QUARTILES
    return {
        "minutes_spread": spread.tolist(),
        "minutes_stretch": stretch.tolist(),
        "minutes_cover": cover.tolist(),
    }


def fitted_settings(rates: dict, plays: dict) -> pd.DataFrame:
    """The settings a weekly table's fits chose (``weekly.settings``).

    A game-time status's play share is grouped by the hours before a tip its report was
    read. The home edge, the play shares and pace's spread are searched in no range; form's
    is held inside ``anchor.FORM_RANGE`` of ``pregame.FORM_START``. Usage's is held inside
    it of the box's read (``usage_spread``), which the table does not keep, so neither of
    its ends is flagged.

    Args:
        rates: The table's ``league`` rates.
        plays: Its ``plays`` tables.
    """
    shares = rates["play_share"]
    chosen = {
        "half_life": rates["half_life"],
        "prior": rates["prior"],
        "stale": rates["stale"],
        "home_edge": {"": rates["home_edge"]},
        "book_weight": {"": rates["book_weight"]},
        "spread": {name: float(plays[f"{name}_sd"]) for name in ("usage", "pace")},
        "form_spread": {"": float(plays["form_sd"])},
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
        "form_spread": lambda spread: at_end(
            spread, (FORM_START * FORM_RANGE[0], FORM_START * FORM_RANGE[1])
        ),
    }
    return settings(chosen, ran_out)
