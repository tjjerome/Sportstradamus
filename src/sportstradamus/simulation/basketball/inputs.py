"""One basketball game as the engine reads it, built from what its players and teams have done."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import anchor, roles
from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    TEAM_RATES,
    TIER_SECONDS,
    History,
)
from sportstradamus.simulation.basketball.plays import RULES, Rules
from sportstradamus.simulation.basketball.tables import BasketballTables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import (
    decayed_before,
    decayed_sums,
    game_clock,
    multiplier,
    shrunk,
)
from sportstradamus.simulation.roster import waits
from sportstradamus.simulation.sampling import scale_odds

# The counts a player's rates are read off, and his court time.
COUNTS = sorted(
    {column for events, tries, _ in PLAYER_RATES.values() for column in (events, tries)}
    | {"regulation seconds", "games"}
)
# The sums a player's usual court time is read off: his seconds, and the games they span.
_COURT = ("regulation seconds", "games")
# Seconds a team's ``other`` slot is on the court for when everyone listed plays: the gamelog
# lists all but the last man of a blowout, so the slot stands for a minute of garbage time.
OTHER_SECONDS = 60.0


@dataclass(frozen=True)
class BasketballInputs:
    """A game's rosters, court time and rates.

    Players are listed away team first, and each team's last player is its ``other`` slot:
    the court time of everyone the roster does not list. A rate named for a play is a chance
    per play of its kind; one named ``_allowed`` or ``_forced`` is a team's defense beside the
    league's, 1 the league's, an ``odds`` multiplying the odds of the rate and the rest the
    rate itself. A pair is a two-point shot's value, then a three's.

    Attributes:
        league: League code.
        tables: The league's tables.
        rules: What its games are played to.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        other: (2,) each team's ``other`` slot, which no foul count sends off.
        play_chance: Chance each player plays.
        promoted_chance: The same where a teammate he waits on does not (``roster.active``).
        ahead: (players, players) whether the row's player waits on the column's.
        seconds: Seconds of a regulation game he is on the court for when he plays.
        tier: The band of those seconds (``history.TIER_SECONDS``).
        spot: A number per position, the same for both teams; each ``other`` slot's is its own.
        usage: Share of his team's plays he ends while on the court.
        turnover: Of the plays he ends, the share he turns the ball over on.
        trip: The share he is sent to the line on without a shot counted.
        three: Of his shots, the share from three.
        make: (players, 2) chance he makes a shot, as a pair.
        free_throw: Chance he makes a free throw.
        and_one: Odds a made shot of his is fouled, beside the league's.
        technical: His weight among the five on offense when one of them shoots a technical
            free throw.
        assist: Share of his teammates' made shots he assists while on the court.
        offensive_board: Share of the rebounds at his team's basket he takes while on it.
        defensive_board: The same at the other basket.
        steal: Share of the other team's turnovers he steals while on the court.
        block: Share of its missed shots he blocks.
        foul: His weight among the five on defense when one of them fouls.
        pace: Per team, scale on the seconds a play of its games takes; a game runs at the
            two teams' together.
        turnovers_forced: Per team, its defense's scale on turnovers.
        trips_allowed: Per team, on trips to the line.
        threes_allowed: Per team, odds a shot against it is a three.
        makes_allowed: (2, 2) per team, odds a shot against it is made, as a pair.
        strength: Per team, the shift on its offense's form (log odds of a made shot) that
            the book's game line sets.
    """

    league: str
    tables: BasketballTables
    rules: Rules
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    other: np.ndarray
    play_chance: np.ndarray
    promoted_chance: np.ndarray
    ahead: np.ndarray
    seconds: np.ndarray
    tier: np.ndarray
    spot: np.ndarray
    usage: np.ndarray
    turnover: np.ndarray
    trip: np.ndarray
    three: np.ndarray
    make: np.ndarray
    free_throw: np.ndarray
    and_one: np.ndarray
    technical: np.ndarray
    assist: np.ndarray
    offensive_board: np.ndarray
    defensive_board: np.ndarray
    steal: np.ndarray
    block: np.ndarray
    foul: np.ndarray
    pace: np.ndarray
    turnovers_forced: np.ndarray
    trips_allowed: np.ndarray
    threes_allowed: np.ndarray
    makes_allowed: np.ndarray
    strength: np.ndarray


@dataclass(frozen=True)
class League:
    """What every game's inputs are built from.

    Attributes:
        history: The games stored.
        tables: The league tables.
        rates: The league's rates (``history.baselines``), what ``priors.fit_pulls`` read off
            its games (the ``half_life`` and ``prior`` of every rate, and ``stale``),
            ``play_share`` (``roster.listed``'s), and ``home_edge``: the strength shift a
            home team plays at, the away team at its negative (``anchor.fit_edge``).
    """

    history: History
    tables: BasketballTables
    rates: dict


def build_inputs(league: League, game: Game, roster: pd.DataFrame) -> BasketballInputs:
    """A game's inputs from what its players and teams did before its date.

    Args:
        league: The league.
        game: The game.
        roster: One row per listed player (``history.past_roster``): ``player id``,
            ``name``, ``position`` (one the baselines hold), ``side`` (0 away, 1 home),
            ``play_chance``, ``promoted_chance`` and ``ahead`` (``roster.listed``).

    Returns:
        The inputs at the home edge alone.
    """
    history, rates = league.history, league.rates
    half_life, prior = rates["half_life"], rates["prior"]
    sides = (game.away, game.home)
    # Each team's ``other`` slot is one more listed player nobody has seen, who always plays.
    others = pd.DataFrame(
        {
            "player id": [-1, -2],
            "name": [f"{team} other" for team in sides],
            "position": "other",
            "side": [0, 1],
            "play_chance": 1.0,
            "promoted_chance": 1.0,
            "ahead": [(), ()],
        }
    )
    listed = pd.concat([roster, others]).sort_values("side", kind="stable", ignore_index=True)
    players = _rated_players(history, rates, game, listed)
    other = players["player id"] < 0
    players.loc[other, "seconds"] = OTHER_SECONDS
    before = history.teams[history.teams["game_date"] < game.date]
    sums = decayed_sums(before[before["team"].isin(sides)], "team", half_life["team"])
    sums = roles.beside_league(sums.reindex(sides).fillna(0.0), TEAM_RATES, rates["rate"])
    team = {
        name: multiplier(sums, roles.pull(TEAM_RATES, name), prior[name]).to_numpy(float)
        for name in TEAM_RATES
    }
    of_player = {
        name: players[name].to_numpy(float)
        for name in PLAYER_RATES
        if name not in ("make_two", "make_three", "and_one")
    }
    # The tables hold how often the league's made shots are fouled, by their value; a player's
    # own rate on his twos rides beside it.
    fouled, league_fouled = players["and_one"].to_numpy(float), league.tables.and_one[0]

    return BasketballInputs(
        league=game.league,
        tables=league.tables,
        rules=RULES[game.league],
        teams=sides,
        players=tuple(players["name"]),
        team=players["side"].to_numpy(),
        other=np.flatnonzero(other),
        play_chance=players["play_chance"].to_numpy(float),
        promoted_chance=players["promoted_chance"].to_numpy(float),
        ahead=waits(players),
        seconds=players["seconds"].to_numpy(float),
        tier=roles.tiers(players["seconds"], TIER_SECONDS),
        spot=pd.factorize(players["position"].where(~other, players["name"]))[0],
        make=players[["make_two", "make_three"]].to_numpy(float),
        and_one=fouled / (1 - fouled) / (league_fouled / (1 - league_fouled)),
        **of_player,
        pace=1 / team["pace"],
        turnovers_forced=team["turnovers_forced"],
        trips_allowed=team["trips_allowed"],
        threes_allowed=team["threes_allowed"],
        makes_allowed=np.column_stack([team["twos_made_allowed"], team["threes_made_allowed"]]),
        strength=rates["home_edge"] * anchor.EDGE_BY_TEAM,
    )


def _rated_players(history: History, rates: dict, game: Game, listed: pd.DataFrame) -> pd.DataFrame:
    """``listed`` with each player's rates and usual court seconds as of ``game``'s date."""
    half_life, prior = rates["half_life"], rates["prior"]
    players = history.players
    theirs = players.loc[
        (players["game_date"] < game.date) & players["player id"].isin(listed["player id"]),
        ["player id", "season", "team", *COUNTS],
    ]
    # The game itself as one more row per listed player, all zeros: the sums it finds before
    # it are what he brings to the game.
    ahead = pd.DataFrame(0.0, listed.index, COUNTS).assign(
        **{
            "player id": listed["player id"],
            "team": np.take((game.away, game.home), listed["side"]),
        },
        season=game.season,
    )
    rows = pd.concat([theirs, ahead], ignore_index=True)
    played = pd.Series(rows.index < len(theirs))
    clock = game_clock(rows, "player id", played, **rates["stale"])
    # A rate is read beside the league's for the role its own sums show: usage's by his
    # latest court time, a skill's by the longer run it is remembered over.
    usage, skill, court = (
        sums[~played].set_axis(listed.index)
        for sums in (
            decayed_before(rows, "player id", half_life["usage"], clock),
            decayed_before(rows, "player id", half_life["skill"]),
            decayed_before(rows[["player id", *_COURT]], "player id", half_life["seconds"], clock),
        )
    )
    rated = {}
    skills = [name for name in PLAYER_RATES if name != "usage"]
    for sums, names in ((usage, ["usage"]), (skill, skills)):
        role = roles.roles(
            listed["position"], sums, "regulation seconds", TIER_SECONDS, rates["seconds"]
        )
        beside_role = roles.beside_role(sums, role, PLAYER_RATES, rates["rate"])
        for name in names:
            beside = multiplier(beside_role, roles.pull(PLAYER_RATES, name), prior[name])
            base = role.map(rates["rate"][name])
            rated[name] = scale_odds(base, beside) if PLAYER_RATES[name][2] else base * beside
    return listed.assign(
        **rated,
        seconds=shrunk(*(court[column] for column in _COURT), rates["seconds"], prior["seconds"]),
    )
