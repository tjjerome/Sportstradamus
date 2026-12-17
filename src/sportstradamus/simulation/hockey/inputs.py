"""One hockey game as the engine reads it, built from what its players and teams have done."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import anchor, roles
from sportstradamus.simulation.hockey import plays as pl
from sportstradamus.simulation.hockey.history import (
    GOALIE,
    GOALIE_RATES,
    PLAYER_RATES,
    TEAM_RATES,
    TIER_MINUTES,
    TIERS,
    History,
    group,
)
from sportstradamus.simulation.hockey.levels import level_on
from sportstradamus.simulation.hockey.tables import HockeyTables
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

# The counts a skater's rates are read off, his ice time, and the games they span.
COUNTS = sorted(
    {column for events, tries, _ in PLAYER_RATES.values() for column in (events, tries)}
    | {"ice", "minutes", "games"}
)
# The groups a side's ice is dealt in, in the engine's order; a goalie's is -1.
GROUPS = ("F", "D")


@dataclass(frozen=True)
class HockeyInputs:
    """A game's rosters, ice time and rates.

    Players are listed away team first: each side's skaters, its two ``other`` slots (a
    forward and a defenseman nobody lists, who play where a side comes up short), its goalies
    and one more the same. A rate beside the league's is 1 at the league's.

    Attributes:
        league: League code.
        tables: The league's tables.
        playoff: Whether a level game is played on instead of going to a shootout.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        group: His place in ``GROUPS``, -1 for a goalie.
        spare: Whether he is a side's ``other`` skater.
        tier: The band of his usual minutes (``history.TIER_MINUTES``).
        role: His group and tier as one number, as ``HockeyTables.lean`` reads it.
        play_chance: Chance each skater plays.
        promoted_chance: The same where a teammate he waits on does not (``roster.active``).
        ahead: (players, players) whether the row's player waits on the column's.
        start_chance: A goalie's weight among his side's to start.
        ice: How many of his side's five skaters he usually is, on average.
        group_ice: (2,) how many of them each group is.
        shot: His even-strength shots a minute, beside a whole side's.
        power_play_shot: The share of his side's power-play shots he takes.
        finish: The goals he scores of those his shots are worth.
        assist: The share of his mates' goals he assists while on the ice.
        power_play_assist: The share of their power-play goals he assists.
        block: The shots he blocks a minute, beside a whole side's.
        hit: His hits a minute, beside a whole side's.
        faceoff: The faceoffs he takes a minute.
        faceoff_win: His odds of winning one.
        goals_allowed: A goalie's goals let in, beside the league's off the same shots.
        speed: (2, ``plays.KINDS``) scale on how fast each side's events come.
        power_play: (2,) each side's shots on a power play, beside the league's.
        strength: Per team, the shift on its goals' log rate that the book's game line sets.
    """

    league: str
    tables: HockeyTables
    playoff: bool
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    group: np.ndarray
    spare: np.ndarray
    tier: np.ndarray
    role: np.ndarray
    play_chance: np.ndarray
    promoted_chance: np.ndarray
    ahead: np.ndarray
    start_chance: np.ndarray
    ice: np.ndarray
    group_ice: np.ndarray
    shot: np.ndarray
    power_play_shot: np.ndarray
    finish: np.ndarray
    assist: np.ndarray
    power_play_assist: np.ndarray
    block: np.ndarray
    hit: np.ndarray
    faceoff: np.ndarray
    faceoff_win: np.ndarray
    goals_allowed: np.ndarray
    speed: np.ndarray
    power_play: np.ndarray
    strength: np.ndarray


@dataclass(frozen=True)
class League:
    """What every game's inputs are built from.

    Attributes:
        history: The games stored.
        tables: The league tables.
        rates: The league's rates (``history.baselines``), what ``priors.fit_pulls`` read off
            its games (the ``half_life`` and ``prior`` of every rate, and ``stale``), the
            ``level`` its own rates are read at (``levels.fit_levels``),
            ``play_share`` and ``starts`` (a roster's, ``league``), and ``home_edge``: the
            strength shift a home team plays at, the away team at its negative.
    """

    history: History
    tables: HockeyTables
    rates: dict


def build_inputs(league: League, game: Game, roster: pd.DataFrame) -> HockeyInputs:
    """A game's inputs from what its players and teams did before its date.

    Args:
        league: The league.
        game: The game.
        roster: One row per listed player (``history.named``): ``player id``, ``name``,
            ``position``, ``side`` (0 away, 1 home), ``play_chance``, ``promoted_chance`` and
            ``ahead`` (``roster.listed``), and ``start_chance``.

    Returns:
        The inputs at the home edge alone.
    """
    history, rates = league.history, league.rates
    sides = (game.away, game.home)
    others = pd.DataFrame(
        [
            {"player id": -number, "name": f"{team} {label}", "position": position, "side": side}
            for side, team in enumerate(sides)
            for number, (label, position) in enumerate(
                (("other", "other"), ("other defense", "D"), ("other goalie", GOALIE)),
                start=1 + 3 * side,
            )
        ]
    ).assign(play_chance=0.0, promoted_chance=0.0, ahead=[()] * 6, start_chance=0.0)
    listed = pd.concat([roster, others])
    listed = listed.assign(in_net=listed["position"] == GOALIE, spare=listed["player id"] < 0)
    listed = listed.sort_values(["side", "in_net"], kind="stable", ignore_index=True)
    in_net = listed["in_net"].to_numpy()
    spare = (listed["spare"] & ~listed["in_net"]).to_numpy()
    players = _rated_skaters(history, rates, game, listed)
    part = np.where(in_net, -1, (group(listed["position"]) == "D").astype(int))
    new_ice = np.array([rates["new_ice"][name] for name in GROUPS])
    ice = np.where(spare, new_ice[part], players["ice"])
    tier = roles.tiers(players["minutes"], TIER_MINUTES)
    before = history.teams[history.teams["game_date"] < game.date]
    of_team = _team_rates(before[before["team"].isin(sides)], sides, rates)
    level = level_on(history, rates["level"], game.date, game.playoff)
    of_rate = {
        name: level.get(name, 1.0) / rates["a_minute"].get(name, 1.0) for name in PLAYER_RATES
    }

    return HockeyInputs(
        league=game.league,
        tables=league.tables,
        playoff=game.playoff,
        teams=sides,
        players=tuple(listed["name"]),
        team=listed["side"].to_numpy(),
        group=part,
        spare=spare,
        tier=tier,
        role=np.maximum(part, 0) * TIERS + tier,
        play_chance=listed["play_chance"].to_numpy(float),
        promoted_chance=listed["promoted_chance"].to_numpy(float),
        ahead=waits(listed),
        start_chance=_start_chances(listed, in_net),
        ice=np.where(in_net, 0.0, ice),
        group_ice=np.array([rates["ice"][name] for name in GROUPS]),
        **{name: players[name].to_numpy(float) * of_rate[name] for name in PLAYER_RATES},
        goals_allowed=_goalies_rates(history, rates, game, listed, in_net),
        speed=_speeds(of_team, level["penalty"]),
        power_play=of_team["power_play"] * level["shot"],
        strength=rates["home_edge"] * anchor.EDGE_BY_TEAM,
    )


def _start_chances(listed: pd.DataFrame, in_net: np.ndarray) -> np.ndarray:
    """Each goalie's weight to start: a side nobody names a starter for starts its latest."""
    chance = listed["start_chance"].to_numpy(float).copy()
    for side in range(2):
        theirs = np.flatnonzero(in_net & (listed["side"] == side).to_numpy())
        if not chance[theirs].any():
            chance[theirs[0]] = 1.0
    return chance


def _speeds(of_team: dict[str, np.ndarray], penalties: float) -> np.ndarray:
    """``HockeyInputs.speed`` off each side's rates (``_team_rates``) and the league's level of
    ``penalties``; its other levels ride on the skaters' own rates.
    """
    speed = np.ones((2, len(pl.KINDS)))
    speed[:, pl.GOAL] = speed[:, pl.SAVE] = of_team["shots_allowed"][::-1]
    speed[:, pl.BLOCK] = of_team["blocks_faced"]
    speed[:, pl.HIT] = of_team["hits_faced"][::-1]
    speed[:, pl.PENALTY] = penalties * of_team["penalties_taken"]
    speed[:, pl.PENALTY] *= of_team["penalties_drawn"][::-1]
    return speed


def sums_by_half_life(
    sums_at: Callable[[float], pd.DataFrame], half_life: dict[str, float], names: list[str]
) -> dict[str, pd.DataFrame]:
    """Each of ``names``' decayed sums at its own half-life, each half-life summed once."""
    held = {games: sums_at(games) for games in {half_life[name] for name in names}}
    return {name: held[half_life[name]] for name in names}


def _team_rates(before: pd.DataFrame, sides: tuple[str, str], rates: dict) -> dict[str, np.ndarray]:
    """By ``TEAM_RATES`` name, the away team's multiplier and the home team's."""
    prior = rates["prior"]

    def at(half_life: float) -> pd.DataFrame:
        sums = decayed_sums(before, "team", half_life).reindex(sides).fillna(0.0)
        return roles.beside_league(sums, TEAM_RATES, rates["rate"])

    sums = sums_by_half_life(at, rates["half_life"], [*TEAM_RATES])
    found = {
        name: multiplier(sums[name], roles.pull(TEAM_RATES, name), prior[name])
        for name in TEAM_RATES
    }
    return {name: values.to_numpy(float) for name, values in found.items()}


def _goalies_rates(
    history: History, rates: dict, game: Game, listed: pd.DataFrame, in_net: np.ndarray
) -> np.ndarray:
    """Each goalie's goals let in beside the league's off his shots; 1 for a skater."""
    name = "goals_allowed"
    goalies = history.goalies[history.goalies["game_date"] < game.date]
    goalies = goalies[goalies["player id"].isin(listed["player id"])]
    counts = goalies[["player id", *GOALIE_RATES[name][:2]]].astype({"player id": object})
    sums = decayed_sums(counts, "player id", rates["half_life"][name])
    sums = sums.reindex(listed["player id"]).fillna(0.0)
    sums = roles.beside_league(sums, GOALIE_RATES, rates["rate"])
    found = multiplier(sums, roles.pull(GOALIE_RATES, name), rates["prior"][name])
    return np.where(in_net, found.to_numpy(float), 1.0)


def _rated_skaters(history: History, rates: dict, game: Game, listed: pd.DataFrame) -> pd.DataFrame:
    """Each listed player's rates, usual ``ice`` and usual ``minutes`` as of ``game``'s date."""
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

    def on_clock(stale: dict[str, float], names: list[str]) -> dict[str, pd.DataFrame]:
        clock = game_clock(rows, "player id", played, **stale)

        def at(games: float) -> pd.DataFrame:
            return decayed_before(rows, "player id", games, clock)[~played].set_axis(listed.index)

        return sums_by_half_life(at, half_life, names)

    ice = on_clock(rates["stale"]["ice"], ["ice"])["ice"]
    role = roles.roles(listed["position"], ice, "minutes", TIER_MINUTES, rates["minutes"])
    rated = {}
    for name, sums in on_clock(rates["stale"]["rate"], [*PLAYER_RATES]).items():
        beside = roles.beside_role(sums, role, {name: PLAYER_RATES[name]}, rates["rate"])
        found = multiplier(beside, roles.pull(PLAYER_RATES, name), prior[name])
        base, odds = role.map(rates["rate"][name]), PLAYER_RATES[name][-1]
        rated[name] = scale_odds(base, found) if odds else base * found
    toward = pd.Series(group(listed["position"]), listed.index).map(rates["new_ice"])
    return (
        pd.DataFrame(rated)
        .fillna(0.0)
        .assign(
            faceoff_win=lambda each: each["faceoff_win"] / (1 - each["faceoff_win"]),
            ice=shrunk(ice["ice"], ice["games"], toward, prior["ice"]),
            minutes=(ice["minutes"] / ice["games"]).fillna(rates["minutes"]),
        )
    )
