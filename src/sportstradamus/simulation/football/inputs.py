"""One football game as the engine reads it, built from what its players and teams have done."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import anchor
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.history import (
    History,
    expected_of_players,
    expected_of_teams,
)
from sportstradamus.simulation.football.tables import FootballTables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import (
    decayed_before,
    decayed_sums,
    game_clock,
    multiplier,
    shrunk,
)
from sportstradamus.simulation.roster import waits

# Each share the engine reads, and the period store's stat it is a share of.
SHARES = {
    "target_share": "targets",
    "red_zone_target_share": "red zone targets",
    "carry_share": "designed carries",
    "red_zone_carry_share": "red zone carries",
}
# A share is pulled toward the league's rate for a player of his position and rank on his
# team: its leader, the next man, and everyone behind them.
RANKS = 3
# Each multiplier the engine reads beside the league's (``rates.multiplier``): the events it
# counts, what a league-average player or team would have had from the same tries, and the
# tries where it is an odds ratio of a success rate. A player's first, then a team's.
PLAYER_PULLS = {
    "depth_scale": ("air gains", "expected air gains", None),
    "catch_odds": ("receptions", "expected receptions", "targets"),
    "after_catch_scale": ("yards after catch", "expected yac", None),
    "rush_scale": ("designed gains", "expected designed gains", None),
    "completion_odds": ("completions", "expected completions", "aimed attempts"),
    "sack_rate": ("sacks taken", "expected sacks", None),
    "scramble_rate": ("scrambles", "expected scrambles", None),
    "interception_rate": ("interceptions", "expected interceptions", None),
}
TEAM_PULLS = {
    "pass_odds": ("dropbacks", "expected dropbacks", "scrimmage plays"),
    "pace": ("paced seconds", "expected paced seconds", None),
    "completion_odds_allowed": (
        "completions allowed",
        "expected completions allowed",
        "aimed attempts allowed",
    ),
    "pass_scale_allowed": ("yards after catch allowed", "expected yac allowed", None),
    "rush_scale_allowed": ("designed gains allowed", "expected designed gains allowed", None),
    "sack_rate_forced": ("sacks taken allowed", "expected sacks allowed", None),
    "interception_rate_forced": (
        "interceptions allowed",
        "expected interceptions allowed",
        None,
    ),
}
# A receiver's catches are read beside his passers': their completions over expected in the
# games he played, under the prior of ``completion_odds``.
PASSER_LIFT = ("team completions", "team expected completions", "team aimed attempts")


@dataclass(frozen=True)
class FootballInputs:
    """A game's rosters, shares and efficiencies.

    Players are listed away team first, and each team's last player is its ``other`` slot:
    the touches of everyone the gamelog does not hold. A share sums to 1 within a team. An
    ``odds`` field multiplies the odds of a league rate, a ``rate`` field the rate itself and
    a ``scale`` field yards gained; 1 is the league's. Per-player arrays carry one extra
    entry at the end, the sink a thrown-away pass is charged to.

    Attributes:
        tables: The league's play tables.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        receiver_group: ``situation.RECEIVER_GROUP`` of each player.
        rusher_group: ``situation.RUSHER_GROUP`` of each player.
        play_chance: Chance each player is active.
        promoted_chance: The same where a teammate he waits on is not (``roster.active``).
        ahead: (players, players) whether the row's player waits on the column's.
        quarterbacks: Per team, its quarterbacks' player indices in depth order.
        target_share: Share of the team's aimed throws.
        red_zone_target_share: The same inside the 20.
        carry_share: Share of the team's designed runs.
        red_zone_carry_share: The same inside the 20.
        depth_scale: Scale on the air yards of a throw to the player.
        catch_odds: Odds a throw to him is caught, beside any receiver of his passer's.
        after_catch_scale: Scale on his yards after the catch.
        rush_scale: Scale on his yards per carry.
        completion_odds: Odds a pass he throws is caught.
        sack_rate: Rate he is sacked per dropback.
        scramble_rate: Rate he scrambles per dropback.
        interception_rate: Rate his incompletions are intercepted.
        pass_odds: Per team, odds it passes rather than runs.
        pace: Per team, scale on the seconds a running clock takes between its snaps.
        completion_odds_allowed: Per team, its defense's effect on completion odds.
        pass_scale_allowed: Per team, its defense's scale on yards after the catch.
        rush_scale_allowed: Per team, its defense's scale on run yards.
        sack_rate_forced: Per team, its defense's rate of sacks.
        interception_rate_forced: Per team, its defense's rate of interceptions.
        usage_focus: By share, how tightly a game's shares hold to those dealt: the focus of
            the Dirichlet they are drawn as around them (``priors._fit_share``).
        form_sd: The spread of a team's form across games, on its strength's log scale.
        pass_lean_sd: The spread of a team's lean on its odds of a pass across games, in log
            odds.
        same_position: By share, how many times more readily a sitting player's passes to
            a teammate of his position group than to another.
        strength: Per team, the shift on its offense's form (log scale) that the book's
            game line sets.
        playoff: Whether a tie after overtime is played off.
    """

    tables: FootballTables
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    receiver_group: np.ndarray
    rusher_group: np.ndarray
    play_chance: np.ndarray
    promoted_chance: np.ndarray
    ahead: np.ndarray
    quarterbacks: tuple[tuple[int, ...], tuple[int, ...]]
    target_share: np.ndarray
    red_zone_target_share: np.ndarray
    carry_share: np.ndarray
    red_zone_carry_share: np.ndarray
    depth_scale: np.ndarray
    catch_odds: np.ndarray
    after_catch_scale: np.ndarray
    rush_scale: np.ndarray
    completion_odds: np.ndarray
    sack_rate: np.ndarray
    scramble_rate: np.ndarray
    interception_rate: np.ndarray
    pass_odds: np.ndarray
    pace: np.ndarray
    completion_odds_allowed: np.ndarray
    pass_scale_allowed: np.ndarray
    rush_scale_allowed: np.ndarray
    sack_rate_forced: np.ndarray
    interception_rate_forced: np.ndarray
    usage_focus: dict[str, float]
    form_sd: float
    pass_lean_sd: float
    same_position: dict[str, float]
    strength: np.ndarray
    playoff: bool


@dataclass(frozen=True)
class League:
    """What every NFL game's inputs are built from.

    Attributes:
        history: The usage history.
        tables: The play tables.
        rates: The league's rates (``history.baselines``), what ``priors.fit_pulls`` read
            off its games (the ``half_life`` and ``prior`` of every share and multiplier, a
            share's rate by position and rank, ``stale`` and ``same_position``), and
            ``home_edge``: the strength shift a home team plays at, the away team at its
            negative (``anchor.fit_edge``).
    """

    history: History
    tables: FootballTables
    rates: dict


def build_inputs(league: League, game: Game, roster: pd.DataFrame) -> FootballInputs:
    """A game's inputs from what its players and teams did before its date.

    Args:
        league: The league.
        game: The game.
        roster: One row per listed player (``history.past_roster``): ``player id``,
            ``name``, ``position`` (one the baselines hold), ``side`` (0 away, 1 home),
            ``play_chance``, ``promoted_chance``, ``ahead`` (``roster.listed``) and
            ``starter`` (the quarterback expected under center).

    Returns:
        The inputs at the home edge alone, before the weather (``weather.in_weather``).
    """
    history, tables, rates = league.history, league.tables, league.rates
    half_life, prior = rates["half_life"], rates["prior"]
    sides = (game.away, game.home)
    listed = _rated_players(history, rates, game, roster)
    other = {name: rates["share"][stat]["other"] for name, stat in SHARES.items()}
    players = pd.concat(
        [
            frame
            for side, team in enumerate(sides)
            for frame in (listed[listed["side"] == side], _blank(side, f"{team} other", other))
        ]
        + [_blank(0, "", dict.fromkeys(SHARES, 0.0))],
        ignore_index=True,
    )
    passers = players[players["position"] == "QB"].sort_values("depth", ascending=False)
    before = history.teams[history.teams["game_date"] < game.date]
    sums = decayed_sums(before[before["team"].isin(sides)], "team", half_life["team"])
    sums = expected_of_teams(sums.reindex(sides).fillna(0.0), rates)
    return FootballInputs(
        tables=tables,
        teams=sides,
        players=tuple(players["name"][:-1]),
        team=players["side"].to_numpy(),
        receiver_group=players["position"].map(sit.RECEIVER_GROUP).fillna(0).to_numpy(int),
        rusher_group=players["position"].map(sit.RUSHER_GROUP).fillna(0).to_numpy(int),
        play_chance=players["play_chance"].to_numpy(float),
        promoted_chance=players["promoted_chance"].to_numpy(float),
        ahead=waits(players),
        quarterbacks=tuple(tuple(passers.index[passers["side"] == side]) for side in (0, 1)),
        **{name: players[name].to_numpy(float) for name in (*SHARES, *PLAYER_PULLS)},
        **{
            name: multiplier(sums, pull, prior[name]).to_numpy(float)
            for name, pull in TEAM_PULLS.items()
        },
        usage_focus={name: rates["usage_focus"][stat] for name, stat in SHARES.items()},
        form_sd=rates["form_sd"],
        pass_lean_sd=rates["pass_lean_sd"],
        same_position={name: rates["same_position"][stat] for name, stat in SHARES.items()},
        strength=rates["home_edge"] * anchor.EDGE_BY_TEAM,
        playoff=game.playoff,
    )


def position_rank(events: pd.Series, trials: pd.Series, position: list[pd.Series]) -> np.ndarray:
    """Each listed player's rank at his position by share: 0 for the largest.

    Players level on share, as those nobody has seen are, share a rank, and none ranks past
    ``RANKS - 1``.

    Args:
        events: Each player's decayed count.
        trials: His team's count over the same games.
        position: The columns that set one team's position apart from another's.
    """
    own = (events / trials).fillna(0.0)
    rank = own.groupby(position).rank(method="min", ascending=False)
    return rank.clip(upper=RANKS).to_numpy(int) - 1


def _rated_players(history: History, rates: dict, game: Game, roster: pd.DataFrame) -> pd.DataFrame:
    """``roster`` with each player's shares, multipliers and depth as of ``game``'s date."""
    half_life, prior = rates["half_life"], rates["prior"]
    sides = (game.away, game.home)
    listed = roster.reset_index(drop=True)
    players = history.players
    theirs = players[
        (players["game_date"] < game.date) & players["player id"].isin(listed["player id"])
    ]
    # The game itself as one more row per listed player, all zeros: the sums it finds before
    # it are what he brings to the game.
    ahead = pd.DataFrame(0.0, listed.index, theirs.select_dtypes("number").columns).assign(
        **{"player id": listed["player id"], "team": np.take(sides, listed["side"])},
        season=game.season,
    )
    rows = pd.concat([theirs, ahead], ignore_index=True)
    played = pd.Series(rows.index < len(theirs))
    clock = game_clock(rows, "player id", played, **rates["stale"])
    usage = decayed_before(rows, "player id", half_life["usage"], clock)[~played]
    usage = usage.set_axis(listed.index)
    for name, stat in SHARES.items():
        ranks = position_rank(
            usage[stat], usage[f"team {stat}"], [listed["side"], listed["position"]]
        )
        toward = np.array(
            [
                rates["share"][stat][position][rank]
                for position, rank in zip(listed["position"], ranks, strict=True)
            ]
        )
        listed[name] = shrunk(usage[stat], usage[f"team {stat}"], toward, prior[stat])
    skill = expected_of_players(
        decayed_before(rows, "player id", half_life["skill"])[~played].set_axis(listed.index),
        listed["position"],
        rates,
    )
    passer_lift = multiplier(skill, PASSER_LIFT, prior["completion_odds"])
    for name, pull in PLAYER_PULLS.items():
        lift = passer_lift if name == "catch_odds" else 1.0
        listed[name] = multiplier(skill, pull, prior[name], lift)
    # The quarterback named to start leads the depth order, then whoever has dropped back most.
    listed["depth"] = usage["dropbacks"] + listed["starter"] * (1 + usage["dropbacks"].sum())
    return listed


def _blank(side: int, name: str, shares: dict[str, float]) -> pd.DataFrame:
    """One league-average row that always plays: a team's ``other`` slot, or the sink."""
    row = {"player id": name, "name": name, "side": side, "depth": 0.0, "ahead": ()}
    always = {"play_chance": 1.0, "promoted_chance": 1.0}
    return pd.DataFrame([row | always | dict.fromkeys(PLAYER_PULLS, 1.0) | shares])
