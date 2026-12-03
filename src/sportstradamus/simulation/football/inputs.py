"""One football game as the engine reads it, built from what its players and teams have done."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.history import History
from sportstradamus.simulation.football.tables import FootballTables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import decayed_sums, shrunk
from sportstradamus.simulation.sampling import scale_odds

# Games back at which a game counts half: how a player is used moves in weeks, how well he
# plays in months, and a team's ways somewhere between.
USAGE_HALF_LIFE = 5.0
SKILL_HALF_LIFE = 12.0
TEAM_HALF_LIFE = 8.0
# Trials a rate is worth before a player's or a team's own count outweighs the league's:
# team targets or carries for a share, targets for depth and catching, expected yards for the
# run after the catch, carries, a passer's attempts or dropbacks, a team's plays.
SHARE_PRIOR = 40.0
DEPTH_PRIOR = 30.0
CATCH_PRIOR = 80.0
AFTER_CATCH_PRIOR = 200.0
RUSH_PRIOR = 100.0
PASSER_PRIOR = 300.0
TEAM_PRIOR = 250.0
# Stands in for an expected rate nobody has a trial of. The odds ratio read against it is 1
# whatever it is.
_UNSEEN_RATE = 0.5

# Each share the engine reads, and the period store's stat it is a share of.
_SHARES = {
    "target_share": "targets",
    "red_zone_target_share": "red zone targets",
    "carry_share": "designed carries",
    "red_zone_carry_share": "red zone carries",
}
_SKILLS = (
    "depth_scale", "catch_odds", "after_catch_scale", "rush_scale", "completion_odds",
    "sack_rate", "scramble_rate", "interception_rate",
)  # fmt: skip
_TEAM_RATES = (
    "pass_odds", "pace", "completion_odds_allowed", "pass_scale_allowed", "rush_scale_allowed",
    "sack_rate_forced", "interception_rate_forced",
)  # fmt: skip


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
        strength: Per team, the shift on its offense's form (log scale) that the book's
            game line sets.
        kick_odds: Odds a field goal is good, for the weather.
        playoff: Whether a tie after overtime is played off.
    """

    tables: FootballTables
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    receiver_group: np.ndarray
    rusher_group: np.ndarray
    play_chance: np.ndarray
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
    strength: np.ndarray
    kick_odds: float
    playoff: bool


def build_inputs(
    history: History,
    tables: FootballTables,
    league: dict[str, dict],
    game: Game,
    roster: pd.DataFrame,
) -> FootballInputs:
    """A game's inputs from what its players and teams did before its date.

    Args:
        history: The league's usage history.
        tables: The league's play tables.
        league: ``history.baselines`` of the seasons the tables were fitted on.
        game: The game.
        roster: One row per listed player (``history.past_roster``): ``player id``,
            ``name``, ``position`` (one the baselines hold), ``side`` (0 away, 1 home),
            ``play_chance`` and ``starter`` (the quarterback expected under center).

    Returns:
        The inputs at no strength shift and fair weather.
    """
    listed = roster.reset_index(drop=True)
    earlier = history.players[history.players["game_date"] < game.date]
    theirs = earlier[earlier["player id"].isin(listed["player id"])]
    usage = _sums_for(listed, decayed_sums(theirs, "player id", USAGE_HALF_LIFE))
    skill = _sums_for(listed, decayed_sums(theirs, "player id", SKILL_HALF_LIFE))
    for name, stat in _SHARES.items():
        toward = listed["position"].map(league["share"][stat])
        listed[name] = shrunk(usage[stat], usage[f"team {stat}"], toward, SHARE_PRIOR)
    listed = listed.join(_skills(listed["position"], skill, league))
    # The quarterback named to start leads the depth order, then whoever has dropped back most.
    listed["depth"] = usage["dropbacks"] + listed["starter"] * (1 + usage["dropbacks"].sum())

    other = {name: league["share"][stat]["other"] for name, stat in _SHARES.items()}
    sides = (game.away, game.home)
    players = pd.concat(
        [
            frame
            for side, team in enumerate(sides)
            for frame in (listed[listed["side"] == side], _blank(side, f"{team} other", other))
        ]
        + [_blank(0, "", dict.fromkeys(_SHARES, 0.0))],
        ignore_index=True,
    )
    passers = players[players["position"] == "QB"].sort_values("depth", ascending=False)
    before = history.teams[history.teams["game_date"] < game.date]
    sums = decayed_sums(before[before["team"].isin(sides)], "team", TEAM_HALF_LIFE)
    teams = _team_rates(sums.reindex(sides).fillna(0.0), league)
    return FootballInputs(
        tables=tables,
        teams=sides,
        players=tuple(players["name"][:-1]),
        team=players["side"].to_numpy(),
        receiver_group=players["position"].map(sit.RECEIVER_GROUP).fillna(0).to_numpy(int),
        rusher_group=players["position"].map(sit.RUSHER_GROUP).fillna(0).to_numpy(int),
        play_chance=players["play_chance"].to_numpy(float),
        quarterbacks=tuple(tuple(passers.index[passers["side"] == side]) for side in (0, 1)),
        **{name: players[name].to_numpy(float) for name in (*_SHARES, *_SKILLS)},
        **{name: teams[name].to_numpy(float) for name in _TEAM_RATES},
        strength=np.zeros(2),
        kick_odds=1.0,
        playoff=game.playoff,
    )


def _sums_for(listed: pd.DataFrame, sums: pd.DataFrame) -> pd.DataFrame:
    """``sums`` in ``listed``'s row order, zeros for a player with no game behind him."""
    return sums.reindex(listed["player id"]).fillna(0.0).set_axis(listed.index)


def _blank(side: int, name: str, shares: dict[str, float]) -> pd.DataFrame:
    """One league-average row that always plays: a team's ``other`` slot, or the sink."""
    row = {"player id": name, "name": name, "side": side, "play_chance": 1.0, "depth": 0.0}
    return pd.DataFrame([row | dict.fromkeys(_SKILLS, 1.0) | shares])


def _odds_over_expected(
    made: pd.Series,
    expected: pd.Series,
    tries: pd.Series,
    prior: float,
    lift: pd.Series | float = 1.0,
) -> pd.Series:
    """Odds ratio of a success rate to the rate expected of those tries.

    Args:
        made: Successes.
        expected: Successes a league-average player would have had from the same tries.
        tries: Trials.
        prior: Trials the rate is pulled toward the expected one by.
        lift: Odds ratio already owed to someone else (a passer's part of his receiver's
            catches), taken out of the answer.
    """
    fair = scale_odds((expected / tries).where(tries > 0, _UNSEEN_RATE), lift)
    rate = shrunk(made, tries, fair, prior)
    return (rate / (1 - rate)) / (fair / (1 - fair))


def _skills(position: pd.Series, skill: pd.DataFrame, league: dict[str, dict]) -> pd.DataFrame:
    """Each listed player's efficiencies beside the league's, from his decayed sums."""
    air = np.asarray(league["gain"]["air"])[position.map(sit.RECEIVER_GROUP).fillna(0).astype(int)]
    run = np.asarray(league["gain"]["run"])[position.map(sit.RUSHER_GROUP).fillna(0).astype(int)]
    rate = league["rate"]
    passer_lift = _odds_over_expected(
        skill["team completions"],
        skill["team expected completions"],
        skill["team aimed attempts"],
        PASSER_PRIOR,
    )
    missed = skill["attempts"] - skill["completions"]
    return pd.DataFrame(
        {
            "depth_scale": shrunk(
                skill["air gains"], skill["depth targets"] * air, 1.0, DEPTH_PRIOR * air
            ),
            "catch_odds": _odds_over_expected(
                skill["receptions"],
                skill["expected receptions"],
                skill["targets"],
                CATCH_PRIOR,
                passer_lift,
            ),
            "after_catch_scale": shrunk(
                skill["yards after catch"], skill["expected yac"], 1.0, AFTER_CATCH_PRIOR
            ),
            "rush_scale": shrunk(
                skill["designed gains"], skill["designed carries"] * run, 1.0, RUSH_PRIOR * run
            ),
            "completion_odds": _odds_over_expected(
                skill["completions"],
                skill["expected completions"],
                skill["aimed attempts"],
                PASSER_PRIOR,
            ),
            "sack_rate": _beside(skill["sacks taken"], skill["dropbacks"], rate["sack"]),
            "scramble_rate": _beside(skill["scrambles"], skill["dropbacks"], rate["scramble"]),
            "interception_rate": _beside(skill["interceptions"], missed, rate["interception"]),
        }
    )


def _beside(events: pd.Series, trials: pd.Series, league_rate: float) -> pd.Series:
    """A passer's rate as a multiple of the league's."""
    return shrunk(events, trials, league_rate, PASSER_PRIOR) / league_rate


def _team_rates(sums: pd.DataFrame, league: dict[str, dict]) -> pd.DataFrame:
    """Each team's play calling, pace and defense beside the league's, from its decayed sums."""
    rate = league["rate"]
    run = league["gain"]["run"][sit.RUSHER_GROUP["RB"]]
    missed = sums["attempts allowed"] - sums["completions allowed"]
    return pd.DataFrame(
        {
            "pass_odds": _odds_over_expected(
                sums["dropbacks"], sums["expected dropbacks"], sums["scrimmage plays"], TEAM_PRIOR
            ),
            "pace": shrunk(
                sums["paced seconds"],
                sums["paced plays"] * rate["pace"],
                1.0,
                TEAM_PRIOR * rate["pace"],
            ),
            "completion_odds_allowed": _odds_over_expected(
                sums["completions allowed"],
                sums["expected completions allowed"],
                sums["aimed attempts allowed"],
                TEAM_PRIOR,
            ),
            "pass_scale_allowed": shrunk(
                sums["yards after catch allowed"], sums["expected yac allowed"], 1.0, TEAM_PRIOR
            ),
            "rush_scale_allowed": shrunk(
                sums["designed gains allowed"],
                sums["designed carries allowed"] * run,
                1.0,
                TEAM_PRIOR * run,
            ),
            "sack_rate_forced": shrunk(
                sums["sacks taken allowed"], sums["dropbacks allowed"], rate["sack"], TEAM_PRIOR
            )
            / rate["sack"],
            "interception_rate_forced": shrunk(
                sums["interceptions allowed"], missed, rate["interception"], TEAM_PRIOR
            )
            / rate["interception"],
        }
    )
