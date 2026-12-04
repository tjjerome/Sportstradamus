"""NFL usage by game, as the inputs read it, and the league rates it is measured against."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import roster
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.inputs import Game

GAME = ["game_id", "game_date", "season", "week", "season_type"]
# A player's share is of his team's count of the same name in the games he played.
SHARED = ["targets", "red zone targets", "designed carries", "red zone carries"]
# Team counts each player row also carries, to read his catches beside his passer's.
TEAM_TOTALS = [*SHARED, "aimed attempts", "completions", "expected completions"]
# A roster lists a player while he was part of one of his team's last few games: one who
# sits is absent, his share handed to those who play, and longer gone the others' own shares
# already show it. Five reach a player back from injured reserve, who has missed four.
RECENT_GAMES = 5
# The fewest touches (targets, designed carries and dropbacks) of each tier of a player's
# part in a game above the lowest: who goes on to play the next one rises with them, from
# 85 % of those on the field without a touch to 98 % of those with 13 or more.
TOUCH_TIERS = (1, 2, 4, 7, 13, 26)
# A quarterback's tiers sit above those, apart: one with a dozen plays came on in relief and
# plays the next game a third of the time, where a back with a dozen is a regular.
PASSER_TIERS = (13, 26)
TIERS = len(TOUCH_TIERS) + len(PASSER_TIERS) + 2
# What a defense allowed is what the offense it faced did.
ALLOWED = [
    "aimed attempts", "completions", "expected completions", "attempts", "interceptions",
    "yards after catch", "expected yac", "designed carries", "designed gains", "sacks taken",
]  # fmt: skip


@dataclass(frozen=True)
class History:
    """Every stored game, oldest first.

    Attributes:
        players: One row per player and game: the period store's stats summed over the
            game, his ``position``, his ``tier`` (``tiers``), and his team's ``team <stat>``
            for each of ``TEAM_TOTALS``.
        teams: One row per team and game: its points and play counts, its players' summed
            ``ALLOWED`` stats, and the opponent's dropbacks and ``ALLOWED`` stats under
            ``<stat> allowed``.
        names: Display name by player id.
        positions: Position by player id.
    """

    players: pd.DataFrame
    teams: pd.DataFrame
    names: pd.Series
    positions: pd.Series


def load_history(
    periodlog: pd.DataFrame,
    period_scores: pd.DataFrame,
    fielded: pd.DataFrame,
    gamelog: pd.DataFrame,
) -> History:
    """The period store summed to games, with each player's position from the gamelog.

    A player the gamelog does not hold (a lineman, a fullback it never listed) has no row of
    his own; his touches still count in his team's totals, and the engine plays them through
    the team's ``other`` slot. One who took the field in a game the play-by-play credits him
    no touch in has a row of zeros for it: left out, his shares would be read off his better
    days and he would pass for absent, his share handed to his teammates.

    Args:
        periodlog: The period store's player rows.
        period_scores: Its team rows.
        fielded: Its rows of who took the field (``usage.fielded``).
        gamelog: The gamelog's ``player id``, ``player display name`` and ``position``.
    """
    listed = gamelog.drop_duplicates("player id", keep="last").set_index("player id")
    keys = [*GAME, "team", "player id"]
    scores = (
        period_scores.drop(columns="qtr")
        .groupby([*GAME, "team", "opponent", "home"], as_index=False)
        .sum()
    )
    touched = periodlog.drop(columns="qtr").groupby(keys, as_index=False).sum()
    played = fielded[["game_id", "team", "player id"]].merge(
        scores[[*GAME, "team"]], on=["game_id", "team"]
    )
    untouched = played.merge(touched[["game_id", "player id"]], how="left", indicator=True)
    untouched = untouched.loc[untouched["_merge"] == "left_only", keys]
    players = pd.concat([touched, untouched], ignore_index=True).fillna(0.0)
    by_team = players.groupby(["game_id", "team"])
    for stat in TEAM_TOTALS:
        players[f"team {stat}"] = by_team[stat].transform("sum")
    offense = players.groupby(["game_id", "team"], as_index=False)[ALLOWED].sum()
    teams = scores.merge(offense, on=["game_id", "team"])
    faced = teams[["game_id", "team", "dropbacks", *ALLOWED]].rename(columns={"team": "opponent"})
    teams = teams.merge(faced, on=["game_id", "opponent"], suffixes=("", " allowed"))
    players["position"] = players["player id"].map(listed["position"])
    players = players.dropna(subset="position")
    players = players.assign(tier=tiers(players))
    return History(
        players=_dated(players),
        teams=_dated(teams),
        names=listed["player display name"],
        positions=listed["position"],
    )


def tiers(players: pd.DataFrame) -> np.ndarray:
    """The tier of each player's part in a game, 0 the smallest, by his touches in it.

    Args:
        players: ``History.players`` rows: ``position``, ``targets``, ``designed carries``
            and ``dropbacks``.

    Returns:
        ``TIERS`` tiers: ``TOUCH_TIERS``' bands, then ``PASSER_TIERS``' for a quarterback.
    """
    touches = players["targets"] + players["designed carries"] + players["dropbacks"]
    passer = len(TOUCH_TIERS) + 1 + np.searchsorted(PASSER_TIERS, touches, side="right")
    other = np.searchsorted(TOUCH_TIERS, touches, side="right")
    return np.where(players["position"] == "QB", passer, other)


def past_roster(history: History, game: Game) -> pd.DataFrame:
    """The roster of a game already played, as ``inputs.build_inputs`` reads one.

    ``roster.past`` of the game, with each player's name and position and the quarterback
    who took his team's first dropback as its starter.
    """
    listed = roster.past(history.players, game, RECENT_GAMES)
    played = history.players[history.players["game_id"] == game.game_id]
    started = played.loc[played["starts"] > 0, "player id"]
    return listed.assign(
        name=listed["player id"].map(history.names),
        position=listed["player id"].map(history.positions),
        starter=listed["player id"].isin(started),
    )


def listed_roster(
    history: History, game: Game, report: pd.DataFrame, play_share: Mapping
) -> pd.DataFrame:
    """The roster a run before the game can know, as ``inputs.build_inputs`` reads one.

    ``roster.listed`` of the game, with each player's name and position. A team's starter
    is the quarterback who started most lately among those the report leaves a chance to
    play.

    Args:
        history: The usage history.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``.
        play_share: The league's ``play_share`` (``league._play_shares``).
    """
    listed = roster.listed(history.players, game, report, play_share)
    players = history.players
    starts = players.loc[
        (players["game_date"] < game.date) & (players["starts"] > 0), ["player id", "game_date"]
    ]
    started = starts.drop_duplicates("player id", keep="last")
    last_start = listed["player id"].map(started.set_index("player id")["game_date"])
    last_start = last_start.where(listed["play_chance"] > 0)
    return listed.assign(
        name=listed["player id"].map(history.names),
        position=listed["player id"].map(history.positions),
        starter=last_start == last_start.groupby(listed["side"]).transform("max"),
    )


def games_of(teams: pd.DataFrame) -> list[Game]:
    """The games among ``history.teams`` rows, in their order."""
    return [
        Game(
            "NFL",
            row.game_id,
            row.game_date,
            row.season,
            row.opponent,
            row.team,
            row.season_type == "POST",
        )
        for row in teams[teams["home"]].itertuples()
    ]


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.assign(game_date=pd.to_datetime(frame["game_date"]))
    return frame.sort_values(["game_date", "game_id"], ignore_index=True)


def baselines(history: History) -> dict[str, dict[str, float]]:
    """The league rates a player's or a team's own are measured against.

    Returns:
        ``share``: by ``SHARED`` stat, a listed player's mean share by position, and
        ``other`` for the share that goes to players the gamelog does not list. ``gain``:
        mean air yards gained per target by receiver group and mean yards gained per designed
        carry by rusher group, in group order. ``rate``: sacks and scrambles per dropback
        and interceptions per incompletion.
    """
    players = history.players
    share = {}
    for stat in SHARED:
        of_team = players[stat] / players[f"team {stat}"]
        listed = players[stat].groupby([players["game_id"], players["team"]]).sum()
        totals = players.groupby(["game_id", "team"])[f"team {stat}"].first()
        share[stat] = {
            **of_team.groupby(players["position"]).mean().to_dict(),
            "other": 1 - listed.sum() / totals.sum(),
        }
    receivers = players.groupby(players["position"].map(sit.RECEIVER_GROUP).fillna(0))
    rushers = players.groupby(players["position"].map(sit.RUSHER_GROUP).fillna(0))
    sums = players[["sacks taken", "scrambles", "dropbacks", "interceptions"]].sum()
    passes = players[["attempts", "completions"]].sum()
    return {
        "share": share,
        "gain": {
            "air": (receivers["air gains"].sum() / receivers["depth targets"].sum()).tolist(),
            "run": (rushers["designed gains"].sum() / rushers["designed carries"].sum()).tolist(),
        },
        "rate": {
            "sack": sums["sacks taken"] / sums["dropbacks"],
            "scramble": sums["scrambles"] / sums["dropbacks"],
            "interception": sums["interceptions"] / (passes["attempts"] - passes["completions"]),
        },
    }


def expected_of_players(sums: pd.DataFrame, position: pd.Series, league: dict) -> pd.DataFrame:
    """``sums`` with what a league-average player of the position would have had from the same tries.

    The ``expected`` columns the play-by-play does not carry itself: yards gained in the air
    and on designed runs, sacks, scrambles and interceptions.
    """
    air = np.asarray(league["gain"]["air"])[position.map(sit.RECEIVER_GROUP).fillna(0).astype(int)]
    run = np.asarray(league["gain"]["run"])[position.map(sit.RUSHER_GROUP).fillna(0).astype(int)]
    rate = league["rate"]
    missed = sums["attempts"] - sums["completions"]
    return sums.assign(
        **{
            "expected air gains": sums["depth targets"] * air,
            "expected designed gains": sums["designed carries"] * run,
            "expected sacks": sums["dropbacks"] * rate["sack"],
            "expected scrambles": sums["dropbacks"] * rate["scramble"],
            "expected interceptions": missed * rate["interception"],
        }
    )


def expected_of_teams(sums: pd.DataFrame, league: dict) -> pd.DataFrame:
    """``sums`` with what a league-average team would have had, or allowed, from the same tries."""
    rate = league["rate"]
    missed = sums["attempts allowed"] - sums["completions allowed"]
    return sums.assign(
        **{
            "expected designed gains allowed": sums["designed carries allowed"]
            * league["gain"]["run"][sit.RUSHER_GROUP["RB"]],
            "expected sacks allowed": sums["dropbacks allowed"] * rate["sack"],
            "expected interceptions allowed": missed * rate["interception"],
        }
    )
