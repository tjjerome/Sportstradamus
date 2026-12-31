"""Hockey games as the inputs read them, and the league rates they are measured against."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import roles, roster
from sportstradamus.simulation.hockey.plays import MINOR, ON_ICE, PENALTY_SECONDS
from sportstradamus.simulation.inputs import Game
from sportstradamus.stats.nhl_reports import game_season

GAME = ["game_id", "game_date", "season"]
GOALIE = "G"
# A roster lists a skater while he was part of one of his team's last few games, as the
# basketball one does: longer gone, he is hurt, sent down or traded.
RECENT_GAMES = 8
# Games back a team's goalies are listed from: a backup starts one in four, so a fortnight
# without a game of his is no sign he has left.
GOALIE_GAMES = 20
# The fewest minutes a game of each tier of a skater's part above the lowest: a fourth-liner
# plays under ten, a first-line forward eighteen, a first-pair defenseman twenty-three.
TIER_MINUTES = (10.0, 13.0, 16.0, 19.0, 22.0)
TIERS = len(TIER_MINUTES) + 1
# Each rate of a skater the engine reads: the count it is of, the tries it is out of, and
# whether it is read beside the league's as an odds ratio or as a plain multiple. A ``shot``,
# ``block`` or ``hit`` minute and a ``goal chance`` count at the league's level of their day
# (``levels.leveled``), as do the tries of a team and of a goalie called ``due``.
PLAYER_RATES: roles.Rates = {
    "shot": ("even shots", "shot minutes", False),
    "power_play_shot": ("pp shots", "team pp shots", False),
    "finish": ("net goals", "goal chances", False),
    "assist": ("even assists", "ice even goals", False),
    "power_play_assist": ("pp assists", "mates pp goals", False),
    "block": ("blocked", "block minutes", False),
    "hit": ("hits", "hit minutes", False),
    "faceoff": ("faceOffsTaken", "minutes", False),
    "faceoff_win": ("faceOffWins", "faceOffsTaken", True),
}
# The same of a team: how often it is short-handed and has the other short-handed, the shots
# it takes on a power play and allows at any strength, and how many of its shots are blocked
# and of its skaters hit. A goalie's is the goals he lets in of those his shots were worth.
TEAM_RATES: roles.Rates = {
    "penalties_taken": ("power plays allowed", "power plays due", False),
    "penalties_drawn": ("power plays", "power plays due", False),
    "power_play": ("pp shots", "pp due", False),
    "shots_allowed": ("shots allowed", "shots due", False),
    "blocks_faced": ("blocked allowed", "block minutes", False),
    "hits_faced": ("hits allowed", "hit minutes", False),
}
GOALIE_RATES: roles.Rates = {"goals_allowed": ("goalsAgainst", "goals due", False)}
# The period of a ``History.periods`` row that is of the whole game.
WHOLE_GAME = 0
_BOX = ["goals", "assists", "shots", "blocked", "hits", "faceOffWins", "faceOffsTaken", "saves",
        "goalsAgainst", "powerPlayPoints", "pp goals", "pp assists", "pp shots", "empty goals",
        "pp faced"]  # fmt: skip


@dataclass(frozen=True)
class History:
    """Every stored game, oldest first.

    Attributes:
        players: One row per skater and game: his box, ``minutes`` on the ice, his ``ice`` (how
            many of his team's five skaters he was on average), his ``position`` (C, W or D),
            his ``tier`` (``TIER_MINUTES``), the goals the league scores off as many shots of
            his at each strength (``chances``), and his team's goals he could have assisted.
        goalies: One row per goalie and game: his box, his ``minutes``, the goals the league
            scores off the shots he faced (``chances``), and whether he ``started``.
        teams: One row per team and game: its counts, the other team's under ``<stat>
            allowed``, each side's ``pp seconds``, the final ``score`` a shootout's goal counts
            in, the shots the league takes in its time at each strength (``shot chances``),
            and its ``power plays`` (their seconds, in minors).
        periods: The store's box by player and period, with a row at ``WHOLE_GAME`` for each
            player of a game that holds what no period's does: his ``SEC`` on the ice and
            whether he was in net for the ``win``.
        games: The store's ``games``, by ``game_id``.
        names: Display name by player id.
        positions: Position by player id, a goalie's ``GOALIE``.
        levels: The league's level of each kind at the start of each game day, and after the
            last; None until ``levels.leveled`` has read them, with the tries they scale.
    """

    players: pd.DataFrame
    goalies: pd.DataFrame
    teams: pd.DataFrame
    periods: pd.DataFrame
    games: pd.DataFrame
    names: pd.Series
    positions: pd.Series
    levels: pd.DataFrame | None = None


def load_history(box: pd.DataFrame, games: pd.DataFrame, gamelog: pd.DataFrame) -> History:
    """The store's box summed to games, with each player's ice time from the gamelog.

    Args:
        box: The play-by-play store's ``box``.
        games: Its ``games``.
        gamelog: The league's gamelog. Its counts leave out a shot or two a game, so the
            store's stand wherever it has them.
    """
    games = games.set_index("game_id")
    log = gamelog.assign(
        game_id=gamelog["gameId"].astype(str), **{"player id": gamelog["playerId"].astype(int)}
    )
    log = log[log["game_id"].isin(games.index)]
    listed = log.drop_duplicates("player id", keep="last").set_index("player id")
    summed = box.drop(columns="period").groupby(["game_id", "player"])[_BOX].sum()
    columns = ["game_id", "team", "opponent", "player id", "position"]
    rows = log[columns].assign(
        game_date=pd.to_datetime(log["gameDate"]),
        season=game_season(log["gameId"]),
        home=log["team"].to_numpy() == log["game_id"].map(games["home"]).to_numpy(),
        minutes=log["timeOnIce"],
        playoff=log["game_id"].map(games["playoff"]).to_numpy(dtype=bool),
        games=1.0,
    )
    rows = rows.join(summed, on=["game_id", "player id"]).fillna(dict.fromkeys(_BOX, 0.0))
    skaters = rows[rows["position"] != GOALIE]
    conversion = _conversion(skaters)
    skaters = skaters.assign(
        chances=_chances(skaters["shots"], skaters["pp shots"], conversion),
        **{"net goals": skaters["goals"] - skaters["empty goals"]},
    )
    teams = _teams(skaters, games)
    own = skaters[["game_id", "team"]].merge(teams, how="left").set_index(skaters.index)
    ice = skaters["minutes"] * ON_ICE / own["skater minutes"]
    even_goals = own["goals"] - own["pp goals"] - own["empty goals"]
    own_even_goals = skaters["goals"] - skaters["pp goals"] - skaters["empty goals"]
    skaters = skaters.assign(
        ice=ice,
        tier=roles.tiers(skaters["minutes"], TIER_MINUTES),
        **{
            "even shots": skaters["shots"] - skaters["pp shots"],
            "even assists": skaters["assists"] - skaters["pp assists"],
            "team pp shots": own["pp shots"],
            # He assists his teammates' goals alone, and all of his own fall while he is on.
            "ice even goals": (even_goals * ice / ON_ICE - own_even_goals).clip(lower=0.0),
            "mates pp goals": own["pp goals"] - skaters["pp goals"],
        },
    )
    goalies = rows[rows["position"] == GOALIE]
    faced = goalies["saves"] + goalies["goalsAgainst"]
    goalies = goalies.assign(
        started=_started(goalies, box),
        chances=_chances(faced, goalies["pp faced"], conversion),
    )
    return History(
        players=_dated(skaters),
        goalies=_dated(goalies),
        teams=_dated(teams),
        periods=pd.concat([box, _whole_games(rows, games)], ignore_index=True).fillna(0.0),
        games=games,
        names=listed["playerName"],
        positions=listed["position"],
    )


def _whole_games(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """``History.periods``' rows at ``WHOLE_GAME``, one for each of ``rows``."""
    ended = games.loc[rows["game_id"]]
    won = rows["home"].to_numpy() == (ended["home_score"] > ended["away_score"]).to_numpy()
    return rows[["game_id", "team"]].assign(
        player=rows["player id"],
        period=WHOLE_GAME,
        SEC=rows["minutes"] * 60,
        win=(won & (rows["position"] == GOALIE)).astype(float),
    )


def _teams(skaters: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """``History.teams``."""
    allowed = ["goals", "shots", "blocked", "hits"]
    sums = [*allowed, "pp goals", "pp shots", "empty goals", "net goals", "chances", "minutes"]
    keys = [*GAME, "team", "opponent", "home", "playoff"]
    teams = skaters.groupby(keys, as_index=False)[sums].sum()
    teams = teams.rename(columns={"minutes": "skater minutes"})
    home, ended = teams["home"], games.loc[teams["game_id"]]
    up = pd.Series(np.where(home, ended["home_power_play"], ended["away_power_play"]), teams.index)
    minutes = teams["skater minutes"] / ON_ICE
    even = minutes * 60 - up
    up_rate = teams["pp shots"].sum() / up.sum()
    even_rate = (teams["shots"] - teams["pp shots"]).sum() / even.sum()
    teams = teams.assign(
        games=1.0,
        minutes=minutes,
        score=np.where(home, ended["home_score"], ended["away_score"]),
        **{
            "pp seconds": up,
            "power plays": up / PENALTY_SECONDS[MINOR],
            "shot chances": up_rate * up + even_rate * even,
        },
    )
    faced = teams[["game_id", "team", *allowed, "power plays", "shot chances"]]
    faced = faced.rename(columns={"team": "opponent"})
    return teams.merge(faced, on=["game_id", "opponent"], suffixes=("", " allowed"))


def _conversion(skaters: pd.DataFrame) -> tuple[float, float]:
    """The share of the league's shots on a goalie that score: even strength, power play."""
    of = skaters[["goals", "shots", "pp goals", "pp shots", "empty goals"]].sum()
    goals = of["goals"] - of["pp goals"] - of["empty goals"]
    shots = of["shots"] - of["pp shots"] - of["empty goals"]
    return goals / shots, of["pp goals"] / of["pp shots"]


def _chances(shots: pd.Series, power_play: pd.Series, conversion: tuple[float, float]) -> pd.Series:
    """Goals the league scores off so many shots, so many of them on a power play."""
    even, up = conversion
    return even * (shots - power_play) + up * power_play


def _started(goalies: pd.DataFrame, box: pd.DataFrame) -> np.ndarray:
    """Whether each goalie's row is his team's starter: who was shot at first, then most."""
    faced = box.assign(faced=box["saves"] + box["goalsAgainst"])
    first = faced[(faced["period"] == 1) & (faced["faced"] > 0)].groupby(["game_id", "player"])
    early = first["faced"].sum().reindex(
        pd.MultiIndex.from_frame(goalies[["game_id", "player id"]]), fill_value=0
    )  # fmt: skip
    ranked = goalies[["game_id", "team", "minutes"]].assign(early=early.to_numpy() > 0)
    ranked = ranked.sort_values(["early", "minutes"], ascending=False)
    return goalies.index.isin(ranked.drop_duplicates(["game_id", "team"]).index)


def past_roster(history: History, game: Game) -> pd.DataFrame:
    """The roster of a game already played, as ``inputs.build_inputs`` reads one.

    ``roster.past`` of its skaters; its goalies are those who were in net in it, the one who
    started at a ``start_chance`` of 1, and those its team had of late (``goalies_of``).
    """
    here = history.goalies[history.goalies["game_id"] == game.game_id]
    here = pd.DataFrame(
        {"player id": here["player id"], "side": (here["team"] == game.home).astype(int)}
    )
    goalies = pd.concat([here, goalies_of(history, game)]).drop_duplicates("player id")
    started = history.goalies.loc[history.goalies["started"], ["game_id", "player id"]]
    started = started.loc[started["game_id"] == game.game_id, "player id"]
    chance = goalies["player id"].isin(started).astype(float)
    skaters = roster.past(history.players, game, RECENT_GAMES)
    return named(history, skaters, goalies.assign(start_chance=chance))


def goalies_of(history: History, game: Game) -> pd.DataFrame:
    """The goalies each side may dress: those who were in net for it in its last games.

    Returns:
        ``player id`` and ``side``, each side's latest in net first.
    """
    earlier = history.goalies[history.goalies["game_date"] < game.date]
    # A goalie who has since played for another team was traded.
    last = earlier.drop_duplicates("player id", keep="last")
    sides = []
    for side, team in enumerate((game.away, game.home)):
        theirs = last[last["team"] == team]
        dates = earlier.loc[earlier["team"] == team, "game_date"].drop_duplicates()
        lately = theirs.loc[theirs["game_date"].isin(dates.tail(GOALIE_GAMES)), "player id"]
        sides.append(pd.DataFrame({"player id": lately[::-1], "side": side}))
    return pd.concat(sides, ignore_index=True)


def named(history: History, skaters: pd.DataFrame, goalies: pd.DataFrame) -> pd.DataFrame:
    """Skaters and goalies as one roster, each with his name and position."""
    goalies = goalies.assign(play_chance=0.0, promoted_chance=0.0, ahead=[()] * len(goalies))
    both = pd.concat([skaters.assign(start_chance=0.0), goalies], ignore_index=True)
    return both.assign(
        name=both["player id"].map(history.names),
        position=both["player id"].map(history.positions),
    )


def listed_roster(
    history: History, game: Game, report: pd.DataFrame, play_share: Mapping, goalies: pd.DataFrame
) -> pd.DataFrame:
    """The roster a run before the game can know, as ``inputs.build_inputs`` reads one.

    ``roster.listed`` of the skaters. Any teammate the report names may stand ahead of a
    skater of his own group, forwards or defense.

    Args:
        history: The games before it.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``.
        play_share: The league's ``play_share`` (``past.play_shares``).
        goalies: ``listed_goalies``.
    """
    return named(
        history, roster.listed(by_group(history.players), game, report, play_share), goalies
    )


def listed_goalies(
    history: History, game: Game, report: pd.DataFrame, starters: Mapping[str, int], share: float
) -> pd.DataFrame:
    """The goalies each side may dress, at their chances to start.

    The one a run saw named starts at the share the named do. The rest of the chance, all of
    it where nobody was named, goes to the others by how many of the team's last
    ``GOALIE_GAMES`` games each started, but to none the report lists.

    Args:
        history: The games before it.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``.
        starters: By team, the id of the goalie named to start (``league.named_starters``).
        share: The share of goalies so named who started.

    Returns:
        ``player id``, ``side`` and ``start_chance``.
    """
    goalies = goalies_of(history, game)
    earlier = history.goalies[history.goalies["game_date"] < game.date]
    starts = earlier[earlier["started"]]
    sides = []
    for side, team in enumerate((game.away, game.home)):
        ids = goalies.loc[goalies["side"] == side, "player id"]
        lately = starts.loc[starts["team"] == team, "player id"].tail(GOALIE_GAMES)
        chance = ids.map(lately.value_counts()).fillna(0.0).set_axis(ids)
        chance[chance.index.isin(report.loc[report["team"] == team, "player id"])] = 0.0
        starter = starters.get(team)
        if starter is not None:
            others = chance.drop(starter, errors="ignore")
            left = others * (1 - share) / others.sum() if others.any() else others
            chance = pd.concat([pd.Series({starter: share}), left])
        sides.append(
            pd.DataFrame({"player id": chance.index, "side": side, "start_chance": chance.values})
        )
    return pd.concat(sides, ignore_index=True)


def by_group(players: pd.DataFrame) -> pd.DataFrame:
    """``players`` with each one's ``position`` his group's: who may stand ahead of whom."""
    return players.assign(position=group(players["position"]))


def group(position: pd.Series) -> np.ndarray:
    """``D`` for a defenseman and ``F`` for a forward: the two a team's ice time is dealt in."""
    return np.where(position == "D", "D", "F")


def games_of(teams: pd.DataFrame, league: str = "NHL") -> list[Game]:
    """The games among ``history.teams`` rows, in their order."""
    return [
        Game(league, row.game_id, row.game_date, row.season, row.opponent, row.team, row.playoff)
        for row in teams[teams["home"]].itertuples()
    ]


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["game_date", "game_id"], kind="stable", ignore_index=True)


def baselines(history: History) -> dict[str, dict]:
    """The league rates a player's or a team's own are measured against.

    Returns:
        ``rate``: by ``PLAYER_RATES`` name, the league's rate by role (``roles.role_rates``);
        by ``TEAM_RATES`` and ``GOALIE_RATES`` name, the league's.
        ``minutes``: a skater's mean of a game he plays. ``a_minute``: a side's even shots,
        blocks and hits a minute, by the rate each is of. ``ice``: by group (``group``), how
        many of a side's five it has out. ``new_ice``: the same of one newcomer of it, who
        missed his team's game before.
    """
    players, teams, goalies = history.players, history.teams, history.goalies
    rate = roles.role_rates(players, PLAYER_RATES, "minutes", TIER_MINUTES)
    for frame, rates in ((teams, TEAM_RATES), (goalies, GOALIE_RATES)):
        for name, (events, tries, _) in rates.items():
            rate[name] = frame[events].sum() / frame[tries].sum()
    part = group(players["position"])
    order = teams.groupby("team").cumcount().to_frame("turn").join(teams[["game_id", "team"]])
    turn = players[["game_id", "team"]].merge(order, how="left")["turn"]
    missed = turn.groupby([players["player id"], players["team"]]).diff() != 1
    return {
        "rate": rate,
        "minutes": players["minutes"].mean(),
        "a_minute": {
            name: players[PLAYER_RATES[name][0]].sum() / teams[PLAYER_RATES[name][1]].sum()
            for name in ("shot", "block", "hit")
        },
        "ice": (players["ice"].groupby(part).sum() / len(teams)).to_dict(),
        "new_ice": players.loc[missed, "ice"].groupby(part[missed]).median().to_dict(),
    }
