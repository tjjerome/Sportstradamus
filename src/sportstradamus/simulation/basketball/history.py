"""Basketball games as the inputs read them, and the league rates they are measured against."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import roster
from sportstradamus.simulation.basketball.plays import ON_COURT, RULES
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import shrunk

GAME = ["game_id", "game_date", "season"]
# A roster lists a player while he was part of one of his team's last few games. Of those
# nobody names, half who have missed two still play the next and a quarter who have missed
# seven; longer gone, a player has left the rotation or the team.
RECENT_GAMES = 8
# The fewest minutes of each tier of a player's part in a game above the lowest: who goes on
# to play the next one rises with them, from half of those under five minutes to nearly all
# of those past twenty.
MINUTE_TIERS = (5, 12, 20, 28, 34)
TIERS = len(MINUTE_TIERS) + 1
# Tries a role's rate is pulled toward its position's by: a role seen for thousands keeps
# its own, and one nobody was seen in reads its position's.
ROLE_PRIOR = 50.0
# The box counts a team's rows are summed to, its own and (``<stat> allowed``) the other team's.
TEAM_COUNTS = ["PTS", "plays", "TOV", "trips", "FGA", "FG3A", "FG3M", "twos", "twos made"]
# Each rate of a player the engine reads: the box count it is of, the tries it is out of, and
# whether it is read beside the league's as an odds ratio (a share of his own tries) or as a
# plain multiple (a share of what happened while he was on the court).
PLAYER_RATES = {
    "usage": ("plays", "court plays", False),
    "turnover": ("TOV", "plays", True),
    "trip": ("trips", "plays", True),
    "three": ("FG3A", "FGA", True),
    "make_two": ("twos made", "twos", True),
    "make_three": ("FG3M", "FG3A", True),
    "free_throw": ("FTM", "FTA", True),
    "assist": ("AST", "court makes", False),
    "offensive_board": ("OREB", "court own boards", False),
    "defensive_board": ("DREB", "court their boards", False),
    "steal": ("STL", "court turnovers", False),
    "block": ("BLK", "court misses", False),
    "foul": ("PF", "court their plays", False),
    "and_one": ("fouled twos", "twos made", True),
    "technical": ("technical throws", "court technical throws", False),
}
# The same of a team: the plays its games fit into a second, and what its defense allows.
TEAM_RATES = {
    "pace": ("game plays", "paced seconds", False),
    "turnovers_forced": ("TOV allowed", "plays allowed", False),
    "trips_allowed": ("trips allowed", "plays allowed", False),
    "threes_allowed": ("FG3A allowed", "FGA allowed", True),
    "twos_made_allowed": ("twos made allowed", "twos allowed", True),
    "threes_made_allowed": ("FG3M allowed", "FG3A allowed", True),
}


@dataclass(frozen=True)
class History:
    """Every stored game, oldest first.

    Attributes:
        players: One row per player and game: his box, ``trips`` to the line without a shot
            counted, the ``plays`` he ended, his ``seconds`` on the court and those scaled
            to a regulation game (``regulation seconds``), his ``position``, his ``tier``
            (``tiers``) and what happened while he was on the court (the ``court`` columns:
            his team's or the other's count over the game, times his share of it; ``court
            makes`` are his teammates' alone).
        teams: One row per team and game: its ``TEAM_COUNTS``, the other team's under
            ``<stat> allowed``, the game's ``paced seconds`` and both teams' ``game plays``.
        periods: The store's box by player and period, for a game's first half.
        names: Display name by player id.
        positions: Position by player id.
    """

    players: pd.DataFrame
    teams: pd.DataFrame
    periods: pd.DataFrame
    names: pd.Series
    positions: pd.Series


def load_history(box: pd.DataFrame, gamelog: pd.DataFrame, league: str = "NBA") -> History:
    """The play-by-play store's box summed to games, with each player's position from the gamelog.

    A player the gamelog does not hold (it lists nobody under a minute) has no row of his
    own; his plays still count in his team's totals, and the engine plays them through the
    team's ``other`` slot.

    Args:
        box: ``usage.read_box``'s frame: a row per game, team, player and period.
        gamelog: The league's gamelog.
        league: Its ``plays.RULES`` scale a game with overtime to a regulation one.
    """
    listed = gamelog.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")
    games = gamelog.drop_duplicates(["GAME_ID", "TEAM_ABBREVIATION"]).rename(
        columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "team", "OPP": "opponent"}
    )
    games = games.assign(
        game_date=pd.to_datetime(games["GAME_DATE"]),
        season=games["SEASON_YEAR"].str[:4].astype(int),
        home=games["HOME"].astype(bool),
    )[[*GAME, "team", "opponent", "home"]]
    # A game on neutral ground has no home team in the gamelog: the later of its two codes
    # stands as one, so every game has an away and a home side.
    neutral = ~games.groupby("game_id")["home"].transform("any")
    games = games.assign(home=games["home"] | (neutral & (games["team"] > games["opponent"])))
    rules = RULES[league]
    keys = ["game_id", "team", "player"]
    # The store's single-precision seconds would carry into every rate read off them, and
    # into the weekly table, which holds plain numbers.
    box = box.astype({"seconds": float})
    # A game out of reach moves the last period's court time; the ones before it show a
    # night's own.
    early = box.loc[box["period"] < rules.periods].groupby(keys)["seconds"].sum()
    early *= rules.periods / (rules.periods - 1)
    players = box.drop(columns="period").groupby(keys, as_index=False).sum()
    players = players.join(early.rename("early seconds"), on=keys).fillna({"early seconds": 0.0})
    players = players.rename(columns={"player": "player id"}).merge(games)
    players = players.assign(
        twos=players["FGA"] - players["FG3A"],
        plays=players["FGA"] + players["TOV"] + players["trips"],
        games=1.0,
        **{"twos made": players["FGM"] - players["FG3M"]},
    )
    teams = players.groupby([*GAME, "team", "opponent", "home"], as_index=False)[
        [*TEAM_COUNTS, "FGM", "OREB", "DREB", "technical throws", "seconds"]
    ].sum()
    faced = teams.drop(
        columns=["game_date", "season", "opponent", "home", "technical throws", "seconds"]
    ).rename(columns={"team": "opponent"})
    teams = teams.merge(faced, on=["game_id", "opponent"], suffixes=("", " allowed"))
    teams = teams.assign(
        **{
            "paced seconds": teams["seconds"] / ON_COURT,
            "game plays": teams["plays"] + teams["plays allowed"],
        }
    )
    own = players[["game_id", "team"]].merge(teams, on=["game_id", "team"], how="left")
    own.index = players.index
    share = players["seconds"] / own["paced seconds"]
    players = players.assign(
        **{
            "regulation seconds": share * rules.regulation_seconds,
            "court plays": own["plays"] * share,
            # A player assists his teammates' makes alone, and all of his own fall while he
            # is on the court.
            "court makes": (own["FGM"] * share - players["FGM"]).clip(lower=0.0),
            "court own boards": (own["OREB"] + own["DREB allowed"]) * share,
            "court their boards": (own["OREB allowed"] + own["DREB"]) * share,
            "court turnovers": own["TOV allowed"] * share,
            "court misses": (own["FGA allowed"] - own["FGM allowed"]) * share,
            "court their plays": own["plays allowed"] * share,
            "court technical throws": own["technical throws"] * share,
            "position": players["player id"].map(listed["POS"]),
        }
    ).dropna(subset="position")
    players = players.assign(tier=tiers(players["regulation seconds"]))
    return History(
        players=_dated(players),
        teams=_dated(teams.drop(columns=["FGM", "OREB", "DREB", "technical throws", "seconds"])),
        periods=box,
        names=listed["PLAYER_NAME"],
        positions=listed["POS"],
    )


def tiers(seconds: pd.Series | np.ndarray) -> np.ndarray:
    """The tier of court time ``seconds`` of a regulation game come to, 0 the smallest."""
    return np.searchsorted(np.multiply(MINUTE_TIERS, 60), seconds, side="right")


def past_roster(history: History, game: Game) -> pd.DataFrame:
    """The roster of a game already played, as ``inputs.build_inputs`` reads one.

    ``roster.past`` of the game, with each player's name and position.
    """
    return _named(history, roster.past(history.players, game, RECENT_GAMES))


def listed_roster(
    history: History, game: Game, report: pd.DataFrame, play_share: Mapping
) -> pd.DataFrame:
    """The roster a run before the game can know, as ``inputs.build_inputs`` reads one.

    ``roster.listed`` of the game, with each player's name and position. Any teammate the
    report names may stand ahead of a player: a team short a guard plays its forwards longer,
    so the whole team is one group.

    Args:
        history: The games before it.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``.
        play_share: The league's ``play_share`` (``league.play_shares``).
    """
    one_group = history.players.assign(position="")
    return _named(history, roster.listed(one_group, game, report, play_share))


def _named(history: History, listed: pd.DataFrame) -> pd.DataFrame:
    return listed.assign(
        name=listed["player id"].map(history.names),
        position=listed["player id"].map(history.positions),
    )


def games_of(teams: pd.DataFrame, league: str = "NBA") -> list[Game]:
    """The games among ``history.teams`` rows, in their order."""
    return [
        Game(league, row.game_id, row.game_date, row.season, row.opponent, row.team)
        for row in teams[teams["home"]].itertuples()
    ]


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["game_date", "game_id"], ignore_index=True)


def baselines(history: History) -> dict[str, dict]:
    """The league rates a player's or a team's own are measured against.

    A player's rates go with his court time as much as with his position: a reserve ends
    fewer of the plays run while he is on than a starter, and assists a half as often. So a
    player's rate is by role, his position and the tier of his court time. A night counts
    at the tier of its player's other games of the season, not its own: a night's court time
    follows how it went, a cold shooter sitting early, and a rate by it would read every
    short night's player a poor shooter.

    Returns:
        ``rate``: by ``PLAYER_RATES`` name, the league's rate by role (``roles``), each
        position's tiers and those of ``other``, a player of no known position; by
        ``TEAM_RATES`` name, the league's. ``seconds``: a player's mean seconds of a
        regulation game when he plays.
    """
    players, teams = history.players, history.teams
    seconds = players["regulation seconds"]
    season = seconds.groupby([players["player id"], players["season"]])
    others = (season.transform("sum") - seconds) / (season.transform("size") - 1)
    # A player's only game of a season counts at the league's usual court time, as ``roles``
    # counts a player with no game behind him.
    known = players.assign(tier=tiers(others.fillna(seconds.mean())))
    of_any = pd.concat([known, known.assign(position="other")])
    by_position, by_role = of_any.groupby("position"), of_any.groupby(["position", "tier"])
    every = pd.MultiIndex.from_product([by_position.size().index, range(TIERS)])
    rate = {}
    for name, (events, tries, _) in PLAYER_RATES.items():
        whole = by_position[events].sum() / by_position[tries].sum()
        counted = by_role[[events, tries]].sum().reindex(every, fill_value=0.0)
        toward = whole.reindex(every.get_level_values(0)).to_numpy()
        role = shrunk(counted[events], counted[tries], toward, ROLE_PRIOR)
        rate[name] = {f"{position} {tier}": value for (position, tier), value in role.items()}
    for name, (events, tries, _) in TEAM_RATES.items():
        rate[name] = teams[events].sum() / teams[tries].sum()
    return {"rate": rate, "seconds": seconds.mean()}


def roles(position: pd.Series, sums: pd.DataFrame, league: dict) -> pd.Series:
    """Each row's role: its position and the tier of the court time its sums hold.

    Args:
        position: Each row's position, ``other`` for none known.
        sums: The rows' summed ``regulation seconds`` and ``games``, row for row; a player
            with no game behind him counts at the league's usual court time.
        league: ``baselines``.
    """
    usual = (sums["regulation seconds"] / sums["games"]).fillna(league["seconds"])
    return position.to_numpy() + pd.Series(tiers(usual), position.index).map(" {}".format)


def expected_of_players(sums: pd.DataFrame, role: pd.Series, league: dict) -> pd.DataFrame:
    """``sums`` with what league-average players of each row's role would have had off its tries."""
    rate = league["rate"]
    return sums.assign(
        **{
            f"expected {events}": sums[tries] * role.map(rate[name]).to_numpy()
            for name, (events, tries, _) in PLAYER_RATES.items()
        }
    )


def expected_of_teams(sums: pd.DataFrame, league: dict) -> pd.DataFrame:
    """``sums`` with what a league-average team would have had, or allowed, from the same tries."""
    return sums.assign(
        **{
            f"expected {events}": sums[tries] * league["rate"][name]
            for name, (events, tries, _) in TEAM_RATES.items()
        }
    )


def pull(rates: Mapping[str, tuple[str, str, bool]], name: str) -> tuple[str, str, str | None]:
    """``rates.multiplier``'s pull of one of ``PLAYER_RATES`` or ``TEAM_RATES``."""
    events, tries, odds = rates[name]
    return events, f"expected {events}", tries if odds else None
