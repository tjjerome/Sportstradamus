"""Baseball games as the inputs read them, and the league rates they are measured against."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from sportstradamus.simulation import roles
from sportstradamus.simulation.baseball.plays import LINEUP
from sportstradamus.simulation.inputs import Game

LEAGUE = "MLB"
GAME = ["game_id", "game_date", "season"]
SIDES = ("L", "R")
# The kinds of a plate appearance a rate is read of; the rest of them are outs in play.
KINDS = ("strikeout", "walk", "single", "double", "triple", "home_run")
BATTED = dict(
    zip(
        KINDS,
        ("batter strikeouts", "walks", "singles", "doubles", "triples", "home runs"),
        strict=True,
    )
)
ALLOWED = dict(
    zip(
        KINDS,
        ("pitcher strikeouts", "walks allowed", "singles allowed", "doubles allowed",
         "triples allowed", "home runs allowed"),
        strict=True,
    )
)  # fmt: skip
# What the league gave the same plate appearances, by the batter's and the pitcher's sides at
# each: the tries a rate of a kind is out of.
DUE = {kind: f"{kind}s due" for kind in KINDS}
# Each rate of a batter the engine reads: the count it is of, the tries it is out of, and
# whether it is read beside the league's as an odds ratio or as a plain multiple.
BATTER_RATES: roles.Rates = {kind: (BATTED[kind], DUE[kind], False) for kind in KINDS} | {
    "steal_try": ("steal tries", "steal tries due", False),
    "steal": ("stolen bases", "steal tries", True),
}
# The same of a starting pitcher, off his starts, and of a team's relievers taken as one.
PITCHER_RATES: roles.Rates = {
    f"{kind}_allowed": (ALLOWED[kind], DUE[kind], False) for kind in KINDS
}
PEN_RATES: roles.Rates = {f"pen_{kind}": (ALLOWED[kind], DUE[kind], False) for kind in KINDS}
# Of a team in the field: the tries to steal it allows.
TEAM_RATES: roles.Rates = {
    "steal_tries_allowed": ("steal tries allowed", "steal tries due allowed", False)
}
# Of a park, by rate: both sides' count of a kind in its team's home games, and what its team's
# road games gave of the same plate appearances (``beside_road``).
PARK_PULLS = {
    f"park_{kind}": (f"home {BATTED[kind]}", f"expected home {BATTED[kind]}", None)
    for kind in KINDS
}
# A side's bench in a game's box: the player id of the away side's, the home side's one less.
BENCH = -1
# The slots of a batting order, as the gamelog numbers them.
SLOTS = list(range(1, LINEUP + 1))
_RUNNING = ["runs", "rbi", "stolen bases", "caught", "steal tries", "third tries",
            "second chances", "third chances"]  # fmt: skip
_PITCHING = ["batters faced", "pitching outs", "pitches thrown", "runs allowed", "hits allowed"]
# A regular-season game's type in the gamelog; any other is a postseason one.
_REGULAR = "R"
# ``History.bats`` of a batter seen on both sides of the plate.
_BOTH = "S"


@dataclass(frozen=True)
class History:
    """Every stored game, oldest first.

    Attributes:
        players: One row per player and game he batted or ran in: his counts, what the league
            gave the same plate appearances (``DUE``), his ``slot`` in the order and whether
            he ``started`` in it, and his tries to steal beside those the league makes of the
            same chances.
        pitchers: One row per pitcher and game: what he allowed and what was due, whether he
            ``started``, his ``left`` (the batters he threw left-handed to) and, for a
            starter, his ``earned runs`` and whether he won.
        pens: One row per team and game: its relievers' rows summed.
        teams: One row per team and game: its ``score``, its batters' sums, the other
            side's tries to steal beside those due (``allowed``), and the ``arm`` of the
            starter it faced.
        orders: One row per team and game: the ``arm`` it faced and, by slot (``SLOTS``),
            the player id of who started in it, ``BENCH`` where the gamelog names nobody.
        parks: One row per team and game: both sides' count of each kind and what was due of
            it, under ``home`` names in a home game and ``road`` names in an away one.
        box: The store's box by player and inning.
        games: The store's ``games`` by ``game_id``, with ``playoff``.
        names: Display name by player id.
        bats: The side a batter stands on by player id, ``S`` for both.
        arms: The arm a pitcher throws with by player id.
        hands: By the batter's side and the pitcher's, the league's rate of each kind and
            the ``plateAppearances`` it is of.
    """

    players: pd.DataFrame
    pitchers: pd.DataFrame
    pens: pd.DataFrame
    teams: pd.DataFrame
    orders: pd.DataFrame
    parks: pd.DataFrame
    box: pd.DataFrame
    games: pd.DataFrame
    names: pd.Series
    bats: pd.Series
    arms: pd.Series
    hands: pd.DataFrame


@dataclass(frozen=True)
class Card:
    """A side's starting pitcher and the batting orders it may send out.

    Attributes:
        starter: His player id.
        orders: (orders, ``plays.LINEUP``) player ids, the side's bench where a slot's
            batter is unknown.
        weight: (orders,) each order's weight among them.
        starter_name: His name, where the gamelog has never held him.
    """

    starter: int
    orders: np.ndarray
    weight: np.ndarray
    starter_name: str | None = None


def load_history(box: pd.DataFrame, games: pd.DataFrame, gamelog: pd.DataFrame) -> History:
    """The store's box summed to games, with each batter's place in the order from the gamelog.

    Args:
        box: The play-by-play store's ``box``.
        games: Its ``games``.
        gamelog: The league's gamelog. It holds no reliever, and a hit or a run batted in a
            scorer ruled on after the night stands as the store has it.
    """
    log = gamelog.assign(
        game_id=gamelog["gameId"].astype(str), **{"player id": gamelog["playerId"].astype(int)}
    )
    log = log[log["game_id"].isin(games["game_id"])]
    by_game = log.drop_duplicates("game_id").set_index("game_id")
    games = games.set_index("game_id").assign(
        game_date=pd.to_datetime(by_game["gameDate"]), playoff=by_game["game type"] != _REGULAR
    )
    hands = _by_hands(box)
    due = box[["stand", "throws"]].join(hands, on=["stand", "throws"])[list(DUE.values())]
    box = box.assign(left=(box["throws"] == SIDES[0]) * box["batters faced"])
    played = ["game_id", "team", "player"]
    batted = (
        box.assign(**due.mul(box["plateAppearances"], axis=0))
        .groupby(played)
        .sum(numeric_only=True)
    )
    pitched = (
        box.assign(**due.mul(box["batters faced"], axis=0)).groupby(played).sum(numeric_only=True)
    )
    batters = _rows(batted[["plateAppearances", *BATTED.values(), *_RUNNING, *DUE.values()]], games)
    batters = batters[(batters["plateAppearances"] > 0) | (batters["second chances"] > 0)]
    order = log.set_index(["game_id", "player id"])[["battingOrder", "starting batter"]]
    order = order.rename(columns={"battingOrder": "slot", "starting batter": "started"})
    batters = batters.join(order, on=["game_id", "player id"]).fillna({"slot": 0, "started": False})
    batters = batters.assign(**{"steal tries due": _steal_tries(batters)})
    pitchers = _rows(pitched[[*_PITCHING, *ALLOWED.values(), *DUE.values(), "left"]], games)
    pitchers = pitchers[pitchers["batters faced"] > 0]
    starter = np.where(pitchers["home"], pitchers["home_starter"], pitchers["away_starter"])
    wins = 6 * log["pitcher win"] + 3 * log["pitcher strikeouts"] + log["pitching outs"]
    decided = log.assign(
        # The gamelog keeps no earned runs, but its parlay score counts them alone at -3.
        **{"earned runs": (wins - log["pitcher fantasy points parlay"]) / 3}
    ).set_index(["game_id", "player id"])[["pitcher win", "earned runs"]]
    pitchers = pitchers.assign(started=pitchers["player id"].to_numpy() == starter).join(
        decided, on=["game_id", "player id"]
    )
    listed = log.drop_duplicates("player id", keep="last").set_index("player id")
    stood = box[box["plateAppearances"] > 0].groupby("player")["stand"].agg(["min", "max"])
    arms = box[box["batters faced"] > 0].groupby("player")["throws"].first()
    teams = _teams(batters, games, arms)
    return History(
        players=_dated(batters),
        pitchers=_dated(pitchers.drop(columns=["away_starter", "home_starter"])),
        pens=_dated(_pens(pitchers)),
        teams=_dated(teams),
        orders=_dated(_orders(batters, teams)),
        parks=_dated(_parks(teams)),
        box=box.drop(columns="left"),
        games=games,
        names=listed["playerName"],
        bats=stood["min"].where(stood["min"] == stood["max"], _BOTH),
        arms=arms,
        hands=hands,
    )


def _rows(summed: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """A box summed by game, team and player as rows of a game: its date, its sides, its starters."""
    rows = summed.reset_index().rename(columns={"player": "player id"})
    game = games.loc[rows["game_id"]].reset_index(drop=True)
    home = rows["team"] == game["home"]
    return rows.assign(
        game_date=game["game_date"],
        season=game["game_date"].dt.year,
        home=home,
        opponent=game["away"].where(home, game["home"]),
        playoff=game["playoff"],
        games=1.0,
        away_starter=game["away_starter"],
        home_starter=game["home_starter"],
    )


def _by_hands(box: pd.DataFrame) -> pd.DataFrame:
    """The league's rate of each kind by ``stand`` and ``throws``, under ``DUE``'s names."""
    faced = box[box["plateAppearances"] > 0].groupby(["stand", "throws"])
    counts, tries = faced[list(BATTED.values())].sum(), faced["plateAppearances"].sum()
    rate = counts.div(tries, axis=0).rename(columns={BATTED[kind]: DUE[kind] for kind in KINDS})
    return rate.assign(plateAppearances=tries)


def _steal_tries(batters: pd.DataFrame) -> pd.Series:
    """The tries to steal the league makes of each row's chances, for second and for third."""
    third = batters["third tries"].sum() / batters["third chances"].sum()
    second = (batters["steal tries"] - batters["third tries"]).sum() / batters[
        "second chances"
    ].sum()
    return batters["second chances"] * second + batters["third chances"] * third


def _pens(pitchers: pd.DataFrame) -> pd.DataFrame:
    """``History.pens``."""
    relief = pitchers[
        pitchers["player id"].to_numpy()
        != np.where(pitchers["home"], pitchers["home_starter"], pitchers["away_starter"])
    ]
    keys = [*GAME, "team", "opponent", "home", "playoff"]
    sums = [*_PITCHING, *ALLOWED.values(), *DUE.values(), "left"]
    return relief.groupby(keys, as_index=False)[sums].sum().assign(games=1.0)


def _teams(batters: pd.DataFrame, games: pd.DataFrame, arms: pd.Series) -> pd.DataFrame:
    """``History.teams``."""
    keys = [*GAME, "team", "opponent", "home", "playoff"]
    sums = ["plateAppearances", *BATTED.values(), *DUE.values(), "steal tries", "steal tries due"]
    teams = batters.groupby(keys, as_index=False)[sums].sum()
    ended = games.loc[teams["game_id"]]
    faced = np.where(teams["home"], ended["away_starter"], ended["home_starter"])
    teams = teams.assign(
        games=1.0,
        score=np.where(teams["home"], ended["home_score"], ended["away_score"]),
        arm=arms.reindex(faced).to_numpy(),
    )
    faced = teams[["game_id", "team", "score", "steal tries", "steal tries due"]]
    faced = faced.rename(columns={"team": "opponent"})
    return teams.merge(faced, on=["game_id", "opponent"], suffixes=("", " allowed"))


def _orders(batters: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """``History.orders``."""
    started = batters[batters["started"].astype(bool) & batters["slot"].isin(SLOTS)]
    started = started.astype({"slot": int}).drop_duplicates(["game_id", "team", "slot"])
    slots = started.pivot(index=["game_id", "team"], columns="slot", values="player id")
    orders = teams[[*GAME, "team", "arm"]].join(
        slots.reindex(columns=SLOTS), on=["game_id", "team"]
    )
    return orders.fillna(dict.fromkeys(SLOTS, BENCH)).astype(dict.fromkeys(SLOTS, int))


def _parks(teams: pd.DataFrame) -> pd.DataFrame:
    """``History.parks``."""
    sums = [*BATTED.values(), *DUE.values()]
    faced = teams[["game_id", "team", *sums]].rename(columns={"team": "opponent"})
    both = teams.merge(faced, on=["game_id", "opponent"], suffixes=("", " faced"))
    whole = both[sums] + both[[f"{name} faced" for name in sums]].to_numpy()
    home = both["home"].astype(float)
    return both[[*GAME, "team", "home"]].assign(
        **whole.mul(home, axis=0).add_prefix("home "),
        **whole.mul(1 - home, axis=0).add_prefix("road "),
    )


def beside_road(sums: pd.DataFrame) -> pd.DataFrame:
    """Park sums with what its team's road games gave of its home games' plate appearances."""
    return sums.assign(
        **{
            f"expected home {BATTED[kind]}": sums[f"home {DUE[kind]}"]
            * sums[f"road {BATTED[kind]}"]
            / sums[f"road {DUE[kind]}"]
            for kind in KINDS
        }
    )


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def parked(history: History, park: dict[str, dict[str, float]]) -> History:
    """``history`` with what was due of each plate appearance scaled by its park.

    Args:
        history: ``load_history``'s, or one already scaled by no park.
        park: By kind, each park's multiple of the league's rate (``priors.park_multiples``);
            a park it lacks plays as the league.
    """

    def scaled(frame: pd.DataFrame) -> pd.DataFrame:
        at = pd.Series(np.where(frame["home"], frame["team"], frame["opponent"]), frame.index)
        return frame.assign(
            **{DUE[kind]: frame[DUE[kind]] * at.map(park[kind]).fillna(1.0) for kind in KINDS}
        )

    return replace(
        history,
        players=scaled(history.players),
        pitchers=scaled(history.pitchers),
        pens=scaled(history.pens),
        teams=scaled(history.teams),
    )


def baselines(history: History) -> dict:
    """The league rates a player's, a pitcher's or a team's own are measured against.

    Returns:
        ``rate``: by rate name, the league's count a try. A kind's is near 1, its tries being
        what the league gave the same hands over every stored game; it is the league's level
        over the games of ``history``. A pitcher's is the league's starters': they walk fewer
        than its relievers and are hit harder. ``bench``: by kind, a substitute's rate beside the
        league's. ``pitches``: a starter's mean pitches of a start, and ``new_pitches``
        those of a pitcher's first start a season or more into the store. ``earned``: the
        share of the runs charged to a starter that are earned.
    """
    rate = {}
    starts = history.pitchers[history.pitchers["started"]]
    for frame, rates in (
        (history.players, BATTER_RATES),
        (starts, PITCHER_RATES),
        (history.pens, PEN_RATES),
        (history.teams, TEAM_RATES),
    ):
        for name, (events, tries, _) in rates.items():
            rate[name] = frame[events].sum() / frame[tries].sum()
    substitutes = history.players[~history.players["started"].astype(bool)]
    # The store's first season opens with every pitcher's first start in it; a store that
    # short reads a new starter as it reads any.
    first = ~starts.duplicated("player id") & (starts["season"] > starts["season"].min())
    new = starts[first] if first.any() else starts
    return {
        "rate": rate,
        "bench": {
            kind: substitutes[BATTED[kind]].sum() / substitutes[DUE[kind]].sum() for kind in KINDS
        },
        "pitches": starts["pitches thrown"].mean(),
        "new_pitches": new["pitches thrown"].mean(),
        "earned": starts["earned runs"].sum() / starts["runs allowed"].sum(),
    }


def games_of(teams: pd.DataFrame) -> list[Game]:
    """The games among ``History.teams`` rows, in their order."""
    return [
        Game(LEAGUE, row.game_id, row.game_date, row.season, row.opponent, row.team, row.playoff)
        for row in teams[teams["home"]].itertuples()
    ]
