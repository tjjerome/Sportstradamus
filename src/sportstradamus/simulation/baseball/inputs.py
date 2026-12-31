"""One baseball game as the engine reads it, built from what its players and teams have done."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sportstradamus.simulation import anchor, roles
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball.history import (
    BATTER_RATES,
    BENCH,
    DUE,
    KINDS,
    PEN_RATES,
    PITCHER_RATES,
    SIDES,
    TEAM_RATES,
    Card,
    History,
)
from sportstradamus.simulation.baseball.tables import BaseballTables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import decayed_sums, multiplier, shrunk, sums_by_half_life
from sportstradamus.simulation.sampling import scale_odds

# How a batter stands who is seen on both sides of the plate, and one nobody has seen.
BOTH, ANY = "S", "any"


@dataclass(frozen=True)
class BaseballInputs:
    """A game's batting orders, its pitchers and each batter's chances against them.

    Players are listed away side first: each side's batters, its ``other`` (the bench, who
    bats for whoever is replaced, and for a slot nobody is known in) and its starting pitcher.

    Attributes:
        league: League code.
        tables: The league's tables.
        playoff: Whether an extra inning opens with no runner on second.
        teams: Away team, then home team.
        players: Player names.
        team: 0 (away) or 1 (home) per player.
        orders: Per side, the (orders, ``plays.LINEUP``) batting orders it may send out, as
            rows of ``players``.
        order_weight: Per side, each order's chance.
        bench: (2,) each side's ``other`` row.
        mound: (2,) each side's starting pitcher's row.
        matchup: (players, 2, ``plays.KINDS``) a batter's chance of each kind against the
            other side's starter, then against its bullpen.
        running: (players, 3) the multiple of the league's tries to steal a runner makes
            against the other side, and his chance of being safe at second and at third.
        usual: (2,) the pitches each side's starter usually throws.
        strength: Per team, the shift its batters' rates are read at (``BaseballTables.loads``),
            which the book's game line sets.
    """

    league: str
    tables: BaseballTables
    playoff: bool
    teams: tuple[str, str]
    players: tuple[str, ...]
    team: np.ndarray
    orders: tuple[np.ndarray, np.ndarray]
    order_weight: tuple[np.ndarray, np.ndarray]
    bench: np.ndarray
    mound: np.ndarray
    matchup: np.ndarray
    running: np.ndarray
    usual: np.ndarray
    strength: np.ndarray


@dataclass(frozen=True)
class League:
    """What every game's inputs are built from.

    Attributes:
        history: The games stored, what was due of each plate appearance scaled by its park.
        tables: The league tables.
        rates: The league's rates (``history.baselines``), what ``priors.fit_pulls`` read off
            its games (the ``half_life`` and ``prior`` of every rate, and each ``park``'s
            multiples), ``left`` (the share of batters a left-hander pitches to),
            ``postseason_leash`` (the share of his usual pitches a starter throws of a
            postseason start) and ``home_edge``: the strength shift a home team plays at, the
            away team at its negative.
    """

    history: History
    tables: BaseballTables
    rates: dict


def build_inputs(league: League, game: Game, cards: tuple[Card, Card]) -> BaseballInputs:
    """A game's inputs from what its players and teams did before its date.

    Args:
        league: The league.
        game: The game.
        cards: The away side's card, then the home side's.

    Returns:
        The inputs at the home edge alone.
    """
    history, rates = league.history, league.rates
    sides = (game.away, game.home)
    listed = _listed(history.names, sides, cards)
    ids, side = listed["player id"], listed["side"].to_numpy()
    row = dict(zip(ids, listed.index, strict=True))
    spare = (ids < 0).to_numpy()
    batters = _multipliers(
        _before(history.players, game, "player id", ids), ids, BATTER_RATES, rates
    )
    batted = batters[list(KINDS)].to_numpy()
    batted[spare] = [rates["bench"][kind] for kind in KINDS]
    starters = [card.starter for card in cards]
    # A starter's rates and his pitches are his starts': he pitches otherwise in relief.
    started = history.pitchers[history.pitchers["started"]]
    pitched = _before(started, game, "player id", starters)
    pens = _before(history.pens, game, "team", sides)
    staffs = (
        (_allowed(pitched, starters, PITCHER_RATES, rates), _starters_left(history, rates, starters)),
        (_allowed(pens, sides, PEN_RATES, rates), _pens_left(pens, sides, rates)),
    )  # fmt: skip
    park = np.array([rates["park"][kind].get(game.home, 1.0) for kind in KINDS])
    stance = history.bats.reindex(ids).fillna(ANY)
    base = {arm: _between(history.hands, arm).loc[stance].to_numpy() * park for arm in SIDES}
    matchup = np.zeros((len(listed), 2, len(pl.KINDS)))
    for batting in range(2):
        theirs = side == batting
        for versus, (allowed, left) in enumerate(staffs):
            against = [
                _chances(base[arm][theirs], batted[theirs], allowed.to_numpy()[1 - batting])
                for arm in SIDES
            ]
            share = left[1 - batting]
            matchup[theirs, versus] = share * against[0] + (1 - share) * against[1]
    fielded = _before(history.teams, game, "team", sides)
    allowed = _multipliers(fielded, sides, TEAM_RATES, rates)["steal_tries_allowed"].to_numpy()
    safe = [scale_odds(chance, batters["steal"].to_numpy()) for chance in league.tables.safe]
    return BaseballInputs(
        league=game.league,
        tables=league.tables,
        playoff=game.playoff,
        teams=sides,
        players=tuple(listed["name"]),
        team=side,
        orders=tuple(np.vectorize(row.get)(card.orders) for card in cards),
        order_weight=tuple(card.weight / card.weight.sum() for card in cards),
        bench=np.array([row[BENCH - at] for at in range(2)]),
        mound=np.array([row[starter] for starter in starters]),
        matchup=matchup,
        running=np.column_stack([batters["steal_try"].to_numpy() * allowed[1 - side], *safe]),
        usual=_usual_pitches(pitched, starters, rates)
        * (rates["postseason_leash"] if game.playoff else 1.0),
        strength=rates["home_edge"] * anchor.EDGE_BY_TEAM,
    )


def _listed(names: pd.Series, sides: tuple[str, str], cards: tuple[Card, Card]) -> pd.DataFrame:
    """One row per player of the game: ``player id``, ``name`` and ``side``."""
    rows = []
    for side, (team, card) in enumerate(zip(sides, cards, strict=True)):
        bench = BENCH - side
        ids = pd.unique(np.append(card.orders.ravel(), [bench, card.starter]))
        named = {bench: f"{team} other", card.starter: card.starter_name}
        rows += [
            {"player id": int(each), "side": side, "name": named.get(each) or names[each]}
            for each in ids
        ]
    return pd.DataFrame(rows)


def _before(frame: pd.DataFrame, game: Game, entity: str, kept) -> pd.DataFrame:
    """The rows of ``frame`` before ``game``'s date that are of ``kept``."""
    return frame[(frame["game_date"] < game.date) & frame[entity].isin(kept)]


def _multipliers(before: pd.DataFrame, kept, table: roles.Rates, rates: dict) -> pd.DataFrame:
    """Each of ``kept``'s rates of ``table`` beside the league's, in their order."""
    entity = "team" if isinstance(kept[0], str) else "player id"
    # Only the counts read: a row holds dozens, and every game of a run sums them afresh.
    counted = {column for events, tries, _ in table.values() for column in (events, tries)}
    before = before[[entity, *sorted(counted)]]

    def at(half_life: float) -> pd.DataFrame:
        sums = decayed_sums(before, entity, half_life).reindex(kept).fillna(0.0)
        return roles.beside_league(sums, table, rates["rate"])

    sums = sums_by_half_life(at, rates["half_life"], [*table])
    return pd.DataFrame(
        {
            name: multiplier(sums[name], roles.pull(table, name), rates["prior"][name])
            for name in table
        }
    )


def _allowed(before: pd.DataFrame, kept, table: roles.Rates, rates: dict) -> pd.DataFrame:
    """Each of ``kept``'s rates allowed beside every pitcher's, in their order.

    A staff is read beside its own kind, the league's starters or its pens, and that kind
    beside every pitcher: a matchup's league rate is every plate appearance's, a batter's.
    """
    level = [
        rates["rate"][name] / rates["rate"][kind] for name, kind in zip(table, KINDS, strict=True)
    ]
    return _multipliers(before, kept, table, rates) * level


def _between(hands: pd.DataFrame, arm: str) -> pd.DataFrame:
    """The league's rate of each kind against an ``arm``, by how the batter stands.

    A batter who stands on both sides takes the one across from the arm; one nobody has seen
    stands as the league's batters do against it.
    """
    faced = hands.xs(arm, level="throws")
    rate = faced[list(DUE.values())]
    share = faced["plateAppearances"] / faced["plateAppearances"].sum()
    across = SIDES[1 - SIDES.index(arm)]
    return pd.concat([rate, pd.DataFrame({BOTH: rate.loc[across], ANY: share @ rate}).T])


def _chances(base: np.ndarray, batter: np.ndarray, pitcher: np.ndarray) -> np.ndarray:
    """(batters, ``plays.KINDS``) each batter's chance of each kind against one pitcher.

    The odds-ratio rule for more than two outcomes: a kind comes at the league's rate between
    their hands times the batter's multiple of it times the pitcher's, an out in play at
    what each leaves of it, and the lot is brought back to 1.

    Args:
        base: (batters, kinds less the out in play) the league's rates between their hands.
        batter: The same shape: each batter's multiple of them.
        pitcher: (kinds less the out in play,) the pitcher's.
    """
    out = 1 - base.sum(axis=1, keepdims=True)
    weights = np.hstack([base, out])
    for multiple in (batter, np.broadcast_to(pitcher, base.shape)):
        left = (1 - (base * multiple).sum(axis=1, keepdims=True)) / out
        weights = weights * np.hstack([multiple, left])
    return weights / weights.sum(axis=1, keepdims=True)


def _starters_left(history: History, rates: dict, starters: list[int]) -> np.ndarray:
    """The share of his batters each starter pitches left-handed to: all, none, or the league's."""
    arms = history.arms.reindex(starters)
    return np.where(arms.isna(), rates["left"], arms == SIDES[0]).astype(float)


def _pens_left(pens: pd.DataFrame, sides: tuple[str, str], rates: dict) -> np.ndarray:
    """The share of its batters each bullpen pitches left-handed to, of late as its strikeouts are."""
    sums = decayed_sums(pens, "team", rates["half_life"]["pen_strikeout"]).reindex(sides)
    return (sums["left"] / sums["batters faced"]).fillna(rates["left"]).to_numpy()


def _usual_pitches(pitched: pd.DataFrame, starters: list[int], rates: dict) -> np.ndarray:
    """The pitches each starter throws of a start; a first start reads as the league's do."""
    sums = decayed_sums(pitched, "player id", rates["half_life"]["pitches"])
    sums = sums.reindex(starters).fillna(0.0)
    usual = shrunk(
        sums["pitches thrown"], sums["games"], rates["new_pitches"], rates["prior"]["pitches"]
    )
    return usual.to_numpy(float)
