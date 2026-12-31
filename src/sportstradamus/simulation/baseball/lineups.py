"""The batting orders a side may send out, and who starts on its mound.

A game already played began with one order. A game ahead has the order its lineup capture
names; before one is posted, a side may send out any of the orders it sent out of late
against the arm it faces, the newest the likeliest.
"""

import numpy as np
import pandas as pd

from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.io import LINEUP_CAPTURE_DIR, newest_capture
from sportstradamus.simulation.baseball.history import BENCH, LEAGUE, SLOTS, Card, History
from sportstradamus.simulation.inputs import Game

# The newest of a side's orders against an arm that a projection draws from: an older one
# says more of a roster since changed.
ORDERS_KEPT = 30
# The player id of the away side's starter where the gamelog has never held him, or no
# capture names one; the home side's is one less.
UNKNOWN_STARTER = BENCH - 2
# The chance a projection gives a starter no order of late held, when a half-life is scored
# by it: a call-up or a trade, which no half-life foretells.
UNSEEN_CHANCE = 0.01
_LINEUP_COLUMNS = ["game_id", "home", "role", "slot", "player"]


def past_cards(history: History, game: Game) -> tuple[Card, Card]:
    """The orders a game already played began with, and who started it on each mound."""
    orders = history.orders[history.orders["game_id"] == game.game_id].set_index("team")
    ended = history.games.loc[game.game_id]
    cards = []
    for side, (team, starter) in enumerate(
        ((game.away, ended["away_starter"]), (game.home, ended["home_starter"]))
    ):
        order = orders.loc[team, SLOTS].to_numpy(int)
        cards.append(
            Card(int(starter), np.where(order == BENCH, BENCH - side, order)[None], np.ones(1))
        )
    return cards[0], cards[1]


def projected_cards(
    history: History, game: Game, sitting: pd.Series, half_life: float
) -> tuple[Card, Card]:
    """A played game's starters, each side's order projected as a run before it would have."""
    played = past_cards(history, game)
    arms = [history.arms.get(card.starter) for card in played]
    return tuple(
        Card(card.starter, *projected(history, game, side, arms[1 - side], sitting, half_life))
        for side, card in enumerate(played)
    )


def projected(
    history: History,
    game: Game,
    side: int,
    arm: str | None,
    sitting: pd.Series,
    half_life: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The orders a side may send out, before it posts one, and each one's weight.

    They are its last ``ORDERS_KEPT`` against the arm it faces (against any, where it has
    met none of that arm or the arm is unknown), the newest weighing most. Its bench bats
    for a player who has since played for another team, and for one who sits.

    Args:
        history: The games stored.
        game: The game.
        side: 0 for its away side, 1 for its home side.
        arm: The arm of the starter the side faces; None where nobody knows it.
        sitting: The player ids an injury report rules out.
        half_life: The side's games back at which an order weighs half what its newest does.

    Returns:
        (orders, ``plays.LINEUP``) player ids, and (orders,) weights.
    """
    team, bench = (game.away, game.home)[side], BENCH - side
    earlier = history.orders[
        (history.orders["team"] == team) & (history.orders["game_date"] < game.date)
    ]
    against = earlier[earlier["arm"] == arm]
    orders = (against if len(against) else earlier)[SLOTS].tail(ORDERS_KEPT).to_numpy(int)
    if not len(orders):
        return np.full((1, len(SLOTS)), bench), np.ones(1)
    batted = history.players[
        (history.players["game_date"] < game.date)
        & history.players["player id"].isin(orders.ravel())
    ]
    latest = batted.drop_duplicates("player id", keep="last")
    gone = [*latest.loc[latest["team"] != team, "player id"], *sitting, BENCH]
    orders = np.where(np.isin(orders, gone), bench, orders)
    return orders, np.power(0.5, np.arange(len(orders))[::-1] / half_life)


def order_error(history: History, since: pd.Timestamp, half_life: float) -> float:
    """How badly ``projected`` orders at a half-life foretold who started each game from ``since``.

    The log loss of each starter's chance to start: the weight of the orders of late that
    held him. A side's first game against an arm tells nothing.
    """
    loss = 0.0
    for _, faced in history.orders.dropna(subset="arm").groupby(["team", "arm"]):
        orders = faced[SLOTS].to_numpy(int)
        scored = np.flatnonzero((faced["game_date"] >= since).to_numpy())
        for at in scored[scored > 0]:
            before = orders[max(at - ORDERS_KEPT, 0) : at]
            weight = np.power(0.5, np.arange(len(before))[::-1] / half_life)
            held = (before[:, :, None] == orders[at]).any(axis=1)
            known = orders[at] != BENCH
            chance = (weight @ held / weight.sum())[known]
            loss -= np.log(np.maximum(chance, UNSEEN_CHANCE)).sum()
    return float(loss)


def cards_at(
    history: History, game: Game, sitting: pd.Series, half_life: float, at: pd.Timestamp
) -> tuple[Card, Card]:
    """Each side's card as a run at ``at`` can know it.

    Its starter and its order are those the newest lineup capture names for the game; a
    side with no order posted yet has ``projected`` ones, and one with no starter named is
    read as a pitcher nobody has seen.
    """
    sheet = _sheet(history, game, at)
    starters = []
    for side, team in enumerate((game.away, game.home)):
        named = sheet[(sheet["side"] == side) & (sheet["role"] == "pitcher")]
        known = named.dropna(subset="player id")
        if len(known):
            starters.append((int(known["player id"].iloc[0]), None))
        else:
            name = named["player"].iloc[0] if len(named) else f"{team} starter"
            starters.append((UNKNOWN_STARTER - side, name))
    cards = []
    for side, (starter, name) in enumerate(starters):
        posted = sheet[(sheet["side"] == side) & (sheet["role"] == "batter")]
        if len(posted) == len(SLOTS):
            ids = posted.sort_values("slot")["player id"].fillna(BENCH - side).to_numpy(int)
            orders, weight = ids[None], np.ones(1)
        else:
            arm = history.arms.get(starters[1 - side][0])
            orders, weight = projected(history, game, side, arm, sitting, half_life)
        cards.append(Card(starter, orders, weight, name))
    return cards[0], cards[1]


def _sheet(history: History, game: Game, at: pd.Timestamp) -> pd.DataFrame:
    """The starters the newest lineup capture a run at ``at`` could read names for ``game``.

    Returns:
        ``side``, ``role``, ``slot``, ``player`` and ``player id``, NaN for a player the
        gamelog has never held; no rows where no capture holds the game.
    """
    capture = newest_capture(LINEUP_CAPTURE_DIR / LEAGUE, at)
    if capture is None:
        return pd.DataFrame(columns=["side", "role", "slot", "player", "player id"])
    sheet = pd.read_parquet(capture, columns=_LINEUP_COLUMNS)
    sheet = sheet[(sheet["game_id"] == game.game_id) & sheet["player"].notna()]
    ids = dict(zip(history.names.map(remove_accents), history.names.index, strict=True))
    return sheet.assign(
        side=sheet["home"].astype(int),
        **{"player id": sheet["player"].map(remove_accents).map(ids)},
    )
