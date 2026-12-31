"""MLB lineup facts as offer columns: batting side, opposing hand, posted-vs-usual slot.

The story layer reads only ``current_offers`` columns, so tonight's lineup facts
have to become columns before ``why.py`` can turn them into clauses. Both sources
are the loaded ``StatsMLB``: ``players`` is the ``{id: {name, bats, throws}}``
registry, resolved by name because that is the only player key the offers frame
carries, and ``upcoming_game(team, date)`` holds the probable opposing starter plus
the posted batting order of the row's own game.
"""

import re
from collections import defaultdict

import pandas as pd

# Depth-chart label for an MLB hitter, "B1".."B9" — the batting slot resolved in
# correlation._resolve_player_positions. Other leagues reuse "B" for bench, so the
# League check in attach_lineup_columns is what keeps an NBA "B1" out of this.
_BATTING_SLOT = re.compile(r"B[1-9]")

# {slot} vocabulary: the top of the order has a name of its own, the rest read as
# ordinals, spelled out because no story text carries a digit.
_SLOT_WORDS = (
    "leadoff",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
)


def batting_slot(position: object) -> str | None:
    """The ``{slot}`` word for a ``B1``-``B9`` depth label, or ``None`` if it isn't one."""
    label = str(position)
    if not _BATTING_SLOT.fullmatch(label):
        return None
    return _SLOT_WORDS[int(label[1]) - 1]


def attach_lineup_columns(offers: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Add ``Bats``, ``Opp Hand``, and ``Lineup`` for MLB hitters; ``""`` everywhere else.

    ``Lineup`` is ``"posted"`` when the hitter appears in his game's posted order
    and ``"usual"`` when his slot came from ``get_depth``'s modal-slot fallback,
    so the prose can say which it is; the posted-order match is by name, exactly
    as ``get_depth`` makes it. ``Opp Hand`` stays blank when the game carries no
    probable starter. Pitchers, combo legs, and other leagues get blank strings so
    the parquet columns keep a plain string dtype, and so does every row when MLB
    is out of season and never loaded. The frame is mutated in place and returned.
    """
    mlb = stats.get("MLB")
    if offers.empty or mlb is None:
        blank = pd.Series(dtype=str) if offers.empty else ""
        for column in ("Bats", "Opp Hand", "Lineup"):
            offers[column] = blank
        return offers

    bats_by_name = _hand_by_name(mlb.players, "bats")
    throws_by_name = _hand_by_name(mlb.players, "throws")
    bats, opp_hand, lineup = [], [], []
    for league, date, team, player, position in offers[
        ["League", "Date", "Team", "Player", "Position"]
    ].itertuples(index=False, name=None):
        if league != "MLB" or batting_slot(position) is None:
            bats.append("")
            opp_hand.append("")
            lineup.append("")
            continue
        # Doubleheaders key the second game "NYY2" while offers carry plain "NYY",
        # so its hitters miss the card and read as usual — same as get_depth.
        game = mlb.upcoming_game(team, date)
        starter = game.get("Opponent Pitcher")
        bats.append(bats_by_name.get(player, ""))
        opp_hand.append(throws_by_name.get(starter, "") if starter else "")
        lineup.append("posted" if player in game.get("Batting Order", []) else "usual")
    offers["Bats"], offers["Opp Hand"], offers["Lineup"] = bats, opp_hand, lineup
    return offers


def _hand_by_name(players: dict, hand: str) -> dict[str, str]:
    """One role's ``bats`` or ``throws`` map, name-keyed, ambiguous names left out.

    The registry is id-keyed and names collide two ways. Across roles, a pitcher
    named Luis Garcia would shadow the batter of that name and cost him his side
    — hence one map per role. Within a role, two batters named Max Muncy hit from
    opposite sides; a name whose entries disagree is dropped rather than guessed
    at, so its clause falls back to the slot alone.
    """
    sides: defaultdict[str, set[str]] = defaultdict(set)
    for player in players.values():
        if hand in player:
            sides[player["name"]].add(player[hand])
    return {name: seen.pop() for name, seen in sides.items() if len(seen) == 1}
