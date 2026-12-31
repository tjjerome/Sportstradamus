"""Team, matchup and game legs (lines) beside a game's player legs in the entry engine.

A line rides the player engine. It takes its level's slot (``SLOTS``) where a player leg
takes his position, so every pair holding it reads correlation 0 until the pair model
names a line, and a game's pool holds its best ``MAX_GAME_LINES`` apart from the player
caps. Two legs of one subject (``same_subject``) never share an entry, and a line needs a
player of each of its game's teams beside it (``lines_allowed``).
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sportstradamus.leg_schema import leg_field, leg_level

# A line's slot, by its level. A matchup line's Over backs the home side, the team its
# record is keyed on, so it sits with that team's own lines.
SLOTS = {"team": "TEAM", "matchup": "TEAM", "game": "GAME"}
# A game's pool holds its best lines up to this many, outside the player caps: under them
# its lines would share the home team's two places as one player and eat that team's own.
MAX_GAME_LINES = 4


def is_line(leg: Mapping) -> bool:
    """Whether a leg, a raw offer row or a canonical leg, is a team, matchup or game line."""
    return leg_level(leg) != "player"


def main_line(offers: pd.DataFrame, even_pick: float) -> pd.Series:
    """Whether each offer sits on its ladder's main rung, the line priced nearest even money.

    A player's ladder is one market of his on one date; a line's is one game's market and
    window on its home team's record. A player rung is priced by its ``Boost`` against
    ``even_pick`` (the platform's even pick on the same scale), a line rung by ``Game Fair
    Prob`` against a coin flip. The higher line breaks a tie, as ``Archive.add_dfs`` ranks
    its tiers, and every side posted at the main line is main.
    """
    # A slate with no lines arrives without the game columns.
    game = offers.reindex(columns=["Game ID", "Game Market", "Game Window", "Game Fair Prob"])
    lines = offers["Market Level"].ne("player")
    # A side the app does not post carries a payout of 0: its rung is infinitely far from
    # even money, the last a ladder would call main.
    with np.errstate(divide="ignore"):
        payout_distance = np.abs(np.log(offers["Boost"] / even_pick))
    rungs = pd.DataFrame(
        {
            "League": offers["League"],
            "Date": offers["Date"],
            "Game ID": game["Game ID"].fillna(""),
            "Player": offers["Player"],
            "Ladder": offers["Market"].where(
                ~lines, game["Game Window"].astype(str) + " " + game["Game Market"].astype(str)
            ),
            "Line": offers["Line"],
            "Distance": np.where(
                lines,
                (game["Game Fair Prob"] - 0.5).abs(),
                payout_distance,
            ),
        }
    )
    ladder = ["League", "Date", "Game ID", "Player", "Ladder"]
    main = (
        rungs.sort_values(["Distance", "Line"], ascending=[True, False], na_position="last")
        .drop_duplicates(ladder)
        .loc[:, [*ladder, "Line"]]
    )
    flagged = rungs.merge(main, on=[*ladder, "Line"], how="left", indicator=True)
    return pd.Series(flagged["_merge"].eq("both").to_numpy(), index=offers.index)


def same_subject(one: Mapping, other: Mapping) -> bool:
    """Whether two legs are one subject, which never share an entry.

    Two player legs are when one name holds the other, as a combo holds its players. Two
    lines are when they share a ``Player``: a team's lines, or a game's matchup and total,
    both keyed on its home team. A line is never a player's subject.
    """
    a, b = leg_field(one, "player"), leg_field(other, "player")
    if is_line(one) or is_line(other):
        return is_line(one) and is_line(other) and a == b
    return a in b or b in a


def player_teams(legs: Sequence[Mapping]) -> set[str]:
    """The teams of an entry's player legs, the sides it covers.

    A line's own team is no player of it, so only player legs count. A team is as the leg
    spells it, so a combo of both teams' players is one ``A/B`` string.
    """
    return {team for leg in legs if not is_line(leg) and (team := leg_field(leg, "team"))}


def game_identity(leg: Mapping) -> str:
    """Use the official game for verified legs and the matchup label for older records."""
    game_id = leg_field(leg, "game_id")
    return game_id if isinstance(game_id, str) and game_id else leg_field(leg, "game") or ""


def lines_allowed(legs: Sequence[Mapping], platform: str = "Underdog") -> bool:
    """Apply the known structural rules for mixing a game line and player picks."""
    lines = [leg for leg in legs if is_line(leg)]
    if not lines:
        return True
    if len(lines) != 1 or len(legs) < 3:
        return False
    line = lines[0]
    combinable = line.get("game_combinable", line.get("Game Combinable"))
    if isinstance(combinable, (bool, np.bool_)) and not combinable:
        return False
    if platform == "Sleeper":
        return True
    return _covers_game_sides(legs, line)


def _covers_game_sides(legs: Sequence[Mapping], line: Mapping) -> bool:
    same_game = legs
    if pair_market(line):
        same_game = [
            leg
            for leg in legs
            if game_identity(leg) == game_identity(line)
            and leg_field(leg, "league") == leg_field(line, "league")
        ]
    return set((leg_field(line, "game") or "").split("/")) <= player_teams(same_game)


def pair_market(leg: Mapping) -> str:
    """Name an event predicate consistently in historical and live pair tables."""
    parts = [leg_field(leg, f"game_{field}") for field in ("window", "market", "outcome", "tie")]
    return "game/" + "/".join(parts) if all(isinstance(p, str) and p for p in parts) else ""


def corr_key(leg: Mapping, market: str | None = None, *, explicit_line: bool = False) -> str:
    """Identify a leg in the correlation snapshot by its canonical market and displayed side."""
    market = market or leg_field(leg, "market")
    key = f"{leg_field(leg, 'player')}|{market}|{leg_field(leg, 'bet')}"
    option = leg_field(leg, "game_option_id")
    if isinstance(option, str) and option:
        return f"{key}|{option}"
    if explicit_line:
        line = leg.get("line", leg.get("Line"))
        return f"{key}|{float(line):.15g}"
    return key
