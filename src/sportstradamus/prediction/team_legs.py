"""Team, matchup and game legs (lines) beside a game's player legs in the entry engine.

A line rides the player engine. It takes its level's slot (``SLOTS``) where a player leg
takes his position, so every pair holding it reads correlation 0 until the pair model
names a line, and a game's pool holds its best ``MAX_GAME_LINES`` apart from the player
caps. Two legs of one subject (``same_subject``) never share an entry, and a line needs a
player of each of its game's teams beside it (``lines_allowed``).
"""

from collections.abc import Mapping, Sequence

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


def lines_allowed(legs: Sequence[Mapping]) -> bool:
    """Whether each line of an entry has a player leg of each of its game's teams beside it.

    Underdog refuses a game line unless a player of both teams is selected.
    """
    teams = player_teams(legs)
    return all(set(leg_field(leg, "game").split("/")) <= teams for leg in legs if is_line(leg))
