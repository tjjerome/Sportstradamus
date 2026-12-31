"""A game's ``PlayByPlayV3`` payload as counted events and spells on court.

The gamelog holds a player's totals for a game. The engine also needs when each shot, rebound
and foul came, who assisted, and who was on the court, so :func:`parse` reads a payload's
actions into two frames:

- **events** (``EVENT_DTYPES``), one row an action kept, in the feed's order: ``game_id``;
  ``order`` (the feed's ``actionId``: its ``actionNumber`` repeats and runs out of order);
  ``period`` and ``seconds_left`` in it; ``team`` (the acting team's code as the gamelog
  writes it, ``""`` where none); ``player`` (his id, 0 for a team's action or none); ``kind``
  (a value of ``KINDS``, a steal, a block, or a period's start or end); ``sub_type`` as the
  feed gives it; ``made`` (a shot or a free throw); ``points`` (a shot's 2 or 3 made or
  missed, a free throw's 1); ``second`` (a made shot's assister, the player a substitution
  brings in, else 0); ``offensive`` (a rebound after the rebounder's own team missed);
  ``personal`` (a foul that counts toward the box score's); ``home_score`` and
  ``away_score`` after the action. Replays and ejections are dropped.
- **stints** (``STINT_DTYPES``), one row a player's spell on court: ``game_id``, ``team``,
  ``player``, ``period``, and ``start_left`` and ``end_left``, the seconds left in the period
  when he came on and went off.

The feed names an assister, the player coming in and the blocker of a heave in text only.
Each is resolved to a player id; one that fits no single player is ``UNRESOLVED``, and
:func:`reconcile` refuses the game. :func:`box` sums both frames under the gamelog's stat
names, with the free throw trips the gamelog does not count.
"""

import re
import unicodedata
from collections.abc import Mapping

import pandas as pd

from sportstradamus.simulation.basketball.plays import RULES, Rules
from sportstradamus.stats import nba, wnba

# The gamelog's box score columns an event counts toward.
STATS = [
    "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
    "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF",
]  # fmt: skip
# Other feeds' codes for a league's teams, to its gamelog's.
TEAM_CODES = {"NBA": nba.TEAM_ABBR_FIXUPS, "WNBA": wnba.TEAM_ABBR_FIXUPS}
# The ``player`` or ``second`` of a name in the text that fits no single player.
UNRESOLVED = -1
# The widest miss against the gamelog a parsed game is kept with: the league corrects a box
# score by a rebound or an assist after the feed is final, and a parse failure misses by more.
MAX_MISS = 1

SHOT = "shot"
HEAVE = "heave"
FREE_THROW = "free throw"
REBOUND = "rebound"
TURNOVER = "turnover"
FOUL = "foul"
STEAL = "steal"
BLOCK = "block"
SUBSTITUTION = "substitution"
# An event's kind by the feed's ``actionType``. A heave is a team's missed shot at a period's
# end, charged to no player. The feed leaves a steal's and a block's type blank.
KINDS = {
    "Made Shot": SHOT,
    "Missed Shot": SHOT,
    "Heave": HEAVE,
    "Free Throw": FREE_THROW,
    "Rebound": REBOUND,
    "Turnover": TURNOVER,
    "Foul": FOUL,
    "Substitution": SUBSTITUTION,
    "Jump Ball": "jump ball",
    "Violation": "violation",
    "Timeout": "timeout",
}
EVENT_DTYPES = {
    "game_id": "object",
    "order": "int32",
    "period": "int8",
    "seconds_left": "float32",
    "team": "object",
    "player": "int32",
    "kind": "object",
    "sub_type": "object",
    "made": "bool",
    "points": "int8",
    "second": "int32",
    "offensive": "bool",
    "personal": "bool",
    "home_score": "int16",
    "away_score": "int16",
}
STINT_DTYPES = {
    "game_id": "object",
    "team": "object",
    "player": "int32",
    "period": "int8",
    "start_left": "float32",
    "end_left": "float32",
}
BOX_KEYS = ["game_id", "team", "player", "period"]
BOX_DTYPES = {
    "game_id": "object",
    "team": "object",
    "player": "int32",
    "period": "int8",
    **dict.fromkeys(STATS, "int16"),
    "trips": "int16",
    "fouled twos": "int16",
    "technical throws": "int16",
    "seconds": "float32",
}

# A made shot's description ends with its assist: "(Brunson 1 AST)", the passer by last name,
# with the start of his first name where two teammates share it: "(Jal. Williams 2 AST)".
ASSIST = re.compile(r"\(([^()]+?) \d+ AST\)")
# The gamelog drops the generational suffix the feed writes: "Porter Jr.".
_SUFFIX = re.compile(r" (jr\.?|sr\.?|ii|iii|iv|v)$")
_SUBSTITUTION = re.compile(r"SUB: (.+) FOR ")
_CREDIT = re.compile(r"(.+) (STEAL|BLOCK) \(")
_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")
# The fouls the box score leaves out of a player's personal fouls, as ``subType`` names them.
_TECHNICAL = "Technical|Defense 3 Second|Flopping|Bench"
# The free throw that opens a trip of two or three, flagrant and clear-path ones too; a lone
# throw and a technical's are no trip.
TRIP_START = "1 of [23]"


def parse(
    payload: dict,
    played: pd.DataFrame,
    names: Mapping[str, Mapping[int, str]],
    league: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A game's events and stints (the module docstring's frames).

    A name in the text is looked for among the team's players, in turn: those with an action
    in the game, by the feed's own spelling of them, which alone tells "Jackson Jr." from a
    teammate "Jackson"; those of ``played``; those of ``names``. The first that holds exactly
    one fit names him. A name that fits nobody is looked for twice more: among those with an
    action by the feed's spelling with an initial ("A. Smith"), which names a teammate of the
    same last name the gamelog lacks; then among those of ``played`` with a hyphenated last
    name, by its first part.

    A rebound is offensive where the last attempt (a shot, a free throw or a heave) was the
    rebounder's own team's. The running counts in a rebound's text are no guide: the feed
    writes the same counts on two rebounds seconds apart.

    Args:
        payload: ``PlayByPlayV3(...).get_dict()``.
        played: The game's gamelog rows, which list nobody under a minute.
        names: ``team_names`` of the whole gamelog: who else a team may send on.
        league: Its ``plays.RULES`` set the periods' lengths, its ``TEAM_CODES`` the teams'.
    """
    feed = pd.DataFrame(payload["game"]["actions"])
    # The gamelog's code from the first, so every lookup by team and every frame holds it.
    feed["teamTricode"] = feed["teamTricode"].replace(TEAM_CODES[league])
    credit = feed["description"].str.extract(_CREDIT)
    feed["kind"] = (
        feed["actionType"]
        .map(KINDS)
        .mask(feed["actionType"] == "period", "period " + feed["subType"])
        .mask(feed["actionType"] == "", credit[1].str.lower())
    )
    feed["credited"] = credit[0]
    # What is left untyped is a replay or an ejection.
    feed = feed[feed["kind"].notna()]
    kind, text = feed["kind"], feed["description"]

    of_team = feed[feed["teamTricode"] != ""]
    sides = dict(zip(of_team["location"], of_team["teamTricode"], strict=True))
    # A technical carries no side, and a coach's must find no team by it.
    sides.pop("", None)
    # A team's own action, a heave and its block carry no team, only its side of the floor.
    team = (
        feed["teamTricode"]
        .where(feed["teamTricode"] != "")
        .fillna(feed["location"].map(sides))
        .fillna("")
    )
    # Without a team the person is no player: a team's own action carries the team's id there,
    # a coach's technical his.
    player = feed["personId"].where(feed["teamTricode"] != "", 0)

    acted = of_team[of_team["playerName"] != ""]
    spelled, initialled = (
        acted["personId"]
        .groupby([acted["teamTricode"], acted[spelling].map(_folded)])
        .agg(set)
        .to_dict()
        for spelling in ("playerName", "playerNameI")
    )
    dressed = team_names(played)
    # The feed rewrites a player's name everywhere but in the text of her old games, which
    # keeps "Laney" of the player it now spells "Laney-Hamilton".
    renamed = {
        team: {player: name.partition("-")[0] for player, name in of.items() if "-" in name}
        for team, of in dressed.items()
    }

    def named(team: str, name: str) -> int:
        fits = spelled.get((team, name), ())
        for known in (dressed, names):
            if len(fits) == 1:
                break
            fits = fitting(name, known.get(team, {}))
        # Only a name that fits nobody is looked for further, so no game these leave whole
        # is read any differently for them.
        fits = fits or initialled.get((team, name), ()) or fitting(name, renamed.get(team, {}))
        return next(iter(fits)) if len(fits) == 1 else UNRESOLVED

    shot, free_throw = kind == SHOT, kind == FREE_THROW
    made = (feed["actionType"] == "Made Shot") | (free_throw & ~text.str.startswith("MISS"))
    # The block of a heave carries no id.
    nameless = kind.isin([STEAL, BLOCK]) & (player == 0)
    in_text = (
        text.str.extract(ASSIST)[0]
        .fillna(text.str.extract(_SUBSTITUTION)[0])
        .fillna(feed["credited"].where(nameless))
        .dropna()
    )
    found = pd.Series(
        [named(*pair) for pair in zip(team[in_text.index], in_text, strict=True)],
        index=in_text.index,
        dtype="int64",
    ).reindex(feed.index, fill_value=0)
    player, second = player.where(~nameless, found), found.where(~nameless, 0)

    # A rebound follows a miss, so the last attempt before one is the miss it came off.
    attempted = team.where(shot | free_throw | (kind == HEAVE)).ffill()

    clock = feed["clock"].str.extract(_CLOCK).astype(float)
    scores = feed[["scoreHome", "scoreAway"]].apply(pd.to_numeric).ffill().fillna(0)
    events = pd.DataFrame(
        {
            "game_id": payload["game"]["gameId"],
            "order": feed["actionId"],
            "period": feed["period"],
            "seconds_left": clock[0] * 60 + clock[1],
            "team": team,
            "player": player,
            "kind": kind,
            "sub_type": feed["subType"],
            "made": made,
            "points": feed["shotValue"].where(shot, free_throw.astype(int)),
            "second": second,
            "offensive": (kind == REBOUND) & (team == attempted),
            "personal": (kind == FOUL) & ~feed["subType"].str.contains(_TECHNICAL),
            "home_score": scores["scoreHome"],
            "away_score": scores["scoreAway"],
        }
    )
    events = events.astype(EVENT_DTYPES).reset_index(drop=True)
    return events, _stints(events, RULES[league])


def _stints(events: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    """Each player's spells on court in a game, from its events.

    A player is on court from a period's start if in it he acts, or is taken off before any
    substitution brings him on; a technical foul is no act, the bench draws them too. One
    brought on is on from that clock, and whoever is on at a period's end plays to it. A
    starter who neither acts nor leaves in a period is missed for it.
    """
    acts = events[(events["player"] != 0) & ((events["kind"] != FOUL) | events["personal"])]
    stints = []
    for period, of_period in acts.groupby("period"):
        length = rules.period_seconds if period <= rules.periods else rules.overtime_seconds
        # Each player on court with his team and the clock he came on at, and everyone the
        # period has placed, on court or off.
        on: dict[int, tuple[str, float]] = {}
        placed: set[int] = set()
        columns = ["team", "player", "kind", "second", "seconds_left"]
        for team, player, kind, second, left in of_period[columns].itertuples(index=False):
            if kind == SUBSTITUTION:
                _, since = on.pop(player, (team, length))
                stints.append((team, player, period, since, left))
                on[second] = (team, left)
                placed |= {player, second}
            elif player not in placed:
                on[player] = (team, length)
                placed.add(player)
        stints += [(team, player, period, since, 0.0) for player, (team, since) in on.items()]
    frame = pd.DataFrame(stints, columns=list(STINT_DTYPES)[1:])
    frame.insert(0, "game_id", events["game_id"].iat[0])
    return frame.astype(STINT_DTYPES)


def fouled_makes(events: pd.DataFrame) -> pd.Series:
    """Whether each of ``events`` is a made shot its shooter was fouled on.

    His next shot or free throw of the game is a lone throw. The events are read in their
    own order, a game's.
    """
    kind = events["kind"]
    scoring = events[(kind == SHOT) | (kind == FREE_THROW)]
    after = scoring.groupby("game_id")[["player", "kind", "sub_type"]].shift(-1)
    lone = (after["kind"] == FREE_THROW) & after["sub_type"].str.endswith("1 of 1", na=False)
    fouled = (scoring["kind"] == SHOT) & scoring["made"] & lone
    return (fouled & (after["player"] == scoring["player"])).reindex(events.index, fill_value=False)


def box(events: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Each player's box score by game and period, from events and stints of any games.

    Returns:
        ``BOX_DTYPES``: ``BOX_KEYS``, ``STATS`` under the gamelog's names, ``trips`` (his
        trips to the line for two or three free throws), ``fouled twos`` (his made twos he
        was fouled on), ``technical throws`` (the technical free throws he took) and
        ``seconds`` on court; a row for each player with an event or a stint in the period.
    """
    kind, made = events["kind"], events["made"]
    shot, three = kind == SHOT, events["points"] == 3
    free_throw, rebound = kind == FREE_THROW, kind == REBOUND
    counted = pd.DataFrame(
        {
            "PTS": events["points"].where(made, 0),
            "FGM": shot & made,
            "FGA": shot,
            "FG3M": shot & made & three,
            "FG3A": shot & three,
            "FTM": free_throw & made,
            "FTA": free_throw,
            "OREB": rebound & events["offensive"],
            "DREB": rebound & ~events["offensive"],
            "STL": kind == STEAL,
            "BLK": kind == BLOCK,
            "TOV": kind == TURNOVER,
            "PF": events["personal"],
            "trips": free_throw & events["sub_type"].str.contains(TRIP_START),
            "fouled twos": fouled_makes(events) & ~three,
            "technical throws": free_throw & events["sub_type"].str.contains("Technical"),
        }
    ).astype("int64")
    credits = pd.concat([events[BOX_KEYS], counted], axis=1)[events["player"] > 0]
    assists = events.loc[shot & (events["second"] > 0), ["game_id", "team", "period"]].assign(
        player=events["second"], AST=1
    )
    court = stints[BOX_KEYS].assign(seconds=stints["start_left"] - stints["end_left"])
    parts = [
        part.reindex(columns=list(BOX_DTYPES), fill_value=0) for part in (credits, assists, court)
    ]
    return pd.concat(parts).groupby(BOX_KEYS, as_index=False).sum().astype(BOX_DTYPES)


def reconcile(events: pd.DataFrame, stints: pd.DataFrame, played: pd.DataFrame) -> str | None:
    """Why a parsed game is not fit to store, or None where it is.

    A game is fit where every name in its text resolved and no stat of any row of ``played``
    (the game's gamelog rows) is over ``MAX_MISS`` from the events' sum.
    """
    unresolved = events.loc[
        (events["player"] == UNRESOLVED) | (events["second"] == UNRESOLVED), "order"
    ]
    if len(unresolved):
        return f"the name in action {', '.join(map(str, unresolved))} fits no single player"
    logged = played.set_index("PLAYER_ID")[STATS]
    summed = box(events, stints).groupby("player")[STATS].sum().reindex(logged.index, fill_value=0)
    miss = (summed - logged).abs().stack()
    if miss.max() > MAX_MISS:
        player, stat = miss.idxmax()
        return (
            f"{stat} of player {player} is {summed.at[player, stat]} in the play-by-play "
            f"and {logged.at[player, stat]} in the gamelog"
        )
    return None


def team_names(log: pd.DataFrame) -> dict[str, dict[int, str]]:
    """Each team's players in gamelog rows: ``plain`` full names by player id, by tricode."""
    return {
        team: dict(zip(rows["PLAYER_ID"], rows["PLAYER_NAME"].map(plain), strict=True))
        for team, rows in log.groupby("TEAM_ABBREVIATION")
    }


def fitting(text: str, full_names: Mapping[int, str]) -> list[int]:
    """The players of ``full_names`` (``plain`` full names by id) the feed's text name fits.

    The text holds a last name, matched whole, behind the start of the first name where two
    teammates share it: "Jal. Williams".
    """
    first, _, last = plain(text).rpartition(". ")
    return [
        player
        for player, name in full_names.items()
        if name.endswith(" " + last) and name.startswith(first)
    ]


def plain(name: str) -> str:
    """``name`` without its accents, case, apostrophes or generational suffix."""
    return _SUFFIX.sub("", _folded(name).lower().replace("'", ""))


def _folded(name: str) -> str:
    """``name`` without its accents: the feed's text drops them, its ``playerName`` keeps them."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
