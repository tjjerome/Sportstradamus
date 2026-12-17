"""A game's api-web ``play-by-play`` payload as counted events.

The gamelog holds a player's totals for a game. The engine also needs when each shot, goal and
penalty came, at what strength and score, and who was in net, so :func:`parse` reads a payload
into two frames:

- **events** (``EVENT_DTYPES``), one row a play kept, in the feed's order: ``game_id``;
  ``order`` (the feed's ``sortOrder``); ``period`` and ``seconds`` played in it; ``team`` (the
  acting team's code as the gamelog writes it: the shooter's on a blocked shot, ``""`` where
  none); ``player`` (the scorer, the shooter, the faceoff's winner, the hitter or the penalized
  player, 0 for none named); ``second`` (a goal's first assister, a blocked shot's blocker, a
  faceoff's loser, the player hit, or who drew a penalty, else 0) and ``third`` (a goal's second
  assister); ``kind`` (a value of ``KINDS``); ``sub_type`` (a penalty's or a miss's, as the feed
  gives it); ``minutes`` of a penalty; ``goalie`` shot at (0 for an empty net); the strength the
  play found, ``away_skaters`` and ``home_skaters`` and whether each side's net was
  ``away_empty`` or ``home_empty``; ``away_score`` and ``home_score`` after it.
- **games** (``GAME_DTYPES``), the game's one row: ``away`` and ``home`` as the gamelog writes
  them, ``away_score`` and ``home_score`` as it ended, the goal a shootout adds counted;
  ``ended`` (``REG``, ``OT`` or ``SO``, the last period's type); ``playoff``; ``start``, naive
  UTC; and ``away_power_play`` and ``home_power_play``, the seconds each side had more men on
  the ice, a goalie counted among them.

A shootout's attempts are dropped: they count in no player's box. :func:`box` sums the events
under the gamelog's stat names.
"""

import pandas as pd

from sportstradamus.helpers import team_code

GOAL = "goal"
SHOT = "shot"
MISS = "miss"
BLOCK = "block"
FACEOFF = "faceoff"
HIT = "hit"
PENALTY = "penalty"
PERIOD_START = "period start"
PERIOD_END = "period end"
# An event's kind by the feed's ``typeDescKey``; a play of any other is dropped. ``SHOT`` is a
# save's: a goal is a shot on goal too.
KINDS = {
    "goal": GOAL,
    "shot-on-goal": SHOT,
    "missed-shot": MISS,
    "blocked-shot": BLOCK,
    "faceoff": FACEOFF,
    "hit": HIT,
    "penalty": PENALTY,
    "period-start": PERIOD_START,
    "period-end": PERIOD_END,
}
# The feed's fields holding an event's ``player``, ``second`` and ``third``, by kind.
_PEOPLE = {
    GOAL: ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId"),
    SHOT: ("shootingPlayerId",),
    MISS: ("shootingPlayerId",),
    BLOCK: ("shootingPlayerId", "blockingPlayerId"),
    FACEOFF: ("winningPlayerId", "losingPlayerId"),
    HIT: ("hittingPlayerId", "hitteePlayerId"),
    PENALTY: ("committedByPlayerId", "drawnByPlayerId"),
}
_PEOPLE_COLUMNS = ("player", "second", "third")
# The feed's ``gameType`` of a playoff game and ``periodType`` of a shootout.
_PLAYOFF = 3
_SHOOTOUT = "SO"
# A shot a teammate's body stopped: no block in the box score.
TEAMMATE_BLOCKED = "teammate-blocked"
EVENT_DTYPES = {
    "game_id": "object",
    "order": "int32",
    "period": "int8",
    "seconds": "int16",
    "team": "object",
    "player": "int32",
    "second": "int32",
    "third": "int32",
    "kind": "object",
    "sub_type": "object",
    "minutes": "int8",
    "goalie": "int32",
    "away_skaters": "int8",
    "home_skaters": "int8",
    "away_empty": "bool",
    "home_empty": "bool",
    "away_score": "int8",
    "home_score": "int8",
}
GAME_DTYPES = {
    "game_id": "object",
    "away": "object",
    "home": "object",
    "away_score": "int8",
    "home_score": "int8",
    "ended": "object",
    "playoff": "bool",
    "start": "datetime64[ns]",
    "away_power_play": "int16",
    "home_power_play": "int16",
}
# The gamelog's box score columns the events sum to: a skater's, then a goalie's.
SKATER_STATS = ["goals", "assists", "shots", "blocked", "hits", "faceOffWins"]
GOALIE_STATS = ["saves", "goalsAgainst"]
# What the engine's rates are read off beside them: a skater's counts with more men on the ice
# than the other side and his goals into an empty net, and the shots a goalie faced a man short.
SPLIT_STATS = ["pp goals", "pp assists", "pp shots", "empty goals", "pp faced"]
BOX_KEYS = ["game_id", "team", "player", "period"]
BOX_DTYPES = {
    "game_id": "object",
    "team": "object",
    "player": "int32",
    "period": "int8",
    **dict.fromkeys(
        [*SKATER_STATS, "faceOffsTaken", "powerPlayPoints", *GOALIE_STATS, *SPLIT_STATS], "int16"
    ),
}
# The widest miss against the gamelog a parsed game is kept with. The gamelog is MoneyPuck's,
# which leaves out a shot or two the league counts in three games of ten, and a goalie's saves
# add them up; a feed cut short misses by more.
MAX_MISS = 3


def parse(payload: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A game's events and its ``games`` row (the module docstring's frames)."""
    game_id = str(payload["id"])
    codes = {}
    for side in ("awayTeam", "homeTeam"):
        team = payload[side]
        codes[team["id"]] = team_code("NHL", team["abbrev"])
    score = dict.fromkeys(codes, 0)
    rows = []
    for play in payload["plays"]:
        kind, period = KINDS.get(play["typeDescKey"]), play["periodDescriptor"]
        if kind is None or period["periodType"] == _SHOOTOUT:
            continue
        details = play.get("details", {})
        team = details.get("eventOwnerTeamId")
        if kind == GOAL:
            score[team] += 1
        people = [details.get(field, 0) for field in _PEOPLE.get(kind, ())]
        minutes, _, seconds = play["timeInPeriod"].partition(":")
        away_goalie, away_skaters, home_skaters, home_goalie = map(int, play["situationCode"])
        rows.append(
            (
                game_id,
                play["sortOrder"],
                period["number"],
                60 * int(minutes) + int(seconds),
                codes.get(team, ""),
                *people,
                *[0] * (3 - len(people)),
                kind,
                details.get("descKey") or details.get("reason") or "",
                details.get("duration", 0),
                details.get("goalieInNetId", 0),
                away_skaters,
                home_skaters,
                not away_goalie,
                not home_goalie,
                *score.values(),
            )
        )
    events = pd.DataFrame(rows, columns=list(EVENT_DTYPES)).astype(EVENT_DTYPES)
    men = strengths(events, pd.Series(True, events.index))
    lasted = spans(events)
    game = (
        game_id,
        *codes.values(),
        payload["awayTeam"]["score"],
        payload["homeTeam"]["score"],
        payload["gameOutcome"]["lastPeriodType"],
        payload["gameType"] == _PLAYOFF,
        pd.Timestamp(payload["startTimeUTC"]).tz_localize(None),
        round(lasted[men["other"] > men["own"]].sum()),
        round(lasted[men["own"] > men["other"]].sum()),
    )
    return events, pd.DataFrame([game], columns=list(GAME_DTYPES)).astype(GAME_DTYPES)


def box(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Each player's box score by game and period, from the events of any games.

    Returns:
        ``BOX_DTYPES``: ``BOX_KEYS``, then the counts under the gamelog's names; a row for
        each player with a count in the period.
    """
    kind = events["kind"]
    sides = games.set_index("game_id")[["away", "home"]]
    ours = events["game_id"].map(sides["home"]) == events["team"]
    other = events["game_id"].map(sides["away"]).where(ours, events["game_id"].map(sides["home"]))
    goal, faceoff = kind == GOAL, kind == FACEOFF
    on_goal = goal | (kind == SHOT)
    strength = strengths(events, ours)
    power_play = strength["own"] > strength["other"]
    # The gamelog's power-play point is one scored five on four, both goalies in: the league's
    # own also counts five on three, four on three and six on four.
    five_on_four = (
        goal & (strength["skaters"] == 5) & (strength["other skaters"] == 4)
        & ~events["away_empty"] & ~events["home_empty"]
    )  # fmt: skip
    blocked = (kind == BLOCK) & (events["sub_type"] != TEAMMATE_BLOCKED)
    # Each stat's events, the column of the player credited and whether his team is the
    # acting one.
    credits = [
        ("goals", goal, "player", True),
        ("assists", goal, "second", True),
        ("assists", goal, "third", True),
        ("shots", on_goal, "player", True),
        ("blocked", blocked, "second", False),
        ("hits", kind == HIT, "player", True),
        ("faceOffWins", faceoff, "player", True),
        ("faceOffsTaken", faceoff, "player", True),
        ("faceOffsTaken", faceoff, "second", False),
        ("saves", kind == SHOT, "goalie", False),
        ("goalsAgainst", goal, "goalie", False),
        ("pp goals", goal & power_play, "player", True),
        ("pp assists", goal & power_play, "second", True),
        ("pp assists", goal & power_play, "third", True),
        ("pp shots", on_goal & power_play, "player", True),
        ("empty goals", goal & (events["goalie"] == 0), "player", True),
        ("pp faced", on_goal & power_play, "goalie", False),
        *(("powerPlayPoints", five_on_four, earner, True) for earner in _PEOPLE_COLUMNS),
    ]
    parts = []
    for stat, of_stat, credited, own in credits:
        rows = events[of_stat & (events[credited] > 0)]
        part = rows[["game_id", "period"]].assign(
            team=rows["team"] if own else other[rows.index], player=rows[credited], **{stat: 1}
        )
        parts.append(part.reindex(columns=list(BOX_DTYPES), fill_value=0))
    return pd.concat(parts).groupby(BOX_KEYS, as_index=False).sum().astype(BOX_DTYPES)


def spans(events: pd.DataFrame) -> pd.Series:
    """Seconds of its period each event's strength lasted before it, as far as the plays tell.

    The feed gives the strength each play found. Where that is not what the play before found,
    and that play neither scored nor sent anybody off, a penalty ran out or a goalie left
    somewhere between the two: half the time goes to each. Read wholly at the later play's
    strength, power plays would come out a twentieth short and their shots as much too fast.
    """
    in_order = events.sort_values(["game_id", "period", "seconds", "order"])
    since = in_order.groupby(["game_id", "period"])["seconds"].diff().fillna(0)
    strength = in_order[["away_skaters", "home_skaters", "away_empty", "home_empty"]].astype(int)
    turned = strength.diff().ne(0).any(axis=1) & ~in_order["kind"].shift().isin((GOAL, PENALTY))
    earlier = (since / 2).where(turned, 0.0)
    return (since - earlier + earlier.shift(-1, fill_value=0.0)).reindex(events.index)


def strengths(events: pd.DataFrame, ours: pd.Series) -> pd.DataFrame:
    """How many each event's acting team and the other had on the ice.

    Args:
        events: The events (``EVENT_DTYPES``).
        ours: Whether the acting team is the home team.

    Returns:
        ``skaters`` and ``other skaters``; and ``own`` and ``other``, the same with a goalie
        counted: the side with more has a power play, an extra attacker for a goalie none.
    """
    columns = {}
    for side in ("away", "home"):
        columns[side] = events[f"{side}_skaters"]
        columns[f"{side} men"] = columns[side] + ~events[f"{side}_empty"]
    return pd.DataFrame(
        {
            name: columns[f"home{men}"].where(acting, columns[f"away{men}"])
            for name, men, acting in (
                ("skaters", "", ours),
                ("other skaters", "", ~ours),
                ("own", " men", ours),
                ("other", " men", ~ours),
            )
        }
    )


def reconcile(
    counted: pd.DataFrame, events: pd.DataFrame, games: pd.DataFrame, played: pd.DataFrame
) -> str | None:
    """Why a parsed game is not fit to store, or None where it is.

    A game is fit where its goals come to its final score, a shootout's aside, and no stat of
    any row of ``played`` is over ``MAX_MISS`` from the events' sum.

    Args:
        counted: ``box`` of the game.
        events: Its events.
        games: Its ``games`` row.
        played: The game's gamelog rows. A skater's ``GOALIE_STATS`` there are his team's
            while he was on the ice, so only a goalie is held to them.
    """
    final, last = games.iloc[0], events.iloc[-1]
    scored = last["away_score"] + last["home_score"] + (final["ended"] == _SHOOTOUT)
    if scored != final["away_score"] + final["home_score"]:
        return f"its goals come to {scored}, not {final['away_score']}-{final['home_score']}"
    goalie = played["position"] == "G"
    for rows, stats in ((played[~goalie], SKATER_STATS), (played[goalie], GOALIE_STATS)):
        logged = rows.set_index(rows["playerId"].astype(int))[stats]
        summed = counted.groupby("player")[stats].sum().reindex(logged.index, fill_value=0)
        miss = (summed - logged).abs().stack()
        if miss.max() > MAX_MISS:
            player, stat = miss.idxmax()
            return (
                f"{stat} of player {player} is {summed.at[player, stat]} in the play-by-play "
                f"and {logged.at[player, stat]:.0f} in the gamelog"
            )
    return None
