"""A game's stats API ``playByPlay`` payload as plays with the bases before and after each.

The gamelog holds a player's totals for a game. The engine also needs who stood on which base
when each plate appearance came, where each of them went on it, who was pitching, and what
happened between pitches, so :func:`parse` reads a payload into three frames:

- **events** (``EVENT_DTYPES``), one row a play, in the game's order: ``game_id``; ``order``
  (the feed's plate appearance times 100, plus its event); ``inning`` and ``bottom``;
  ``batter`` and ``pitcher``, with the side each took (``stand``, ``throws``); ``kind`` (the
  feed's ``eventType``); ``plate`` (a finished plate appearance, where a row that is none is
  a running play: a steal, a pickoff, a wild pitch, a balk); ``pitches`` thrown in the plate
  appearance, on the row that ends it; ``outs`` before the play; the runners ``first``,
  ``second`` and ``third`` held before it (0 for an empty base); where the batter and each of
  them went (``batter_to``, ``first_to``, ``second_to``, ``third_to``: a value of ``OUT``,
  the base reached, ``SCORED``, or ``NOBODY``); ``rbi``; and ``stole`` and ``caught``, the
  bases whose runner was credited a steal or was caught or picked off (``BASE_BITS``).
- **games** (``GAME_DTYPES``), the game's one row: ``away`` and ``home`` as the gamelog writes
  them, the final ``away_score`` and ``home_score``, its ``innings``, ``start`` (naive UTC,
  the first pitch) and each side's starting pitcher.
- **box** (``BOX_DTYPES``), each player's counts by inning and by the batter's and the
  pitcher's sides (``stand``, ``throws``), under the gamelog's stat names where it has one.
  ``second chances`` and ``third chances`` count the plays a runner stood where he could steal
  that base: on first with second open, or on second with third open and nobody stealing
  second ahead of him.

A steal taken on the pitch that ends a plate appearance is a running play of its own, before
the plate appearance's row: the engine draws the two apart. A runner caught on that pitch for
the third out comes after it.
"""

from collections import Counter, defaultdict
from typing import NamedTuple

import pandas as pd

OUT = 0
SCORED = 4
NOBODY = -1
# ``stole`` and ``caught`` name runners by the base each stood on before the play.
BASE_BITS = {1: 1, 2: 2, 3: 4}
_BASES = {"1B": 1, "2B": 2, "3B": 3, "score": SCORED}
# The feed's ``eventType`` of a play that ends a plate appearance; any other is a running play.
WALKS = ("walk", "intent_walk", "hit_by_pitch")
HITS = ("single", "double", "triple", "home_run")
STRIKEOUTS = ("strikeout", "strikeout_double_play")
IN_PLAY_OUTS = (
    "field_out", "force_out", "grounded_into_double_play", "double_play", "triple_play",
    "fielders_choice", "fielders_choice_out", "field_error", "sac_fly", "sac_fly_double_play",
    "sac_bunt", "sac_bunt_double_play", "catcher_interf",
)  # fmt: skip
PLATE_KINDS = frozenset((*WALKS, *HITS, *STRIKEOUTS, *IN_PLAY_OUTS))
# A runner's move of these kinds on the pitch that ends a plate appearance is not the batter's
# doing.
_STEAL, _CAUGHT, _PICKOFF = "stolen_base", "caught_stealing", "pickoff"
_OWN_RUNNING = (_STEAL, _CAUGHT, _PICKOFF, "defensive_indiff")
EVENT_DTYPES = {
    "game_id": "object",
    "order": "int32",
    "inning": "int8",
    "bottom": "bool",
    "batter": "int32",
    "pitcher": "int32",
    "stand": "object",
    "throws": "object",
    "kind": "object",
    "plate": "bool",
    "pitches": "int8",
    "outs": "int8",
    "first": "int32",
    "second": "int32",
    "third": "int32",
    "batter_to": "int8",
    "first_to": "int8",
    "second_to": "int8",
    "third_to": "int8",
    "rbi": "int8",
    "stole": "int8",
    "caught": "int8",
}
GAME_DTYPES = {
    "game_id": "object",
    "away": "object",
    "home": "object",
    "away_score": "int8",
    "home_score": "int8",
    "innings": "int8",
    "start": "datetime64[ns]",
    "away_starter": "int32",
    "home_starter": "int32",
}
# The gamelog's columns a batter's and a pitcher's counts are checked against. Its walks count
# a hit batter, a batter's and a pitcher's alike.
BATTER_STATS = [
    "plateAppearances", "batter strikeouts", "walks", "singles", "doubles", "triples",
    "home runs", "runs", "rbi", "stolen bases",
]  # fmt: skip
PITCHER_STATS = [
    "batters faced", "pitcher strikeouts", "walks allowed", "hits allowed", "home runs allowed",
    "pitching outs", "pitches thrown", "runs allowed",
]  # fmt: skip
# Those of them no scorer's ruling moves. A hit is ruled an error, or an error a hit, for days
# after a game, and the gamelog keeps the box score of the night: in 1 game of 40 a hit, a run
# batted in or a steal of the two differ, where the plays themselves agree.
FIRM_STATS = [
    "plateAppearances", "batter strikeouts", "walks", "home runs", "runs", "batters faced",
    "pitcher strikeouts", "walks allowed", "home runs allowed", "pitching outs", "pitches thrown",
    "runs allowed",
]  # fmt: skip
# The widest miss of one against the gamelog a parsed game is kept with; a feed cut short
# misses by more.
MAX_MISS = 1
# What the engine's rates are read off beside them: the times a runner was caught or picked
# off, his tries to steal (a steal or a time caught; those from second are the tries for
# third) and the chances he had, and a pitcher's hits by kind.
SPLIT_STATS = [
    "caught", "steal tries", "third tries", "second chances", "third chances",
    "singles allowed", "doubles allowed", "triples allowed",
]  # fmt: skip
BOX_KEYS = ["game_id", "team", "player", "inning", "stand", "throws"]
BOX_DTYPES = {
    "game_id": "object",
    "team": "object",
    "player": "int32",
    "inning": "int8",
    "stand": "object",
    "throws": "object",
    **dict.fromkeys([*BATTER_STATS, *PITCHER_STATS, *SPLIT_STATS], "int16"),
}
_BATTED = {
    **dict.fromkeys(STRIKEOUTS, "batter strikeouts"),
    **dict.fromkeys(WALKS, "walks"),
    "single": "singles",
    "double": "doubles",
    "triple": "triples",
    "home_run": "home runs",
}
_PITCHED = {
    **dict.fromkeys(STRIKEOUTS, "pitcher strikeouts"),
    **dict.fromkeys(WALKS, "walks allowed"),
    "single": "singles allowed",
    "double": "doubles allowed",
    "triple": "triples allowed",
    "home_run": "home runs allowed",
}
_TO = ("batter_to", "first_to", "second_to", "third_to")
_OUTS_AN_INNING = 3
_RUNNING = {_STEAL: "stolen bases", _CAUGHT: "caught"}
# The base a runner may steal from, the one ahead of him open, and the chance it counts as:
# the runner on first where second is open, else the one on second.
_CHANCES = {1: "second chances", 2: "third chances"}
# A play has a row for its plate appearance and one for each running play before it: far
# fewer than this.
_MOST_ROWS_A_PLAY = 20


def parse(
    game_id: str, payload: dict, away: str, home: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | str:
    """A game's events, its ``games`` row and its box (the module docstring's frames).

    Args:
        game_id: The gamelog's id of the game.
        payload: Its ``playByPlay``.
        away: The away team as the gamelog writes it.
        home: The home team, the same.

    Returns:
        The three frames, or why the plays do not follow one from the next: the outs or the
        runners a play leaves are not those the feed states after it.
    """
    game = _Game(game_id, (away, home))
    for play in payload["allPlays"]:
        fault = game.read(play)
        if fault:
            return fault
    final = payload["allPlays"][-1]["result"]
    games = pd.DataFrame(
        {
            "game_id": game_id,
            "away": away,
            "home": home,
            "away_score": final["awayScore"],
            "home_score": final["homeScore"],
            "innings": payload["allPlays"][-1]["about"]["inning"],
            "start": pd.Timestamp(payload["allPlays"][0]["about"]["startTime"]).tz_localize(None),
            "away_starter": game.starters[0],
            "home_starter": game.starters[1],
        },
        index=[0],
    ).astype(GAME_DTYPES)
    events = pd.DataFrame(game.rows, columns=list(EVENT_DTYPES)).astype(EVENT_DTYPES)
    counted = pd.DataFrame(
        [(game_id, *key, *(counts[stat] for stat in BOX_DTYPES if stat not in BOX_KEYS))
         for key, counts in game.box.items()],
        columns=list(BOX_DTYPES),
    ).astype(BOX_DTYPES)  # fmt: skip
    return events, games, counted


class _Game:
    """A game as its plays are read: the bases, the outs, who pitches, and the rows so far."""

    def __init__(self, game_id: str, teams: tuple[str, str]):
        self.game_id, self.teams = game_id, teams
        self.rows: list[tuple] = []
        self.box: dict[tuple, Counter] = defaultdict(Counter)
        self.half: tuple[int, bool] | None = None
        self.on: dict[int, int] = {}
        self.outs = 0
        # The pitcher of each side, away then home, and the one who started.
        self.mound = [0, 0]
        self.starters = [0, 0]

    def read(self, play: dict) -> str | None:
        """Add a play's rows; why it does not follow from the plays before it, else None."""
        about, kind = play["about"], play["result"]["eventType"]
        half = (about["inning"], not about["isTopInning"])
        if half != self.half:
            self.half, self.on, self.outs = half, {}, 0
        fielding = int(about["isTopInning"])
        final = play["matchup"]["pitcher"]["id"]
        if not self.mound[fielding]:
            self.mound[fielding] = self.starters[fielding] = _first_pitcher(play, final)
        pitches, closing = self._running_plays(play, fielding)
        self.mound[fielding] = final
        if kind in PLATE_KINDS:
            own = [move for move in closing if _kind(move).startswith(_OWN_RUNNING)]
            batted = (kind, pitches, [move for move in closing if move not in own])
            # A runner caught for the third out on ball four: the walk stands, and came first.
            last = self.outs + sum(move["movement"]["isOut"] for move in own) >= _OUTS_AN_INNING
            if last:
                self._row(play, *batted)
            if own:
                self._row(play, _kind(own[0]), 0, own, False)
            if not last:
                self._row(play, *batted)
        return self._fault(play)

    def _running_plays(self, play: dict, fielding: int) -> tuple[int, list[dict]]:
        """Add the rows of a play's running plays.

        Returns:
            The pitches of the play, and the runners' moves on the event that ends its plate
            appearance; none where a running play cut it short, whose row holds the pitches.
        """
        moves = defaultdict(list)
        for runner in play["runners"]:
            moves[runner["details"]["playIndex"]].append(runner)
        events = play["playEvents"]
        pitches = sum(bool(event.get("isPitch")) for event in events)
        if play["result"]["eventType"] in PLATE_KINDS:
            closing, cut_short = moves.pop(len(events) - 1, []), None
        else:
            closing, cut_short = [], max(moves, default=None)
        hands = _hands(play)
        for index, event in enumerate(events):
            self._between_pitches(event, fielding, hands)
            if index in moves:
                moved = moves[index]
                self._row(play, _kind(moved[0]), pitches * (index == cut_short), moved, False)
        return pitches, closing

    def _between_pitches(self, event: dict, fielding: int, hands: tuple[str, str]) -> None:
        """Take in what an event changes before any runner moves on it."""
        kind = event["details"].get("eventType")
        if event.get("isPitch"):
            pitcher = self.mound[fielding]
            self.box[self.teams[fielding], pitcher, self.half[0], *hands]["pitches thrown"] += 1
        elif kind == "runner_placed":
            self.on[event["player"]["id"]] = event["base"]
        elif kind == "pitching_substitution":
            self.mound[fielding] = event["player"]["id"]
        elif kind == "offensive_substitution":
            replaced = event.get("replacedPlayer", {}).get("id")
            if replaced in self.on:
                self.on[event["player"]["id"]] = self.on.pop(replaced)

    def _row(
        self, play: dict, kind: str, pitches: int, moved: list[dict], plate: bool = True
    ) -> None:
        """One play's row and its counts; the bases and the outs move on to after it."""
        inning, bottom = self.half
        batting, fielding = self.teams[int(bottom)], self.teams[int(not bottom)]
        batter, pitcher = play["matchup"]["batter"]["id"], self.mound[int(not bottom)]
        hands = _hands(play)
        before = {base: runner for runner, base in self.on.items()}
        may_steal = _may_steal(before)
        if may_steal:
            self.box[batting, may_steal[0], inning, *hands][may_steal[1]] += 1
        outs = self.outs
        went = dict.fromkeys(_TO, NOBODY)
        credited = {_STEAL: 0, _CAUGHT: 0}
        pitched = self.box[fielding, pitcher, inning, *hands]
        for trip in _trips(moved):
            # A runner the plays never put on base is a pinch runner the feed names late.
            start = self.on.pop(trip.runner, trip.origin)
            before[start] = trip.runner
            went[_TO[start]] = trip.to
            ran = self.box[batting, trip.runner, inning, *hands]
            if trip.to == OUT:
                self.outs += 1
                pitched["pitching outs"] += 1
            elif trip.to == SCORED:
                ran["runs"] += 1
                self.box[fielding, trip.charged or pitcher, inning, *hands]["runs allowed"] += 1
            else:
                self.on[trip.runner] = trip.to
            if trip.credit:
                credited[trip.credit] |= BASE_BITS[start]
                ran.update({_RUNNING[trip.credit]: 1, "steal tries": 1, "third tries": start == 2})
        rbi = play["result"].get("rbi", 0) if plate else 0
        if plate:
            batted = self.box[batting, batter, inning, *hands]
            batted.update({"plateAppearances": 1, "rbi": rbi, _BATTED.get(kind, ""): 1})
            pitched.update(
                {"batters faced": 1, _PITCHED.get(kind, ""): 1, "hits allowed": kind in HITS}
            )
        order = play["atBatIndex"] * 100 + sum(
            row[1] // 100 == play["atBatIndex"] for row in self.rows[-_MOST_ROWS_A_PLAY:]
        )
        self.rows.append(
            (
                self.game_id, order, inning, bottom, batter, pitcher, *hands, kind, plate,
                pitches, outs, before.get(1, 0), before.get(2, 0), before.get(3, 0),
                *went.values(), rbi, credited[_STEAL], credited[_CAUGHT],
            )
        )  # fmt: skip

    def _fault(self, play: dict) -> str | None:
        """Why the bases and outs after a play are not those the feed states, else None."""
        matchup, outs = play["matchup"], play["count"]["outs"]
        stated = {
            base: matchup[name]["id"]
            for base, name in ((1, "postOnFirst"), (2, "postOnSecond"), (3, "postOnThird"))
            if name in matchup
        }
        held = {base: runner for runner, base in self.on.items()}
        # The feed clears the bases on a third out.
        if self.outs != outs or (held != stated and outs < _OUTS_AN_INNING):
            return (
                f"play {play['atBatIndex']} leaves {held} on base with {self.outs} out, "
                f"where the feed states {stated} with {outs}"
            )
        return None


class _Trip(NamedTuple):
    """Where one runner went on a play, the feed's steps of it joined."""

    runner: int
    origin: int  # the base the feed says he held before it, 0 for the batter
    to: int
    credit: str | None  # ``_STEAL`` or ``_CAUGHT``
    charged: int | None  # the pitcher a run of his is charged to, where the feed names one


def _trips(moved: list[dict]) -> list[_Trip]:
    """Each runner's trip on a play: the feed gives one that passes a base a step for each."""
    trips: dict[int, _Trip] = {}
    for move in moved:
        movement, details = move["movement"], move["details"]
        if movement["end"] is None and not movement["isOut"]:
            continue
        runner = details["runner"]["id"]
        to = OUT if movement["isOut"] else _BASES[movement["end"]]
        earlier = trips.get(runner)
        trips[runner] = _Trip(
            runner,
            _BASES.get(movement["originBase"], 0),
            to,
            _credit(move, to) or (earlier and earlier.credit),
            (details.get("responsiblePitcher") or {}).get("id"),
        )
    return list(trips.values())


def _credit(move: dict, to: int) -> str | None:
    """What a step of a runner's trip goes down as: a steal, a time caught, or neither."""
    if (move["details"].get("movementReason") or "").startswith("r_" + _STEAL):
        return _STEAL
    if _kind(move).startswith((_CAUGHT, _PICKOFF)) and to == OUT:
        return _CAUGHT
    return None


def _may_steal(on: dict[int, int]) -> tuple[int, str] | None:
    """The runner who may steal with these bases held, and the chance it counts as."""
    for base, chance in _CHANCES.items():
        if base in on and base + 1 not in on:
            return on[base], chance
    return None


def _hands(play: dict) -> tuple[str, str]:
    """The side a play's batter stood on and the hand its pitcher threw with."""
    return play["matchup"]["batSide"]["code"], play["matchup"]["pitchHand"]["code"]


def _kind(move: dict) -> str:
    return move["details"]["eventType"]


def _first_pitcher(play: dict, final: int) -> int:
    """Who pitched to a side's first batter: the one a change in that plate appearance replaced."""
    for event in play["playEvents"]:
        if event["details"].get("eventType") == "pitching_substitution":
            return event.get("replacedPlayer", {}).get("id", final)
    return final


def reconcile(counted: pd.DataFrame, played: pd.DataFrame) -> str | None:
    """Why a parsed game is not fit to store, or None where it is.

    A game is fit where no stat of ``FIRM_STATS`` of any row of ``played`` is over
    ``MAX_MISS`` from the box's sum.

    Args:
        counted: The game's box (``parse``).
        played: The game's gamelog rows.
    """
    logged = played.set_index(played["playerId"].astype(int))[FIRM_STATS]
    summed = counted.groupby("player")[FIRM_STATS].sum().reindex(logged.index, fill_value=0)
    miss = (summed - logged).abs().stack()
    if miss.max() > MAX_MISS:
        player, stat = miss.idxmax()
        return (
            f"{stat} of player {player} is {summed.at[player, stat]} in the play-by-play "
            f"and {logged.at[player, stat]:.0f} in the gamelog"
        )
    return None
