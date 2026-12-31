"""A made-up MLB league's two seasons, played out as the stats API's play-by-play gives a game.

For the tests of the history, the fits, the engine and the walk: two teams of nine batters, a
substitute, two starting pitchers and a reliever a side. EAS's first starter bats ninth in
the games he starts, as a two-way player does.
"""

from functools import cache

import numpy as np
import pandas as pd

from sportstradamus.simulation.baseball import pbp
from tests.golden.baseball_world import COUNTS, PITCH, action, move, play

SEASON_TEAMS = ("EAS", "WES")
# Games of the two seasons, 2025 then 2026; the last of the first is a postseason one.
SEASON_GAMES = (16, 8)
LINEUP = 9
# A side's slots past its nine batters: its substitute, its starting pitchers, its reliever.
SUB, STARTERS, RELIEVER = 9, (10, 11), 12
# WES's third batter, who homers this many times as often as anybody, and its first starter,
# who strikes out as many more.
STAR, STAR_HOMERS = 2, 3.0
ACE, ACE_STRIKEOUTS = STARTERS[0], 1.4
TWO_WAY = ("EAS", STARTERS[0])
# The share of plate appearances that end each way; the rest are outs in play.
_ENDS = {
    "strikeout": 0.22, "walk": 0.09, "single": 0.14, "double": 0.045, "triple": 0.005,
    "home_run": 0.03,
}  # fmt: skip
_REACH = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
# The fewest pitches of a plate appearance by how it ends, and how many more it may take.
_PITCHES = {"strikeout": (3, 4), "walk": (4, 3)}
_IN_PLAY = (1, 5)
_OUTS = 3
_BASE = {1: "1B", 2: "2B", 3: "3B", pbp.SCORED: "score"}
# How often a runner with the next base open tries it and is safe, a pitch gets away with
# anybody on, a ground ball with a runner on first doubles him up, a fly ball scores a runner
# from third, a runner takes a base more than a hit gives, and the ninth batter is hit for
# from the seventh inning on.
_STEALS, _SAFE, _WILD, _DOUBLED_UP, _TAGS, _EXTRA_BASE, _HIT_FOR = (
    0.1,
    0.7,
    0.03,
    0.15,
    0.3,
    0.4,
    0.3,
)
_FIRST_SUB_INNING = 7
# A starter is taken out before the batter he would open his count of these to.
_LEASH = (80, 100)
# The fewest outs of a winning side's starter that make the win his.
_WIN_OUTS = 15
# A season two of whose games go to extra innings with a runner placed on second.
_SEED = 4


def player_id(team: str, slot: int) -> int:
    return 100 * (SEASON_TEAMS.index(team) + 1) + slot


def player_name(team: str, slot: int) -> str:
    return f"{team} {'P' if slot >= STARTERS[0] else 'B'}{slot}"


def game_number(number: int) -> int:
    return 700000 + number


def game_date(number: int) -> pd.Timestamp:
    """Every day of April 2025, then of April 2026 for the second season."""
    first = SEASON_GAMES[0]
    if number < first:
        return pd.Timestamp("2025-04-01") + pd.Timedelta(days=number)
    return pd.Timestamp("2026-04-01") + pd.Timedelta(days=number - first)


def sides(number: int) -> tuple[str, str]:
    """A game's away team and its home team: WES hosts two games of three."""
    return SEASON_TEAMS[::-1] if number % 3 == 1 else SEASON_TEAMS


def starter(team: str, number: int) -> int:
    """The slot of a team's starting pitcher in a game: each takes his turn."""
    turn = number if team == SEASON_TEAMS[0] else number // 2
    return STARTERS[turn % 2]


@cache
def season(seed: int = _SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The league's games, played once a process: a caller changes a copy.

    Returns:
        The play-by-play store's ``events``, ``box`` and ``games``, and the gamelog. The
        gamelog holds no reliever, as MLB's does not.
    """
    rng = np.random.default_rng(seed)
    parsed, log = [], []
    for number in range(sum(SEASON_GAMES)):
        game = _Game(rng, number)
        frames = pbp.parse(str(game_number(number)), game.played(), *game.teams)
        assert not isinstance(frames, str), frames
        parsed.append(frames)
        log.append(_logged(number, game, frames[2]))
    events, games, box = (pd.concat(each, ignore_index=True) for each in zip(*parsed, strict=True))
    return events, box, games, pd.concat(log, ignore_index=True)


def _logged(number: int, game: "_Game", counted: pd.DataFrame) -> pd.DataFrame:
    """A game's gamelog rows, off its parsed box."""
    rows = counted.groupby(["team", "player"], as_index=False)[list(COUNTS)].sum()
    rows = rows[rows["player"] % 100 != RELIEVER]
    slot, home = rows["player"] % 100, rows["team"] == game.teams[1]
    won = home == (game.score[1] > game.score[0])
    win = (slot >= STARTERS[0]) & won & (rows["pitching outs"] >= _WIN_OUTS)
    starting = rows["player"].isin(game.began)
    return rows.rename(columns={"player": "playerId"}).assign(
        gameId=game_number(number),
        gameDate=f"{game_date(number):%Y-%m-%d}",
        playerName=[player_name(team, at) for team, at in zip(rows["team"], slot, strict=True)],
        opponent=np.where(home, *game.teams),
        home=home,
        battingOrder=[
            LINEUP if at == SUB else game.began.index(player) % LINEUP + 1 if began else 0
            for player, at, began in zip(rows["player"], slot, starting, strict=True)
        ],
        **{
            "game type": "D" if game.playoff else "R",
            "starting batter": starting,
            "pitcher win": win.astype(int),
            # Every run of the made-up league is earned.
            "pitcher fantasy points parlay": 6 * win
            + 3 * rows["pitcher strikeouts"]
            + rows["pitching outs"]
            - 3 * rows["runs allowed"],
        },
    )


class _Game:
    """One game as it is played: the sides' orders and pitchers, the score, and the plays so far."""

    def __init__(self, rng: np.random.Generator, number: int):
        self.rng, self.teams = rng, sides(number)
        self.playoff = number == SEASON_GAMES[0] - 1
        self.first_pitch = game_date(number) + pd.Timedelta(hours=23)
        self.orders = [[player_id(team, slot) for slot in range(LINEUP)] for team in self.teams]
        self.mound = [player_id(team, starter(team, number)) for team in self.teams]
        two_way = player_id(*TWO_WAY)
        if two_way in self.mound:
            self.orders[self.teams.index(TWO_WAY[0])][-1] = two_way
        self.began = [*self.orders[0], *self.orders[1]]
        self.thrown, self.leash = [0, 0], rng.integers(*_LEASH, 2)
        self.up, self.score = [0, 0], [0, 0]
        self.plays: list[dict] = []
        # The half inning being played: who bats, the outs, the runner on each base and the
        # pitcher who put him there; then the play being written.
        self.batting, self.outs = 0, 0
        self.on: dict[int, int] = {}
        self.owner: dict[int, int] = {}
        self.events: list[dict] = []
        self.runners: list[dict] = []

    def played(self) -> dict:
        """The game's ``playByPlay``: nine innings, and more while the sides are level."""
        inning = 1
        while inning <= LINEUP or self.score[0] == self.score[1]:
            for batting in range(2):
                if not self._over(inning, batting):
                    self._half(inning, batting)
            inning += 1
        return {"allPlays": self.plays}

    def _over(self, inning: int, batting: int) -> bool:
        """Whether the home side, ahead, has no need of its turn in the ninth or later."""
        return bool(batting) and inning >= LINEUP and self.score[1] > self.score[0]

    def _half(self, inning: int, batting: int) -> None:
        self.batting, self.outs, self.on, self.owner = batting, 0, {}, {}
        opening = []
        if inning > LINEUP and not self.playoff:
            placed = self.orders[batting][(self.up[batting] - 1) % LINEUP]
            self.on[2] = placed
            opening.append(action("runner_placed", placed, base=2))
        while self.outs < _OUTS and not self._over(inning, batting):
            self._play(inning, opening)
            opening = []

    def _play(self, inning: int, opening: list[dict]) -> None:
        """One plate appearance, or the running play that ends the half inning before it does."""
        rng, batting, fielding = self.rng, self.batting, 1 - self.batting
        slot = self.up[batting]
        if inning >= _FIRST_SUB_INNING and slot == LINEUP - 1 and rng.random() < _HIT_FOR:
            self.orders[batting][slot] = player_id(self.teams[batting], SUB)
        batter = self.orders[batting][slot]
        self.events, self.runners = opening, []
        started = self.mound[fielding] % 100 != RELIEVER
        if started and self.thrown[fielding] >= self.leash[fielding]:
            reliever = player_id(self.teams[fielding], RELIEVER)
            replaced = {"id": self.mound[fielding]}
            self.events.append(action("pitching_substitution", reliever, replacedPlayer=replaced))
            self.mound[fielding] = reliever
        pitcher = self.mound[fielding]
        kind = self._between_pitches()
        rbi = 0
        # A third out on the bases, or a run home on a wild pitch, may end the game first.
        if self.outs < _OUTS and not self._over(inning, batting):
            kind = self._end(batter, pitcher)
            least, more = _PITCHES.get(kind, _IN_PLAY)
            self.events += [PITCH] * int(least + rng.integers(more))
            runs = self.score[batting]
            kind = self._plate(kind, batter, pitcher)
            rbi = self.score[batting] - runs
            self.up[batting] = (slot + 1) % LINEUP
        self.thrown[fielding] += sum(event is PITCH for event in self.events)
        stands = "L" if batter % 3 == 0 else "R"
        throws = "L" if pitcher % 100 == STARTERS[1] else "R"
        if batter % 100 == 4:
            stands = "R" if throws == "L" else "L"
        self.plays.append(
            play(
                len(self.plays), not batting, batter, pitcher, kind, self.events, self.runners,
                self.outs, tuple(self.score), tuple(self.on.get(base) for base in (1, 2, 3)),
                rbi, inning, (stands, throws), self.first_pitch,
            )
        )  # fmt: skip

    def _end(self, batter: int, pitcher: int) -> str:
        """How the plate appearance ends, drawn."""
        chance = dict(_ENDS)
        if batter == player_id("WES", STAR):
            chance["home_run"] *= STAR_HOMERS
        if pitcher == player_id("WES", ACE):
            chance["strikeout"] *= ACE_STRIKEOUTS
        kinds = [*chance, "field_out"]
        return str(self.rng.choice(kinds, p=[*chance.values(), 1 - sum(chance.values())]))

    def _between_pitches(self) -> str | None:
        """A steal, a time caught or a wild pitch after a first pitch, where one comes."""
        draw, on = self.rng.random(), self.on
        # The runner who may steal: the one on first with second open, else the one on second.
        base = next((base for base in (1, 2) if base in on and base + 1 not in on), None)
        if base and draw < _STEALS:
            safe = self.rng.random() < _SAFE
            kind = f"{'stolen_base' if safe else 'caught_stealing'}_{base + 1}b"
            self.events += [PITCH, action(kind, on[base])]
            self._go(on[base], base, base + 1 if safe else pbp.OUT, kind, f"r_{kind}")
            return kind
        if on and draw > 1 - _WILD:
            self.events += [PITCH, action("wild_pitch", self.mound[1 - self.batting])]
            for base in sorted(on, reverse=True):
                self._go(on[base], base, base + 1, "wild_pitch", "r_adv_play")
            return "wild_pitch"
        return None

    def _plate(self, kind: str, batter: int, pitcher: int) -> str:
        """Move everybody on a plate appearance's end; the feed's name of how it ended."""
        rng, on = self.rng, self.on
        self.owner[batter] = pitcher
        if kind == "walk":
            forced = [
                base for base in (3, 2, 1) if all(under in on for under in range(1, base + 1))
            ]
            for base in forced:
                self._go(on[base], base, base + 1, kind)
            self._go(batter, 0, 1, kind)
        elif kind in _REACH:
            ahead = pbp.SCORED
            for base in sorted(on, reverse=True):
                to = min(base + _REACH[kind] + (rng.random() < _EXTRA_BASE), pbp.SCORED)
                # Nobody passes the runner ahead of him.
                ahead = to if ahead == pbp.SCORED else min(to, ahead - 1)
                self._go(on[base], base, ahead, kind, "r_adv_play")
            self._go(batter, 0, _REACH[kind], kind)
        elif kind == "field_out" and self.outs < 2 and 1 in on and rng.random() < _DOUBLED_UP:
            kind = "grounded_into_double_play"
            self._go(batter, 0, pbp.OUT, kind)
            self._go(on[1], 1, pbp.OUT, kind, "r_force_out")
        elif kind == "field_out" and self.outs < 2 and 3 in on and rng.random() < _TAGS:
            kind = "sac_fly"
            self._go(on[3], 3, pbp.SCORED, kind, "r_adv_play")
            self._go(batter, 0, pbp.OUT, kind)
        else:
            self._go(batter, 0, pbp.OUT, kind)
        return kind

    def _go(self, runner: int, start: int, to: int, kind: str, reason: str | None = None) -> None:
        """Move one runner on the event the play has reached: off ``start``, 0 for the batter."""
        self.on.pop(start, None)
        if to == pbp.OUT:
            self.outs += 1
        elif to == pbp.SCORED:
            self.score[self.batting] += 1
        else:
            self.on[to] = runner
        self.runners.append(
            move(
                runner, _BASE.get(start), _BASE.get(to), len(self.events) - 1, kind, reason,
                out=to == pbp.OUT, charged=self.owner.get(runner) if to == pbp.SCORED else None,
            )
        )  # fmt: skip
