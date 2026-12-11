"""A made-up league that stands in for an engine in the simulation's tests.

Two games, a back or two a team, and yards that follow the team's score, so a higher book
total lifts a back's chance over his line.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.run import N_SIMS

DAY = pd.Timestamp("2026-12-06")
RUN = pd.Timestamp("2026-12-05 18:20")
HOUR = pd.Timedelta(hours=1)
EARLY = Game("NFL", "early", DAY, 2026, "AWY", "HOM")
LATE = Game("NFL", "late", DAY + pd.Timedelta(days=1), 2026, "FAR", "NEAR")
# Each game as the made-up engine names it: its teams.
EARLY_GAME, LATE_GAME = ("AWY", "HOM"), ("FAR", "NEAR")
ROSTERS = {
    "AWY": ("away back",),
    "HOM": ("home back", "home catcher"),
    "FAR": ("far back",),
    "NEAR": ("near back",),
}
STATS = ("rushing yards", "carries")
# Each book's team totals as first quoted, a day before the run.
OPENING = {"AWY": 20.0, "HOM": 24.0, "FAR": 21.0, "NEAR": 23.0}


@dataclass(frozen=True)
class Inputs:
    strength: np.ndarray
    teams: tuple[str, str]
    players: tuple[str, ...]
    sitting: tuple[str, ...]


class World:
    """The made-up league, and what was asked of it.

    Attributes:
        out: When each ruled-out player's report came, by player.
        quotes: The archive's team-total quotes.
        loads: How often the league was loaded.
        built: Each game's inputs as they were built: the game and the moment.
        full: The teams of each game simulated at the serving count, in order.
        days: Each day a league was cut at (``as_of``).
        updated: The ``Stats`` its store was updated from, in order.
    """

    TEAM_TOTAL_BAND = (5.0, 60.0)
    PREWARM_AHEAD = pd.Timedelta(days=7)
    BOARD_TEAMS = {"HM": "HOM"}

    def __init__(self):
        self.out: dict[str, pd.Timestamp] = {}
        self.quotes = pd.DataFrame(
            [
                (game.date, team, "book", OPENING[team], RUN - 24 * HOUR)
                for game in (EARLY, LATE)
                for team in (game.away, game.home)
            ],
            columns=["game_date", "entity", "book", "ev", "observed_at"],
        )
        self.loads = 0
        self.built: list[tuple[str, pd.Timestamp]] = []
        self.full: list[tuple[str, str]] = []
        self.days: list[pd.Timestamp] = []
        self.updated: list = []

    def load(self, stat_data):
        self.loads += 1
        return SimpleNamespace(rates={"book_weight": 1.0})

    def stats(self):
        return SimpleNamespace(more_games=[], gamelog="the gamelog")

    def update(self, stat_data):
        self.updated.append(stat_data)

    def games(self, stat_data):
        return [EARLY, LATE, *stat_data.more_games]

    def as_of(self, league, day):
        self.days.append(day)
        return league

    def inputs(self, league, game, at):
        self.built.append((game.game_id, at))
        teams = (game.away, game.home)
        players = tuple(player for team in teams for player in ROSTERS[team])
        sitting = tuple(sorted(player for player, since in self.out.items() if since <= at))
        return Inputs(np.zeros(2), teams, players, sitting)

    def simulate(self, inputs, n_sims, rng):
        if n_sims == N_SIMS:
            self.full.append(inputs.teams)
        score = rng.poisson(22.0 * np.exp(inputs.strength), (n_sims, 2))
        side = np.repeat([0, 1], [len(ROSTERS[team]) for team in inputs.teams])
        yards = rng.poisson(3.0 * score[:, side] + 1.0)
        box = np.stack([yards, yards // 10], axis=2)
        return GameDraws(
            league="NFL",
            teams=inputs.teams,
            players=inputs.players,
            side=side,
            stats=STATS,
            box=box,
            first_box=box // 2,
            score=score,
            first_score=score // 2,
            played=np.tile(~np.isin(inputs.players, inputs.sitting), (n_sims, 1)),
            # A Poisson score counts at a strength shift higher by exp(shift * score).
            tilt=score.astype(float),
            scoring={},
        )

    def get_team_quotes(self, league, market, dates):
        assert (league, market) == ("NFL", "Totals")
        return self.quotes[self.quotes["game_date"].isin(list(dates))]

    def quote(self, game: Game, team: str, total: float, at: pd.Timestamp) -> None:
        self.quotes.loc[len(self.quotes)] = (game.date, team, "book", total, at)
