"""The level the league itself plays at: how fast its shots, blocks, hits and penalties come.

It drifts. From 2022-23 to 2026-27 shots a game fell an eighth while the share that scored
rose as much, and a rate read off four seasons would run that far behind. So each kind has a
level, the league's rate over its last games beside its rate over all of them, and a playoff
game one more scale. A player's and a team's tries count at the level of the day they were
taken, which leaves his rate beside the league's free of when he played; the day's level is
put back when a game is simulated.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from sportstradamus.simulation.hockey.history import History

# Each kind's events and tries among ``History.teams``.
LEVELS = {
    "shot": ("shots", "shot chances"),
    "finish": ("net goals", "chances"),
    "block": ("blocked", "minutes"),
    "hit": ("hits", "minutes"),
    "penalty": ("power plays", "games"),
}
# Half-lives tried, in the league's games: two nights to half a season.
HALF_LIVES = (12.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0)
# Games at the league's whole rate the first days of the record are read beside.
_FIRST_GAMES = 10.0


def fit_levels(teams: pd.DataFrame, since: pd.Timestamp, playoff: dict[str, float]) -> dict:
    """How long the league's games tell of its level, off how well they foretold the next day's.

    Args:
        teams: ``History.teams``.
        since: The first game date foretold.
        playoff: By ``LEVELS`` name, a playoff game's scale on it.

    Returns:
        ``half_life`` and ``rate`` (the league's over all of ``teams``) by ``LEVELS`` name,
        and ``playoff``.
    """
    level = {
        "rate": {name: teams[events].sum() / _tries(teams, name, playoff).sum()
                 for name, (events, _) in LEVELS.items()},
        "playoff": playoff,
    }  # fmt: skip
    days, counts = _days(teams, level)
    scored = days >= since
    errors = {}
    for half_life in HALF_LIVES:
        told = _levels(counts, dict.fromkeys(LEVELS, half_life))[:-1]
        expected = told * counts[..., 1]
        missed = (counts[..., 0] - expected) ** 2 / counts[..., 1]
        errors[half_life] = missed[scored].sum(axis=0)
    best = np.argmin(list(errors.values()), axis=0)
    return level | {
        "half_life": {name: HALF_LIVES[at] for name, at in zip(LEVELS, best, strict=True)}
    }


def leveled(history: History, level: dict) -> History:
    """``history`` with its ``levels``, and every try counted at the level of its day.

    Args:
        history: ``history.load_history``'s.
        level: ``fit_levels``'s.
    """
    days, counts = _days(history.teams, level)
    # The last row is the level after every game stored.
    levels = pd.DataFrame(
        _levels(counts, level["half_life"]),
        index=pd.DatetimeIndex([*days, pd.Timestamp.max]),
        columns=[*LEVELS],
    )

    def at(rows: pd.DataFrame, name: str) -> np.ndarray:
        scale = levels[name].reindex(rows["game_date"]).to_numpy()
        return scale * np.where(rows["playoff"], level["playoff"][name], 1.0)

    players, teams, goalies = history.players, history.teams, history.goalies
    by_minute = {f"{name} minutes": name for name in ("shot", "block", "hit")}
    return replace(
        history,
        levels=levels,
        players=players.assign(
            **{tries: players["minutes"] * at(players, name) for tries, name in by_minute.items()},
            **{"goal chances": players["chances"] * at(players, "finish")},
        ),
        teams=teams.assign(
            **{tries: teams["minutes"] * at(teams, name) for tries, name in by_minute.items()},
            **{
                "shots due": teams["shot chances allowed"] * at(teams, "shot"),
                "pp due": teams["pp seconds"] * at(teams, "shot"),
                "power plays due": at(teams, "penalty"),
            },
        ),
        goalies=goalies.assign(**{"goals due": goalies["chances"] * at(goalies, "finish")}),
    )


def level_on(history: History, level: dict, day: pd.Timestamp, playoff: bool) -> dict[str, float]:
    """By ``LEVELS`` name, the level of a game on ``day``, off the games before it alone."""
    levels = history.levels
    of_day = levels.iloc[levels.index.searchsorted(day)]
    return {
        name: float(of_day[name]) * (level["playoff"][name] if playoff else 1.0) for name in LEVELS
    }


def _tries(teams: pd.DataFrame, name: str, playoff: dict[str, float]) -> pd.Series:
    """Each row's tries, a playoff game's at its scale."""
    return teams[LEVELS[name][1]] * np.where(teams["playoff"], playoff[name], 1.0)


def _days(teams: pd.DataFrame, level: dict) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The game days, and (days, ``LEVELS``, 2) the events of each and those the league's rate
    led to expect; the games of each day are the third axis's last.
    """
    frame = pd.DataFrame({"game_date": teams["game_date"], "games": teams["games"] / 2})
    for name, (events, _) in LEVELS.items():
        frame[name] = teams[events]
        frame[f"expected {name}"] = _tries(teams, name, level["playoff"]) * level["rate"][name]
    days = frame.groupby("game_date").sum()
    counts = [days[[name, f"expected {name}", "games"]].to_numpy() for name in LEVELS]
    return days.index, np.stack(counts, axis=1)


def _levels(counts: np.ndarray, half_life: dict[str, float]) -> np.ndarray:
    """(days + 1, ``LEVELS``) events beside expected over the games before each day, decayed."""
    games = counts[:, 0, 2]
    memory = np.array([half_life[name] for name in LEVELS])
    typical = counts[..., 1].sum(axis=0) / games.sum()
    seen = expected = typical * _FIRST_GAMES
    levels = np.empty((len(counts) + 1, len(LEVELS)))
    for at, day in enumerate(counts):
        levels[at] = seen / expected
        kept = 0.5 ** (games[at] / memory)
        seen, expected = seen * kept + day[:, 0], expected * kept + day[:, 1]
    levels[-1] = seen / expected
    return levels
