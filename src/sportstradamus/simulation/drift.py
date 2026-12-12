"""Whether the simulation has drifted from the games it replayed: bias, spread and team rates.

``drift`` reads ``validate.replay``'s frames over a window of game dates, whether the
monitor's or a walk-forward's. Every statistic is a mean whose standard error resamples whole
game dates, and a window past its limit is judged again a week earlier.
"""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from sportstradamus.simulation import report
from sportstradamus.training.scorecard import _bootstrap_mean_ci_clustered

# One row a health check, ``drift``'s and ``plumbing``'s alike.
ROW = ["family", "check", "scope", "value", "limit", "z", "n", "status", "detail"]
# Days of game dates a window holds, six weeks: about ninety NFL games.
DRIFT_DAYS = 42
# A breach is a developer's where the window ending this long before breached the same way
# too: one bad week cannot carry both.
CONFIRM_LAG = pd.Timedelta(days=7)
# Every standard error resamples game dates from this seed, so a night's rows come out the
# same however often they are computed.
BOOTSTRAP_SEED = 0
# A 95 % interval is this many standard errors wide.
INTERVAL_SES = 3.92


class Limit(NamedTuple):
    """Where a check breaches, and what a breach both windows hold is (``worst``).

    A window breaches farther than ``size`` from 0, by ``z`` standard errors, over ``minimum``
    rows (games, for a game's or a team's check) of two or more game dates.
    """

    size: float
    z: float
    minimum: int
    worst: str = "developer"


LIMITS = {
    "posted bias": Limit(0.04, 3.0, 150),
    "posted 80% coverage": Limit(0.05, 3.0, 150),
    # A game's spread is set by its fitted spreads and by the form loads ``football.pregame``
    # sets by hand; this is their one watch.
    "game 80% coverage": Limit(0.08, 2.5, 60),
    # The same games' spread is judged at 80 %, so their middle half only asks for a look.
    "game 50% coverage": Limit(0.08, 2.5, 60, "watch"),
    "team rate": Limit(0.05, 3.0, 60),
}
# The middle share of the simulated games each coverage check asks a result to fall in.
POSTED_COVERAGE = 0.8
GAME_COVERAGE = {"game 80% coverage": 0.8, "game 50% coverage": 0.5}
# What each check's value says of its ``scope`` over its ``n`` rows.
DETAILS = {
    "posted bias": "The over chance less how often {n} posted {scope} lines went over: "
    "{value:+.3f}",
    "posted 80% coverage": "The share of {n} posted {scope} lines inside the simulation's "
    "middle 80%, less 80%: {value:+.3f}",
    "game 80% coverage": "The share of {n} games whose {scope} fell inside the simulation's "
    "middle 80%, less 80%: {value:+.3f}",
    "game 50% coverage": "The share of {n} games whose {scope} fell inside the simulation's "
    "middle half, less half: {value:+.3f}",
    "team rate": "The simulated {scope} over the real one, less 1, across {n} games: {value:+.1%}",
    "posted Brier less book's": "The simulation's Brier score less the books' on {n} posted "
    "{scope} lines: {value:+.4f}",
    "posted mean error": "The simulated mean less the result over {n} posted {scope} lines: "
    "{value:+.2f}",
    "own team totals less book's": "The engine's own team totals less the books' over {n} "
    "team games, in points: {value:+.2f}",
}
# The columns read of each replay frame; a frame that holds no rows may lack them.
READ_COLUMNS = {
    "games": ["game_id", "Date", "book", "own", "posted_lines"],
    "posted": [
        "game_id", "Date", "market", "Line", "Result", "Odds", "P", "EV", "SUM_CDF", "SUM_PMF",
    ],
    "lines": [
        "game_id", "Date", "market", "segment", "run", "Line", "Result", "SUM_CDF", "SUM_PMF",
    ],
    "teams": ["game_id", "Date", "side", "stat", "EV", "Result", "league"],
}  # fmt: skip
TEAM_GAME = ["game_id", "Date", "side"]


class Measure(NamedTuple):
    """A statistic over one window, its standard error, and the rows and game dates behind it."""

    value: float
    se: float
    n: int
    dates: int


def drift(frames: Mapping[str, pd.DataFrame], end: pd.Timestamp) -> pd.DataFrame:
    """Each drift check over the games of the ``DRIFT_DAYS`` of game dates ending ``end``.

    A window past its limit is a ``watch``, and the limit's ``worst`` where the window
    ending ``CONFIRM_LAG`` earlier is past it the same way. A window whose rows cannot judge
    it is ``waiting``, and a statistic with no limit is ``info``.

    Args:
        frames: ``validate.replay``'s ``games``, ``posted``, ``lines`` and ``teams`` over
            any games: the monitor's, or a walk's, which may lack ``teams`` and carry no
            stamps. A game replayed more than once is read as its newest logged replay.
        end: The window's last game date.

    Returns:
        ``ROW``, a row a check and scope.
    """
    held = newest_replays(frames)
    now, before = (_measures(held, day) for day in (end, end - CONFIRM_LAG))
    rows = [_judge(*key, measure, before.get(key)) for key, measure in now.items()]
    return pd.DataFrame(rows, columns=ROW)


def newest_replays(frames: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Each frame in ``READ_COLUMNS``, a replayed game read as its newest logged replay.

    What a replay wrote before it died, ahead of its log, counts for nothing. A walk's frames
    carry no stamp and are taken whole.
    """
    log = frames["games"].reindex(columns=["game_id", "replayed_at"])
    latest = log.groupby("game_id")["replayed_at"].max()
    held = {}
    for name, columns in READ_COLUMNS.items():
        frame = frames.get(name, pd.DataFrame())
        if "replayed_at" in frame:
            frame = frame[frame["replayed_at"] == frame["game_id"].map(latest)]
        held[name] = frame.reindex(columns=columns)
    return held


def in_window(frame: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """The rows of the ``DRIFT_DAYS`` of game dates ending ``end``."""
    day = pd.to_datetime(frame["Date"])
    return frame[(day > end - pd.Timedelta(days=DRIFT_DAYS)) & (day <= end)]


def _measures(
    held: Mapping[str, pd.DataFrame], end: pd.Timestamp
) -> dict[tuple[str, str], Measure]:
    """Every statistic over the window ending ``end``, by check and scope."""
    window = {name: in_window(frame, end) for name, frame in held.items()}
    # A league the frames hold team boxes of is judged even where this window holds none.
    leagues = held["teams"]["league"].dropna().unique()
    return (
        _posted_measures(window["posted"])
        | _game_measures(window["lines"], window["games"])
        | _team_measures(window["teams"], leagues)
    )


def _posted_measures(posted: pd.DataFrame) -> dict[tuple[str, str], Measure]:
    """Each posted market's bias and coverage over its priced lines, and what is only shown."""
    measures = {}
    for market, rows in posted[posted["P"].notna()].groupby("market"):
        dates, result = rows["Date"], rows["Result"]
        hit = np.where(np.isclose(result, rows["Line"]), 0.5, result > rows["Line"])
        error = rows["P"] - hit
        # ``Odds`` is the books' chance of the under.
        brier = error**2 - (1 - rows["Odds"] - hit) ** 2
        inside = _inside(rows, POSTED_COVERAGE) - POSTED_COVERAGE
        measures |= {
            ("posted bias", market): _measure(error, dates, len(rows)),
            ("posted 80% coverage", market): _measure(inside, dates, len(rows)),
            ("posted Brier less book's", market): _measure(
                brier, dates, int(rows["Odds"].notna().sum())
            ),
            ("posted mean error", market): _measure(rows["EV"] - result, dates, len(rows)),
        }
    return measures


def _game_measures(lines: pd.DataFrame, games: pd.DataFrame) -> dict[tuple[str, str], Measure]:
    """Total and spread coverage at the book's line, and the engine's team totals beside it."""
    quoted = lines[(lines["run"] == "book") & (lines["segment"] == "full") & lines["Line"].notna()]
    measures = {}
    for scope in ("total", "spread"):
        rows = quoted[quoted["market"] == scope]
        for check, central in GAME_COVERAGE.items():
            inside = _inside(rows, central) - central
            measures[check, scope] = _measure(inside, rows["Date"], len(rows))
    apart = games["own"] - games["book"]
    own = _measure(apart, games["Date"], int(apart.notna().sum()))
    return measures | {("own team totals less book's", ""): own}


def _team_measures(teams: pd.DataFrame, leagues: np.ndarray) -> dict[tuple[str, str], Measure]:
    """Each league's ``TEAM_RATES``: the window's simulated rate over the real one, less 1."""
    measures = {}
    for league in leagues:
        rows = teams[teams["league"] == league]
        team_games = rows.set_index(TEAM_GAME).index.unique()
        for metric, definition in report.WALKS[league].TEAM_RATES.items():
            top, bottom = (_team_sums(rows, stats, team_games) for stats in definition)
            values = _ratio_influence(top["EV"], bottom["EV"], top["Result"], bottom["Result"])
            dates = team_games.get_level_values("Date")
            measures["team rate", metric] = _measure(values, dates, rows["game_id"].nunique())
    return measures


def _team_sums(rows: pd.DataFrame, stats: tuple[str, ...], team_games: pd.Index) -> pd.DataFrame:
    """Each team game's ``EV`` and ``Result`` summed over ``stats``; 1 of each where none."""
    if not stats:
        return pd.DataFrame(1.0, index=team_games, columns=["EV", "Result"])
    summed = rows[rows["stat"].isin(stats)].groupby(TEAM_GAME)[["EV", "Result"]].sum()
    return summed.reindex(team_games)


def _ratio_influence(
    sim_top: pd.Series, sim_bottom: pd.Series, top: pd.Series, bottom: pd.Series
) -> np.ndarray:
    """Per team game, values whose mean is the simulation's ratio over the real one, less 1.

    Each ratio is of window sums. A resample moves the mean of these values as it moves that
    ratio of ratios, to first order.
    """
    parts = np.array([sim_top, sim_bottom, top, bottom], dtype=float)
    total = parts.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = total[0] * total[3] / (total[1] * total[2])
        influence = np.array([1.0, -1.0, -1.0, 1.0]) @ (parts / total[:, None])
        return ratio - 1 + ratio * parts.shape[1] * influence


def _inside(rows: pd.DataFrame, central: float) -> np.ndarray:
    """Per row, how far its result fell inside the simulation's middle ``central``.

    That is the share of its exact PIT interval, ``[SUM_CDF - SUM_PMF, SUM_CDF]``, lying
    there; for a result no simulated game gave, whether ``SUM_CDF`` does.
    """
    low = (1 - central) / 2
    high = 1 - low
    top, width = rows["SUM_CDF"].to_numpy(float), rows["SUM_PMF"].to_numpy(float)
    shared = np.clip(np.minimum(top, high) - np.maximum(top - width, low), 0.0, None)
    point = ((top >= low) & (top <= high)).astype(float)
    return np.divide(shared, width, out=point, where=width > 0)


def _measure(values, dates, n: int) -> Measure:
    """The mean of ``values`` and its standard error over resamples of whole game dates."""
    values, dates = np.asarray(values, dtype=float), np.asarray(dates)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    value, low, high = _bootstrap_mean_ci_clustered(values, dates, rng)
    return Measure(value, (high - low) / INTERVAL_SES, n, len(set(dates[np.isfinite(values)])))


def _judge(check: str, scope: str, now: Measure, before: Measure | None) -> dict:
    """A check's row: its status where it has a limit, and the sentence that says it."""
    said = DETAILS[check].format(scope=scope, n=now.n, value=now.value)
    row = {
        "family": "drift",
        "check": check,
        "scope": scope,
        "value": now.value,
        "limit": np.nan,
        "z": np.nan,
        "n": now.n,
        "status": "info",
        "detail": f"{said}.",
    }
    limit = LIMITS.get(check)
    if limit is None:
        return row if now.n else row | {"detail": "The window holds no row to show it from."}
    with np.errstate(divide="ignore", invalid="ignore"):
        row |= {"limit": limit.size, "z": np.divide(now.value, now.se)}
    way = _breach(now, limit)
    if way is None:
        wait = f"Rows so far: {now.n}, and it takes {limit.minimum} over two game dates to judge."
        return row | {"status": "waiting", "detail": wait}
    if way == 0:
        return row | {"status": "ok"}
    again = _breach(before, limit) == way
    since = ", as it was a week ago" if again else ""
    return row | {
        "status": limit.worst if again else "watch",
        "detail": f"{said}, past its limit of {limit.size}{since}.",
    }


def _breach(measure: Measure | None, limit: Limit) -> float | None:
    """-1 or 1 for a window past ``limit``, 0 for one within it, None for one too thin."""
    if measure is None or measure.n < limit.minimum or measure.dates < 2:
        return None
    if abs(measure.value) <= limit.size or abs(measure.value) < limit.z * measure.se:
        return 0
    return np.sign(measure.value)
