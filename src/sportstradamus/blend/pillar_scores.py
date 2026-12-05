"""Each pillar's price read against what happened and beside the app's own: the pillar scorecard.

Three pillars price an offer: the books' consensus (``Book Prob``, mean ``Market Projection``),
the model (``Win Prob``, ``Projection``) and the game simulation (``Sim Prob``, ``Sim Mean``);
the EV fit blends them into the board's Win % (``Fit Prob``, ``Fit Mean``). ``scores`` grades
each one's chance of a side beside the app's price and its mean beside the line, and
``calibration`` sets its chances beside how often they hit. Nightly writes both for the Lab
Diagnostics page. Pure.

Offers are read as ``realized.settled_offers`` writes them, the window cut by the caller: one
row per posted side, settled Over or Under, ``Hit`` whether the side ``Bet`` names won. Each
probability is a pillar's chance of that side and each mean its mean of the stat, NaN where it
gave none; a frame from before ``Sim Mean`` and ``Fit Mean`` existed lacks them. A pillar
prices a row where its probability is present, the model on served rows only: a withheld
cell's ``Win Prob`` and ``Projection`` are the books' (``BOOK_FALLBACK_VERSION``).
"""

from collections.abc import Iterator
from itertools import product

import numpy as np
import pandas as pd

from sportstradamus.blend import live_fit
from sportstradamus.helpers import archive_market
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

# Each pillar by its columns: the chance of the side ``Bet`` names, and the mean of the stat.
PILLARS: dict[str, tuple[str, str]] = {
    "Books": ("Book Prob", "Market Projection"),
    "Model": ("Win Prob", "Projection"),
    "Simulation": ("Sim Prob", "Sim Mean"),
    "Fit": ("Fit Prob", "Fit Mean"),
}
SCORE_COLS: list[str] = [
    "league",
    "market",
    "pillar",
    "rows",
    "metric",
    "n_legs",
    "n_dates",
    "coverage",
    "score",
    "app_score",
    "estimate",
    "lo",
    "hi",
]
CALIBRATION_COLS: list[str] = ["league", "pillar", "bin_lo", "bin_hi", "n_legs", "said", "hit"]
# Ten equal bins of a pillar's chance of the side.
CAL_BIN_EDGES = np.linspace(0, 1, 11)
# Whole-game-date resamples behind each interval, as many as ``ship priced`` draws: a 90-day
# window's cells read in ~13 s at 500, ~50 s at the gates' 2,000.
N_RESAMPLES = 500
# Chances are clipped this far inside (0, 1) before the log, as the EV fit clips them before
# its logit: a sure price that missed costs a finite loss.
_PROB_EPS = 1e-3


def _priced(settled: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each pillar's priced rows: those holding its probability, served ones alone for the model."""
    priced = {pillar: settled[prob].notna().to_numpy() for pillar, (prob, _) in PILLARS.items()}
    # A withheld cell serves the books' consensus as its model.
    priced["Model"] &= settled["Model Version"].ne(BOOK_FALLBACK_VERSION).to_numpy()
    return priced


def _log_loss(prob: np.ndarray, hit: np.ndarray) -> np.ndarray:
    chance = np.clip(prob, _PROB_EPS, 1 - _PROB_EPS)
    return -np.log(np.where(hit, chance, 1 - chance))


def _legs(
    settled: pd.DataFrame, keys: pd.DataFrame
) -> Iterator[tuple[str, str, str, pd.DataFrame]]:
    """Each pillar's rows of each kind under each metric, with the numbers ``scores`` averages.

    Yields ``(pillar, rows, metric, legs)``, ``legs`` holding the rows' ``keys``, game
    ``date``, ``score``, ``app_score`` and ``estimate``.
    """
    priced = _priced(settled)
    common = np.logical_and.reduce(list(priced.values()))
    means = settled.reindex(columns=[mean for _, mean in PILLARS.values()])
    hit = settled["Hit"].to_numpy(float)
    actual = settled["Actual"].to_numpy(float)
    line_error = np.abs(settled["Line"].to_numpy(float) - actual)
    # With no fitted stratum the fit's price is the app's fair price of the side.
    app = live_fit.score(settled, pd.DataFrame(columns=live_fit.FIT_COLS))["Fit Prob"].to_numpy()
    app_brier, app_loss = (app - hit) ** 2, _log_loss(app, hit)
    dates = pd.to_datetime(settled["Date"]).to_numpy()
    for pillar, (prob_column, mean_column) in PILLARS.items():
        prob = settled[prob_column].to_numpy(float)
        mean = means[mean_column].to_numpy(float)
        brier, loss = (prob - hit) ** 2, _log_loss(prob, hit)
        metrics = {
            "brier": (brier, app_brier, app_brier - brier),
            "log_loss": (loss, app_loss, app_loss - loss),
            "bias": (prob, app, prob - hit),
            "mean_error": (np.abs(mean - actual), line_error, mean - actual),
        }
        kinds = {"priced": priced[pillar], "common": common}
        for (rows, mask), (metric, values) in product(kinds.items(), metrics.items()):
            # The app has no price on a row scored before the payouts were recorded.
            use = mask & np.isfinite(values).all(axis=0)
            score, app_score, estimate = (value[use] for value in values)
            yield (
                pillar,
                rows,
                metric,
                keys[use].assign(
                    date=dates[use], score=score, app_score=app_score, estimate=estimate
                ),
            )


def scores(settled: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Each pillar's accuracy beside the app's price, per league, and its mean's per market.

    A pillar is read on its ``priced`` rows and on the ``common`` rows, those every pillar
    prices. The app's price is ``live_fit.score`` with no fitted stratum: the app's fair price
    of the side. The probability metrics read the rows the app priced too, the mean error those
    holding the pillar's mean and ``Actual``:

    - ``brier``, ``log_loss`` (nats, chances clipped ``_PROB_EPS`` inside (0, 1)): ``score`` is
      the pillar's mean loss and ``app_score`` the app's; ``estimate`` is the mean of the
      app's loss less the pillar's, positive when the pillar is the better price.
    - ``bias``: ``score`` is the pillar's mean chance and ``app_score`` the app's; ``estimate``
      is the mean of chance less hit, positive when the pillar reads high.
    - ``mean_error``: ``score`` is the mean absolute error of the pillar's mean against
      ``Actual`` and ``app_score`` the line's; ``estimate`` is the mean error, positive when
      the pillar's mean runs high.

    Args:
        settled: The settled offers, as the module reads them.
        rng: Seeded generator behind the bounds.

    Returns:
        ``SCORE_COLS``: a row per league (and ``all``, every league pooled), pillar, rows and
        metric with a leg to read. ``market`` is ``all``, and a league's mean error is read per
        market too: its archive market (``archive_market``), which joins the two platforms'
        labels of one. ``n_legs`` rows over ``n_dates`` game dates, ``coverage`` their share of
        the league's settled rows (the market's, for a market's cell); ``lo`` / ``hi`` are
        95 % bounds on ``estimate`` from ``N_RESAMPLES`` resamples of whole game dates.
    """
    # Imported here: the training package loads torch, which pricing an offer never needs.
    from sportstradamus.training.scorecard import _bootstrap_mean_ci_clustered

    keys = pd.DataFrame(
        {
            "league": settled["League"].to_numpy(),
            "market": list(map(archive_market, settled["League"], settled["Market"])),
        }
    )
    totals = pd.concat(
        [keys, keys.assign(market="all"), keys.assign(league="all", market="all")]
    ).value_counts()
    cells = []
    for pillar, rows, metric, legs in _legs(settled, keys):
        # A mean's error is in its market's units, so it alone is read per market; a market
        # belongs to its league, so every league pooled reads the markets pooled.
        pooled = pd.concat(
            [
                *([legs] if metric == "mean_error" else []),
                legs.assign(market="all"),
                legs.assign(league="all", market="all"),
            ]
        )
        for (league, market), part in pooled.groupby(["league", "market"]):
            estimate, lo, hi = _bootstrap_mean_ci_clustered(
                part["estimate"].to_numpy(), part["date"].to_numpy(), rng, n_boot=N_RESAMPLES
            )
            cells.append(
                (
                    league,
                    market,
                    pillar,
                    rows,
                    metric,
                    len(part),
                    part["date"].nunique(),
                    len(part) / totals[league, market],
                    part["score"].mean(),
                    part["app_score"].mean(),
                    estimate,
                    lo,
                    hi,
                )
            )
    return pd.DataFrame(cells, columns=SCORE_COLS)


def calibration(settled: pd.DataFrame) -> pd.DataFrame:
    """Each pillar's chances binned beside how often the sides they named hit.

    Args:
        settled: The settled offers, as the module reads them.

    Returns:
        ``CALIBRATION_COLS``: per league (and ``all``, every league pooled), pillar and bin of
        ``CAL_BIN_EDGES`` holding a priced row, from ``bin_lo`` up to ``bin_hi`` (the top bin
        holds a chance of 1): ``said`` is the mean chance of its ``n_legs`` and ``hit`` their
        hit rate.
    """
    priced = _priced(settled)
    league = settled["League"].to_numpy()
    hit = settled["Hit"].to_numpy(float)
    legs = pd.concat(
        [
            pd.DataFrame(
                {
                    "league": league,
                    "pillar": pillar,
                    "said": settled[prob].to_numpy(float),
                    "hit": hit,
                }
            )[priced[pillar]]
            for pillar, (prob, _) in PILLARS.items()
        ]
    )
    pooled = pd.concat([legs, legs.assign(league="all")])
    # The inner edges alone, so a chance of 0 or 1 falls in an end bin.
    bins = np.digitize(pooled["said"], CAL_BIN_EDGES[1:-1])
    return (
        pooled.assign(bin_lo=CAL_BIN_EDGES[bins], bin_hi=CAL_BIN_EDGES[bins + 1])
        .groupby(["league", "pillar", "bin_lo", "bin_hi"], as_index=False)
        .agg(n_legs=("said", "size"), said=("said", "mean"), hit=("hit", "mean"))
    )
