"""EV's win chance: the app's price and the pillars', fitted on settled posted picks.

A penalized logistic fit per league, app, class of sportsbook coverage and market level gives
the chance an offer's Over hits: the app's fair price, moved by the books', the model's and the
simulation's disagreement with it. Each pick kind has its own slope on the app's price, held
to the kind's mean over the app's strata; an app's kinds share the weights on the pillars,
none of them below zero; and a registered model change earns its own model weight from its
date. A lone side, the only one the app posts, is priced from its payout
less the overround the app books on the two-sided offers beside it, and fitted apart: one
priced over even apart from one priced under it, an alternate rung's long shot, which hits
less often than its price says. The fit
has no level (intercept) of its own, so an offer leans only as far as its sources do
(docs/handoffs/profit-engine.md 5.1; the estimator and its evidence are
docs/archive/researcher_ev_fit.md and researcher_ev_fit_revision.md). ``fit`` estimates the
table, ``score`` prices offers with it on the side the model took, and ``walk_forward`` prices
each game date from earlier dates only. ``strata`` pairs each fitted stratum with the offers in
it, for ``score`` and for the fit's distribution (``fit_curve``). ``fit_gain`` and ``ev_bands``
read priced offers against their outcomes, for the fit's acceptance tests and kill lines. ``picks``
ranks priced offers by ``EV`` to flag the board's picks (docs/handoffs/profit-engine.md 5.3). Pure.

Offers are read under history's column names: ``League``, ``Platform``, ``Market Level``,
``Payout Over`` and ``Payout Under`` (full decimal payouts, 0 on a side the app did not post),
``Bet``, ``Win Prob``, ``Book Prob`` and ``Sim Prob`` (each of the side ``Bet`` names),
``Model Version`` and ``Book Class`` (the last two as ``book_stamp`` writes them).
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus import clv
from sportstradamus.blend.game_validation import (
    game_replay_starts,
    pregame_game_forecasts,
    validated_game_prices,
)
from sportstradamus.helpers.bootstrap import bootstrap_mean_ci_clustered
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION, HISTORY_RETENTION_DAYS
from sportstradamus.simulation import LEAGUES as SIMULATED_LEAGUES

# The fit's coefficients, each zero at the no-evidence point, where the fitted chance is the
# app's own fair price: the excess slope on the app's fair logit, and the weights on the
# books', the model's and the simulation's disagreement with the app. A withheld cell serves
# the book consensus as its model, so its rows carry their own weight (w_fb). A stored
# table's ``cov`` follows this order, so a new term goes last.
TERMS: tuple[str, ...] = ("a1", "w_book", "w_model", "w_fb", "w_sim")
# The pillars beside the model, each by the column holding its chance of the side ``Bet``
# names. A pillar's regressor is zero on an offer it did not price, so its weight moves only
# the offers it did. A new pillar is an entry here and a term in TERMS.
PILLAR_PROBS: dict[str, str] = {"w_book": "Book Prob", "w_sim": "Sim Prob"}
# A pick kind's own term; an app's kinds share the weights after it.
_KIND_TERMS: tuple[str, ...] = TERMS[:1]
# Settled legs the prior on each pillar's weight is worth, and on a slope fitted in one stratum
# alone. It pulls the fit to the no-evidence point; walk-forward, 4,000 scored best of 250 to
# 16,000 and unpenalized lost to the app's price.
PRIOR_LEGS = 4000
# The first pass of a slope's prior (``_slope_priors``) reads what each stratum's own legs say:
# one leg's worth of prior keeps a kind of a few legs finite.
_LOOSE_PRIOR_LEGS = 1.0
# Strata whose slopes agree within their errors show no spread and pool whole; the floor keeps
# that prior's precision finite.
_MIN_SLOPE_SPREAD = 1e-8
# Settled legs a league, app, class and market level needs, over the app's pick kinds, before
# its fit is used.
MIN_FIT_LEGS = 400
# The trailing game dates a fit reads.
FIT_WINDOW_DAYS = HISTORY_RETENTION_DAYS
# Count only league weeks with settled offers so an offseason never consumes recent form.
RECENT_ACTIVE_WEEKS = 2
RECENT_WEIGHT = 2.0
# The prior on a registered change's model weight is worth this share of the fit's served legs
# over their last CHANGE_RATE_DAYS: an eighth of four weeks, 3.5 days of legs. A true step in the
# model's weight then shows k / (k + 3.5) of itself k days in: two thirds at one week, four
# fifths at two, nine tenths at four (docs/archive/researcher_ev_fit_revision.md 1).
CHANGE_PRIOR_SHARE = 1 / 8
CHANGE_RATE_DAYS = 28
# One-sided 95 %: the bound the play ``ev_edge`` reads.
LOWER_BOUND_Z = 1.645
# Earlier game dates a walk-forward needs before it scores one.
MIN_TRAIN_DATES = 14
# The EV bands of the research brief's honesty test (docs/archive/researcher_ev_fit.md, AT3).
EV_BAND_EDGES: tuple[float, ...] = (0.0, 0.9, 0.94, 0.97, 1.0, np.inf)
# The most players a slate's board calls picks, per pick kind; a slate of fewer teams has one
# place a team. Walk-forward, those picks returned -3.5 % a leg where the board's 5 %-edge rule
# returned -8.4 %, and three places a game -7.5 % (docs/handoffs/profit-engine.md 5.3).
PICKS_PER_SLATE = 10

FIT_COLS: list[str] = [
    "league",
    "kind",
    "book_class",
    "level",
    "n_legs",
    "n_dates",
    "first_date",
    "last_date",
    "prior_legs",
    *TERMS,
    *(f"se_{term}" for term in TERMS),
    "w_model_change",
    "se_w_model_change",
    "cov",
    "game_validated",
    "overround",
]
# What ``score`` prices an offer with, each for the side ``Bet`` names.
SCORE_COLS: list[str] = ["Fit Prob", "Fit Prob Low", "EV"]
GAIN_COLS: list[str] = ["league", "kind", "n_legs", "n_dates", "gain", "gain_lo", "gain_hi"]
BAND_COLS: list[str] = ["band", "n_legs", "says", "paid", "paid_lo", "paid_hi"]

_GROUP = ["League", "Platform", "Sides", "Book Class", "Market Level"]
_SLATE = ["League", "Date", "Platform"]
# Probabilities are clipped this far inside (0, 1) before the logit, and before the log in the
# pillar scorecard's log loss (``pillar_scores``).
PROB_EPS = 1e-3
# Floor on a regressor's mean square, so a near-constant column keeps a finite prior.
_MIN_MEAN_SQUARE = 1e-6
_NEWTON_MAX_ITER = 60
_NEWTON_TOL = 1e-8


def _logit(prob) -> np.ndarray:
    return logit(np.clip(np.asarray(prob, dtype=float), PROB_EPS, 1 - PROB_EPS))


def pick_kind(offers: pd.DataFrame) -> np.ndarray:
    """Each offer's pick kind, the payout structure its picks compete in.

    Off Underdog it is the platform's name in lower case; on Underdog ``underdog_even`` when
    both sides pay the same and ``underdog_modified`` when they do not, a lone side among them.
    """
    platform = offers["Platform"].to_numpy(str)
    # Even when both sides pay the same: the fair price is one half on every such offer.
    window = offers.reindex(columns=["Game Window"])["Game Window"]
    return np.select(
        [
            window.notna(),
            platform != "Underdog",
            np.isclose(offers["Payout Over"], offers["Payout Under"]),
        ],
        [np.char.add(np.char.lower(platform), "_game"), np.char.lower(platform), "underdog_even"],
        "underdog_modified",
    )


def long_lone(offers: pd.DataFrame) -> np.ndarray:
    """Which offers post one side alone and price it under even: an alternate rung's long shot."""
    payouts = offers[["Payout Over", "Payout Under"]].to_numpy(float)
    implied = 1 / np.where(payouts > 0, payouts, np.nan)
    return (np.isnan(implied).sum(axis=1) == 1) & (np.fmax(implied[:, 0], implied[:, 1]) < 0.5)


def _two_sided_overround(offers: pd.DataFrame) -> pd.Series:
    """The cut in each offer's two payouts, NaN on a lone side and on an Underdog even pick.

    An app's lone sides are priced off this cut, and Underdog's are modified payouts.
    """
    payouts = offers[["Payout Over", "Payout Under"]]
    implied = (1 / payouts.where(payouts > 0)).sum(axis=1, skipna=False)
    return (implied - 1).mask(pick_kind(offers) == "underdog_even")


def _terms(offers: pd.DataFrame, app_overround: pd.Series | None = None) -> pd.DataFrame:
    """Each offer's stratum, the app's fair logit of its Over (``x0``) and the fit's regressors.

    Two posted sides share the app's cut in proportion. A lone side, the other one unposted,
    has an overround taken off its implied chance: the mean its app books on the two-sided
    offers of its league in ``offers`` (Underdog's on its modified payouts, the kind its lone
    sides are), or the app's in ``app_overround``, by its name in lower case, where ``offers``
    holds none. So a fit reads the overround of its window and a scoring run that of its own
    board. Lone offers are kinds
    of their own, each fitted apart from the app's two-sided ones: ``<app>_lone`` where the
    posted side is priced at even or over, ``<app>_lone_long`` where it is priced under. With
    neither side posted ``x0`` and the slope are NaN. A regressor an offer does not carry is
    zero: a pillar's where it gave the offer no price (a book without a quote at the line, a
    game not simulated, no model), the withheld weight on a served row and the model weight on
    a withheld one.
    """
    implied_over = 1 / offers["Payout Over"].where(offers["Payout Over"] > 0).to_numpy(float)
    implied_under = 1 / offers["Payout Under"].where(offers["Payout Under"] > 0).to_numpy(float)
    window = offers.reindex(columns=["Game Window"])["Game Window"]
    is_game = window.notna().to_numpy()
    lone = (np.isnan(implied_over) != np.isnan(implied_under)) & ~is_game
    kind = pick_kind(offers)
    platform = offers["Platform"].to_numpy(str)
    sides = np.select([lone & long_lone(offers), lone], ["lone_long", "lone"], "two")
    overround = _two_sided_overround(offers)
    in_league = overround.groupby([offers["League"], platform]).transform("mean")
    in_app = offers["Platform"].str.lower().map({} if app_overround is None else app_overround)
    booked = 1 + in_league.fillna(in_app).to_numpy(float)
    x0 = _logit(
        np.select(
            [np.isnan(implied_under), np.isnan(implied_over)],
            [implied_over / booked, 1 - implied_under / booked],
            implied_over / (implied_over + implied_under),
        )
    )
    level = offers["Market Level"].copy()
    if is_game.any():
        fair = offers["Game Fair Prob"].to_numpy(float, na_value=np.nan)
        x0[is_game] = _logit(fair[is_game])
        level.loc[is_game] += "_" + window.loc[is_game].astype(str)
    over = offers["Bet"].eq("Over").to_numpy()
    # Each pillar's logit of the Over less the app's, by the column holding its price.
    gap = {}
    for column in ("Win Prob", *PILLAR_PROBS.values()):
        prob = offers[column].to_numpy(float)
        gap[column] = np.where(np.isnan(prob), 0.0, _logit(np.where(over, prob, 1 - prob)) - x0)
    served = offers["Model Version"].ne(BOOK_FALLBACK_VERSION).to_numpy()
    return pd.DataFrame(
        {
            "League": offers["League"].to_numpy(),
            "Platform": platform,
            "Sides": sides,
            "Kind": np.where(
                lone, np.char.add(np.char.add(np.char.lower(platform), "_"), sides), kind
            ),
            # A game line at the books' own number (A) differs from one of its market's
            # alternates (B) only by the book term, which reads zero where no book prices the
            # line, so the two fit as one stratum; a market no book quotes (C) stays apart.
            "Book Class": offers["Book Class"]
            .mask(is_game & offers["Book Class"].eq("A"), "B")
            .to_numpy(),
            "Market Level": level.to_numpy(),
            "x0": x0,
            "a1": x0,
            "w_model": np.where(served, gap["Win Prob"], 0.0),
            "w_fb": np.where(served, 0.0, gap["Win Prob"]),
            **{term: gap[column] for term, column in PILLAR_PROBS.items()},
        },
        index=offers.index,
    )


def published_players(offers: pd.DataFrame) -> pd.DataFrame:
    """Keep only stamped decisions, excluding any historical read known to be in-game."""
    if offers.empty:
        return offers
    players = offers.dropna(subset=["Scored At", "Book Class", "Model Version"])
    kickoff = clv.known_commence_times(players)
    return players.loc[kickoff.isna() | players["Scored At"].lt(kickoff)]


def activity_weights(offers: pd.DataFrame) -> np.ndarray:
    """Relative recency of each settled offer within its league's active calendar."""
    week = pd.to_datetime(offers["Date"]).dt.to_period("W-SUN").dt.start_time
    rank = week.groupby(offers["League"]).rank(method="dense", ascending=False)
    return np.where(rank <= RECENT_ACTIVE_WEEKS, RECENT_WEIGHT, 1.0)


def _prior_precision(design: np.ndarray, weights: np.ndarray, prior_legs: np.ndarray) -> np.ndarray:
    """The precision of a zero-centred Gaussian prior worth ``prior_legs`` on each column."""
    # Each term's mean square over the legs that carry it. Over every leg, a term few legs
    # carry (a league with few withheld cells) is held too loosely and overfits them.
    # Keep the prior in actual legs, regardless of how much of this stratum is recent.
    weights = weights / weights.mean()
    mean_square = (weights @ (design**2)) / (weights @ (design != 0))
    # A leg at chance one half adds a quarter of its regressor's square to the Hessian: this
    # precision is what ``prior_legs`` such legs, each at the mean square, would add.
    return prior_legs * 0.25 * np.maximum(mean_square, _MIN_MEAN_SQUARE)


def _penalized_fit(
    design: np.ndarray,
    hit: np.ndarray,
    offset: np.ndarray,
    dates: np.ndarray,
    precision: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Penalized logistic fit: the coefficients and two covariances of them.

    A Gaussian prior centres every coefficient on zero with its entry of ``precision``. The
    first covariance is the fit's own (the inverse Hessian); the second is clustered by game
    date.
    """
    weights = weights / weights.mean()
    beta = np.zeros(design.shape[1])
    penalty = np.diag(precision)
    for _ in range(_NEWTON_MAX_ITER):
        chance = expit(offset + design @ beta)
        hessian = design.T @ (design * (weights * chance * (1 - chance))[:, None]) + penalty
        step = np.linalg.solve(hessian, design.T @ (weights * (hit - chance)) - precision * beta)
        beta += step
        if np.abs(step).max() < _NEWTON_TOL:
            break
    chance = expit(offset + design @ beta)
    cov = np.linalg.inv(design.T @ (design * (weights * chance * (1 - chance))[:, None]) + penalty)
    date_scores = (
        pd.DataFrame(design * (weights * (hit - chance))[:, None]).groupby(dates).sum().to_numpy()
    )
    n_dates = len(date_scores)
    clustered = cov @ (date_scores.T @ date_scores) @ cov * n_dates / max(n_dates - 1, 1)
    return beta, cov, clustered


@dataclass
class _Stratum:
    """One fit: the settled legs of a league, app, sides, book class and market level.

    ``keys`` names each column of ``design`` by its owner (a pick kind, or None for a term
    the app's kinds share) and its term. The first ``n_own`` columns are the stratum's own
    terms; a registered change's model weight follows them.
    """

    league: str
    book_class: str
    level: str
    legs: pd.DataFrame
    keys: list[tuple[str | None, str]]
    design: np.ndarray
    prior_legs: np.ndarray
    n_own: int

    def fitted(
        self, precision: np.ndarray, keep: np.ndarray, centre: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``_penalized_fit`` over the columns in ``keep``, each coefficient's prior at ``centre``."""
        legs = self.legs
        design = self.design[:, keep]
        moved, cov, clustered = _penalized_fit(
            design,
            legs["hit"].to_numpy(),
            legs["x0"].to_numpy() + design @ centre[keep],
            legs["Date"].to_numpy(),
            precision[keep],
            legs["weight"].to_numpy(),
        )
        return centre[keep] + moved, cov, clustered


def _design(
    key: tuple, legs: pd.DataFrame, prior_legs: float, changes: Sequence[Mapping[str, str]]
) -> _Stratum | None:
    """A stratum's design: a slope per pick kind, the shared weights, a weight per change."""
    league, _, _, book_class, level = key
    kinds = legs["Kind"].to_numpy()
    columns = {
        (kind, term): np.where(kinds == kind, legs[term], 0.0)
        for kind in np.unique(kinds)
        for term in _KIND_TERMS
    } | {(None, term): legs[term].to_numpy(float) for term in TERMS[len(_KIND_TERMS) :]}
    columns = {key: column for key, column in columns.items() if column.any()}
    if not columns:
        return None
    keys, design, priors = list(columns), list(columns.values()), [prior_legs] * len(columns)
    day = pd.to_datetime(legs["Date"]).to_numpy()
    served = legs["w_model"].to_numpy() != 0
    for change in changes:
        start = np.datetime64(change["date"])
        since = served & (day >= start) & (legs["earned_at"].to_numpy() >= start)
        if change["league"] == league and 0 < since.sum() < served.sum():
            # From the last served date, not the fit's: withheld legs may run on past it.
            rate_from = day[served].max() - np.timedelta64(CHANGE_RATE_DAYS, "D")
            lately = served & (day > rate_from)
            keys.append((None, "w_model"))
            design.append(np.where(since, legs["w_model"], 0.0))
            priors.append(CHANGE_PRIOR_SHARE * lately.sum())
    return _Stratum(
        league,
        book_class,
        level,
        legs,
        keys,
        np.column_stack(design),
        np.array(priors),
        len(columns),
    )


def _pooled(found: np.ndarray, error: np.ndarray) -> tuple[float, float, float]:
    """DerSimonian-Laird: the mean of estimates, the variance between them, the mean's own.

    ``error`` is each estimate's own variance. The spread between the estimates is what they
    differ by beyond those errors, zero where the errors explain it all.
    """
    weight = 1 / error
    mean = weight @ found / weight.sum()
    excess = weight @ (found - mean) ** 2 - (len(found) - 1)
    spread = max(excess / (weight.sum() - weight @ weight / weight.sum()), 0.0)
    weight = 1 / (error + spread)
    return weight @ found / weight.sum(), spread, 1 / weight.sum()


def _slope_priors(
    strata: Sequence[_Stratum],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each stratum's prior, its slopes' read off the app: per column a centre, a precision
    and the centre's own error variance, zero where the centre is set.

    A pick kind's slope on the app's price is how that app prices, whatever the league or the
    books' coverage, so the kind's strata of player offers are read together: a loose first
    fit gives each stratum's slope and its date-clustered error, and their mean and the spread
    between them beyond those errors (``_pooled``) are the prior every one of them fits under.
    A stratum of few legs then reads the slope the app shows elsewhere, where a prior centred
    on zero read a part of it. A kind fitted in one stratum keeps the set prior, centred on
    zero: one slope shows no spread. So does a game line's: read this way over the dozen game
    dates a game stratum holds, the slopes priced game lines worse walk-forward
    (docs/handoffs/profit-engine.md 5.1). Every other term keeps its ``prior_legs``, centred on
    zero.
    """
    centres, precisions, errors, loose = [], [], [], defaultdict(list)
    for at, stratum in enumerate(strata):
        weights = stratum.legs["weight"].to_numpy()
        centre, keep = np.zeros(len(stratum.keys)), np.ones(len(stratum.keys), bool)
        centres.append(centre)
        errors.append(np.zeros(len(stratum.keys)))
        precisions.append(_prior_precision(stratum.design, weights, stratum.prior_legs))
        if stratum.level != "player":
            continue
        slopes = [spot for spot, (_, term) in enumerate(stratum.keys) if term in _KIND_TERMS]
        first_legs = stratum.prior_legs.copy()
        first_legs[slopes] = _LOOSE_PRIOR_LEGS
        first = _prior_precision(stratum.design, weights, first_legs)
        found, cov, clustered = stratum.fitted(first, keep, centre)
        # Few game dates show little of the swing between dates, one none: a slope is known
        # no better than its own fit says.
        error = np.maximum(np.diag(cov), np.diag(clustered))
        for spot in slopes:
            loose[stratum.keys[spot]].append((at, spot, found[spot], error[spot]))
    for read in loose.values():
        if len(read) < 2:
            continue
        where, spots, found, error = zip(*read, strict=True)
        centre, spread, centre_error = _pooled(np.array(found), np.array(error))
        for at, spot in zip(where, spots, strict=True):
            centres[at][spot] = centre
            precisions[at][spot] = 1 / max(spread, _MIN_SLOPE_SPREAD)
            errors[at][spot] = centre_error
    return list(zip(centres, precisions, errors, strict=True))


def _nonneg_fit(
    stratum: _Stratum, centre: np.ndarray, precision: np.ndarray, centre_error: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A stratum's penalized fit with every pillar's weight at zero or above.

    A pillar moves a price toward its own read or not at all: a weight fitted below zero would
    bet against its pillar. The most negative weight is dropped and the rest fit again, until
    none is below zero. A change's weight is a step in the model's and may fall either way:
    the weight held is the one a leg is priced with, the model's and its changes' together,
    and they are dropped together.

    Args:
        stratum: The stratum to fit.
        centre: Each column's prior centre.
        precision: Each column's prior precision.
        centre_error: The error variance of each centre that is itself an estimate
            (``_slope_priors``), zero for a set one.

    Returns:
        The coefficients and the two covariances of ``_penalized_fit`` over every column, a
        dropped weight and its covariances zero. Both covariances carry the centres' errors:
        a coefficient follows its centre as far as the prior holds it there, and the others
        follow it.
    """
    size = len(stratum.keys)
    # Each shared term's columns: one, or the model's with a column per registered change.
    pillars = pd.Series(np.arange(size)).groupby([term for _, term in stratum.keys]).indices
    pillars = [spots for spots in pillars.values() if stratum.keys[spots[0]][0] is None]
    whole, covs = np.zeros(size), np.zeros((2, size, size))
    keep = np.ones(size, bool)
    while keep.any():
        beta, cov, clustered = stratum.fitted(precision, keep, centre)
        fitted = np.zeros(size)
        fitted[keep] = beta
        weights = np.array([fitted[spots].sum() for spots in pillars])
        if not (weights < 0).any():
            whole = fitted
            follows = cov * precision[keep]
            carried = (follows * centre_error[keep]) @ follows.T
            covs[:, keep[:, None] & keep] = np.stack([cov + carried, clustered + carried]).reshape(
                2, -1
            )
            break
        keep[pillars[np.argmin(weights)]] = False
    return whole, covs[0], covs[1]


def fit(
    offers: pd.DataFrame,
    prior_legs: float = PRIOR_LEGS,
    changes: Sequence[Mapping[str, str]] = (),
    *,
    game_as_of: pd.Timestamp | None = None,
    game_slate_starts: pd.Series | None = None,
) -> pd.DataFrame:
    """The fit table: one row per league, pick kind, book class and market level.

    The caller cuts ``offers`` to the fit window. Only Over and Under results fit coefficients.
    A game selection fits once at its last eligible pre-slate forecast with an app fair price.
    The game release gate ranks verified quotes and counts pending offers and settled refunds.
    An offer no model priced (no ``Win Prob``) is fitted with its model terms at zero, as one no
    book priced is with its book term. ``game_as_of`` is the first game date outside the
    validation window.
    ``game_slate_starts`` supplies scheduled UTC starts by ``(League, Date)`` even when
    the apps had no lines on the first game.

    One fit runs per league, app, book class and market level holding ``MIN_FIT_LEGS``, an
    app's lone sides fitted apart from its two-sided offers and its long lone sides
    (``long_lone``) from both. Every pick kind of the app has its own slope and the kinds
    share the weights, so a thin kind is priced with weights its app earned there. A term whose
    regressor is zero on every row is not fitted and reads NaN: an even pick has no slope, a
    class without a book at the line no book weight, legs no game simulation priced no
    simulation weight. ``prior_legs`` holds each weight to zero, and a slope too where its kind
    is fitted in one stratum; a kind fitted in several has its slope held to their mean
    (``_slope_priors``). A pillar's weight fitted below zero reads 0 (``_nonneg_fit``).

    ``changes`` are the registered model changes, each a ``league`` and the first game ``date``
    its changed models scored. In that league's fits the served legs from the date on carry a
    second model weight, held at zero by a prior worth ``CHANGE_PRIOR_SHARE`` of the fit's
    served legs over their last ``CHANGE_RATE_DAYS``: the changed model starts from the old
    weight and earns the rest. A change with no served leg on one side of its date is not
    fitted.

    Returns:
        ``FIT_COLS``: the coefficients, ``w_model`` the weight a leg scored now is priced with,
        what the changes earned (``w_model_change``) included; ``se_*``, their standard errors
        clustered by game date, for reading the weights; ``n_legs`` and the dates of the kind's
        own legs; ``cov``, the fit's own covariance over the row's fitted terms in
        ``TERMS`` order, row by row, which ``score`` turns into each offer's lower bound; and
        ``overround``, the app's mean cut over ``offers``, which ``score`` takes off a lone side
        on a board that holds no two-sided offer of the app in its league.
    """
    # style: allow-complexity — one fit assembles the design and qualifies each game stratum.
    app_overround = _two_sided_overround(offers).groupby(offers["Platform"].str.lower()).mean()
    terms = _terms(offers, app_overround)
    is_game = terms["Kind"].str.endswith("_game").to_numpy()
    game_terms = terms.loc[is_game].reset_index(drop=True)
    game_offers = offers.loc[is_game].reset_index(drop=True)
    if game_as_of is None and not game_offers.empty:
        game_as_of = pd.to_datetime(game_offers["Date"]).max() + pd.Timedelta(days=1)
    first_start = game_replay_starts(game_offers, game_slate_starts)
    game_dates = game_terms.groupby(
        ["League", "Kind", game_offers.reindex(columns=["Game Window"])["Game Window"]]
    ).groups
    game_gates = {
        (league, kind, window): validated_game_prices(
            game_offers.iloc[indices],
            MIN_FIT_LEGS,
            MIN_TRAIN_DATES,
            as_of=game_as_of,
            first_start=first_start.loc[league],
            simulate=league in SIMULATED_LEAGUES,
            full_game=window == "full",
        )
        for (league, kind, window), indices in game_dates.items()
    }
    usable = terms["x0"].notna() & offers["Result"].isin(("Over", "Under"))
    if not game_offers.empty:
        fitted_games = pregame_game_forecasts(
            game_offers.loc[usable.to_numpy()[is_game]], first_start
        )
        usable.iloc[is_game] = game_offers.index.isin(fitted_games.index)
    terms = terms[usable].assign(
        hit=offers.loc[usable, "Result"].eq("Over").to_numpy(float),
        Date=offers.loc[usable, "Date"].to_numpy(),
    )
    terms["weight"] = activity_weights(terms)
    if changes:
        # A long-dated ticket may have been scored by the previous model before the change.
        scored = pd.to_datetime(offers.reindex(columns=["Scored At"])["Scored At"], utc=True)
        scoring_day = scored.loc[usable].dt.tz_convert(None)
        terms["earned_at"] = scoring_day.fillna(pd.to_datetime(terms["Date"]))

    designs = (
        _design(key, legs, prior_legs, changes)
        for key, legs in terms.groupby(_GROUP)
        if len(legs) >= MIN_FIT_LEGS
    )
    fits = [stratum for stratum in designs if stratum is not None]
    rows = []
    for stratum, prior in zip(fits, _slope_priors(fits), strict=True):
        league, level, legs, keys = stratum.league, stratum.level, stratum.legs, stratum.keys
        beta, cov, clustered = _nonneg_fit(stratum, *prior)
        changed = np.arange(stratum.n_own, len(keys))
        earned = {}
        if len(changed):
            earned = {
                "w_model_change": beta[changed].sum(),
                "se_w_model_change": np.sqrt(clustered[np.ix_(changed, changed)].sum()),
            }
        for kind, own in legs.groupby("Kind"):
            at = [spot for spot, (owner, _) in enumerate(keys) if owner in (kind, None)]
            names = list(dict.fromkeys(keys[spot][1] for spot in at))
            # A change's weight adds into the model's: each term is the sum of its columns.
            total = np.array([[keys[spot][1] == term for spot in at] for term in names], float)
            rows.append(
                {
                    "league": league,
                    "kind": kind,
                    "book_class": stratum.book_class,
                    "level": level,
                    "n_legs": len(own),
                    "n_dates": own["Date"].nunique(),
                    "first_date": own["Date"].min(),
                    "last_date": own["Date"].max(),
                    "prior_legs": prior_legs,
                    **dict(zip(names, total @ beta[at], strict=True)),
                    **dict(
                        zip(
                            (f"se_{term}" for term in names),
                            np.sqrt(np.diag(total @ clustered[np.ix_(at, at)] @ total.T)),
                            strict=True,
                        )
                    ),
                    **earned,
                    "cov": (total @ cov[np.ix_(at, at)] @ total.T).ravel().tolist(),
                    "game_validated": game_gates.get(
                        (league, kind, level.rsplit("_", 1)[-1]), False
                    ),
                    "overround": app_overround[kind.split("_")[0]],
                }
            )
    return pd.DataFrame(rows, columns=FIT_COLS)


def strata(offers: pd.DataFrame, table: pd.DataFrame) -> Iterator[tuple[np.ndarray, tuple]]:
    """Each row of a ``fit`` table that prices some of ``offers``, with the offers it prices.

    Yields:
        A boolean mask over ``offers``' rows, and the table row as a named tuple of
        ``FIT_COLS``, a term its stratum did not fit NaN.
    """
    terms = _terms(offers)
    # A table fitted before market levels and the simulation existed: every row a player's.
    table = table.reindex(columns=FIT_COLS).fillna({"level": "player"})
    for fitted in table.itertuples(index=False):
        in_stratum = (
            terms["League"].eq(fitted.league)
            & terms["Kind"].eq(fitted.kind)
            & terms["Book Class"].eq(fitted.book_class)
            & terms["Market Level"].eq(fitted.level)
        ).to_numpy()
        if in_stratum.any():
            yield in_stratum, fitted


def score(offers: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Price each offer on the side ``Bet`` names, from a ``fit`` table.

    An offer whose league, kind, class and market level has no row in ``table`` takes the
    no-evidence value, the app's fair price, with no interval. A side the app does not post
    has no price and gets NaN. A lone side's price depends on the rest of ``offers``, whose
    two-sided offers set the overround taken off it.

    Returns:
        On ``offers``' index: ``Fit Prob`` (the fitted chance the side wins), ``Fit Prob Low``
        (its one-sided ``LOWER_BOUND_Z`` lower bound) and ``EV`` (``Fit Prob`` times the
        side's payout).
    """
    fits = table.reindex(columns=FIT_COLS)
    app = fits["kind"].astype(str).str.split("_").str[0]
    terms = _terms(offers, fits["overround"].groupby(app).first())
    eta = terms["x0"].to_numpy(copy=True)
    variance = np.zeros(len(terms))
    for in_stratum, fitted in strata(offers, table):
        names = [term for term in TERMS if not np.isnan(getattr(fitted, term))]
        design = terms.loc[in_stratum, names].to_numpy(float)
        eta[in_stratum] += design @ np.array([getattr(fitted, term) for term in names])
        cov = np.reshape(fitted.cov, (len(names),) * 2)
        variance[in_stratum] = np.einsum("ij,jk,ik->i", design, cov, design)
    over = offers["Bet"].eq("Over").to_numpy()
    payout = np.where(over, offers["Payout Over"], offers["Payout Under"])
    side_eta = np.where(payout > 0, np.where(over, eta, -eta), np.nan)
    prob = expit(side_eta)
    return pd.DataFrame(
        {
            "Fit Prob": prob,
            "Fit Prob Low": expit(side_eta - LOWER_BOUND_Z * np.sqrt(variance)),
            "EV": prob * payout,
        },
        index=offers.index,
    )


def playable(offers: pd.DataFrame) -> pd.Series:
    """Which offers may be a pick or an entry's leg: the priced ones, a player's off its curve.

    Where a player-market draws no curve (``Fit Median`` blank), each app's offer shows its own
    price, and two apps can then disagree at one line: the price is shown and never played. An
    offer scored before the curves existed has no ``Offer Fit Prob`` and plays at its ``EV``.
    """
    alone = offers["Offer Fit Prob"].notna() & offers["Fit Median"].isna()
    return offers["EV"].notna() & ~(offers["Market Level"].eq("player") & alone)


def picks(offers: pd.DataFrame) -> np.ndarray:
    """Which offers a board calls its picks, by the ``EV`` it priced them at.

    A slate is one league's game date on one platform, with a place for each of its teams up
    to ``PICKS_PER_SLATE``. Per pick kind (:func:`pick_kind`) each player's highest-``EV``
    offer competes for the places, wherever on the slate it sits, and a tie goes to the
    earlier offer. An offer with no ``EV`` is never a pick.

    Args:
        offers: Offers as the module reads them, with ``Date``, ``Team``, ``Player`` and
            ``EV``.

    Returns:
        One flag per offer, in ``offers``' order.
    """
    # A combo's Team joins its players' teams with a slash.
    teams = offers.assign(Team=offers["Team"].str.split("/")).explode("Team")
    places = teams.groupby(_SLATE)["Team"].nunique().clip(upper=PICKS_PER_SLATE)
    best_of_player = (
        offers.assign(Kind=pick_kind(offers), Row=np.arange(len(offers)))
        .dropna(subset="EV")
        .sort_values("EV", ascending=False, kind="stable")
        .drop_duplicates([*_SLATE, "Kind", "Player"])
    )
    rank = best_of_player.groupby([*_SLATE, "Kind"]).cumcount()
    placed = rank < best_of_player.join(places.rename("Places"), on=_SLATE)["Places"]
    return np.isin(np.arange(len(offers)), best_of_player.loc[placed, "Row"])


def walk_forward(offers: pd.DataFrame, changes: Sequence[Mapping[str, str]] = ()) -> pd.DataFrame:
    """``score`` each date with the trailing player and game fit windows before it.

    ``offers`` is settled and ``changes`` the registered model changes, both as ``fit`` reads
    them. The first ``MIN_TRAIN_DATES`` game dates only train; every later date's offers come
    back with the ``score`` columns joined.
    """
    dates = pd.to_datetime(offers["Date"])
    window = pd.Timedelta(days=FIT_WINDOW_DAYS)
    scored = []
    for day in np.sort(dates.unique())[MIN_TRAIN_DATES:]:
        earlier = offers[(dates < day) & dates.ge(day - window)]
        today = offers[dates == day]
        scored.append(today.join(score(today, fit(earlier, changes=changes, game_as_of=day))))
    return pd.concat(scored)


def fit_gain(offers: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """How much better than the app's fair price the fit calls the Over, per league and kind.

    ``offers`` is settled and priced: ``walk_forward`` output, or history rows a scoring run
    stamped with ``SCORE_COLS``. An offer the fit gave no price is left out.

    Returns:
        ``GAIN_COLS``: one row per league and fit kind, then every leg pooled as ``all``.
        ``gain`` is the mean over ``n_legs`` of the app's log loss less the fit's, in nats a
        leg and positive when the fit is the better price; ``gain_lo`` / ``gain_hi`` are 95 %
        bounds that resample the ``n_dates`` game dates whole.
    """
    terms = _terms(offers)
    over_hit = offers["Result"].eq("Over").to_numpy()
    fit_over = np.where(offers["Bet"].eq("Over"), offers["Fit Prob"], 1 - offers["Fit Prob"])
    app_over = expit(terms["x0"].to_numpy())
    # The app's log loss less the fit's: log of the fit's chance of what happened over the app's.
    gain = np.log(np.where(over_hit, fit_over / app_over, (1 - fit_over) / (1 - app_over)))
    legs = terms.assign(Date=offers["Date"].to_numpy(), gain=gain).dropna(subset="gain")
    pooled = pd.concat([legs, legs.assign(League="all", Kind="all")])
    rows = [
        (
            league,
            kind,
            len(part),
            part["Date"].nunique(),
            *bootstrap_mean_ci_clustered(part["gain"].to_numpy(), part["Date"].to_numpy(), rng),
        )
        for (league, kind), part in pooled.groupby(["League", "Kind"])
    ]
    return pd.DataFrame(rows, columns=GAIN_COLS)


def ev_bands(offers: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """What the model's side paid in each band of ``EV``, beside what the fit said it would.

    ``offers`` as :func:`fit_gain` reads them.

    Returns:
        ``BAND_COLS``: one row per band of ``EV_BAND_EDGES``, each holding its lower edge.
        ``says`` is the mean ``EV`` of the band's ``n_legs``, and ``paid`` the mean paid back
        on a unit staked (the side's payout when it won, else 0), with 95 % bounds that
        resample whole game dates.
    """
    payout = np.where(offers["Bet"].eq("Over"), offers["Payout Over"], offers["Payout Under"])
    legs = offers[["Date", "EV"]].assign(paid=payout * offers["Bet"].eq(offers["Result"]))
    bands = pd.cut(legs["EV"], EV_BAND_EDGES, right=False)
    rows = [
        (
            str(band),
            len(part),
            part["EV"].mean(),
            *bootstrap_mean_ci_clustered(part["paid"].to_numpy(), part["Date"].to_numpy(), rng),
        )
        for band, part in legs.groupby(bands, observed=False)
    ]
    return pd.DataFrame(rows, columns=BAND_COLS)
