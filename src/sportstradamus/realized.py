"""Realized performance, priced at what the platforms actually pay.

The one place realized performance is priced, so Receipts, Lab Diagnostics, nightly and
the research briefs read the same numbers. ``settled_offers`` grades each settled offer
at its platform payout (``helpers.platform_payout``), keeps only sides the platform
posted (a ``Boost == 0`` side was never a bet), counts an offer once per platform (the
same prop on Underdog and Sleeper is two bets), counts a prop whose line moved only at
the lines still posted when it was last scored (games from ``COUNT_ONCE_FROM``; earlier
games count every line posted) and flags ``Recommended`` by the one rule Receipts and the
paper ledger share. ``window``, ``by_split``, ``cohort_summary``, ``worst_month`` and
``calibration_summary`` slice and aggregate that frame; nightly persists
``compute_realized_by_side`` (``helpers.io.REALIZED_BY_SIDE_PATH``). ``last_scored_lines``
is the count-once mask alone, for the dashboard's filter to take before it drops pushes. Pure.
"""

from datetime import UTC, datetime
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus.analysis import annotate_offer_outcomes
from sportstradamus.helpers import MAX_FAVORED_PAYOUT, UNDERDOG_BOOST_BASELINE, platform_payout
from sportstradamus.helpers.distributions import leg_kelly
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

# 30 matches the graduation window; 90 gives the payout bands enough legs to read.
REALIZED_WINDOWS: tuple[int, ...] = (30, 90)
# From this game date an early closing stamp is released pre-game, so Scored At is the last scoring.
COUNT_ONCE_FROM = pd.Timestamp("2026-10-09")
# The claimed edge from which Receipts, the paper ledger's even-pick bettor and the play
# ``model_edge`` count a side recommended: the board's rule before EV led it.
RECOMMENDED_EDGE_MIN: float = 0.05
# The payout past which a leg's Kelly is zeroed (``MAX_FAVORED_PAYOUT``): the recommended
# cohort and the play ``ev_edge`` both stop there.
RECOMMENDED_PAYOUT_MAX: float = MAX_FAVORED_PAYOUT
# 2.5 is RECOMMENDED_PAYOUT_MAX; the bands show whether that cap should move.
PAYOUT_BAND_EDGES: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0)
# Reliability-diagram bin edges, reaching below 0.5 so the alt/ladder split has room to
# show tail bins (alt lines carry more extreme predicted probabilities).
CAL_BINS = np.arange(0.40, 1.01, 0.05)
REALIZED_BY_SIDE_COLS = [
    "computed_at",
    "window_days",
    "cohort",
    "split",
    "key",
    "side",
    "n",
    "hit_rate",
    "pred_rate",
    "book_rate",
    "breakeven_rate",
    "units",
    "roi",
]

# pd.cut bands are right-closed, so a payout sitting on an edge (the 2.5 cap) lands in the
# band that edge closes.
_PAYOUT_BAND_BINS = [-np.inf, *PAYOUT_BAND_EDGES, np.inf]
_PAYOUT_BAND_LABELS = [
    f"<={PAYOUT_BAND_EDGES[0]:.2f}",
    *(f"{lo:.2f}-{hi:.2f}" for lo, hi in pairwise(PAYOUT_BAND_EDGES)),
    f">{PAYOUT_BAND_EDGES[-1]:.2f}",
]
# One real offer per platform: the same prop posted on Underdog and Sleeper is two bets.
_OFFER_KEY = ["Date", "Player", "Market", "Line", "Bet", "Platform"]
# An offer without its line, or the side taken there: a moved line can flip the side.
_PROP_KEY = ["Date", "Player", "Market", "Platform"]
# The columns settled_offers adds, typed so an empty frame slices like a full one.
_PRICED_DTYPES = {
    "Payout": "float64",
    "Breakeven": "float64",
    "Hit": "bool",
    "Unit": "float64",
    "Recommended": "bool",
    "Quote": "object",
}
# Pinned so an empty run writes the same parquet schema as a full one; the rest are object.
_DTYPES = {
    "computed_at": "datetime64[ns]",
    "window_days": "int16",
    "n": "int64",
    **dict.fromkeys(
        ["hit_rate", "pred_rate", "book_rate", "breakeven_rate", "units", "roi"], "float64"
    ),
}
_CAL_SUMMARY_COLS = ["Cohort", "Alt Line", "Bin", "Predicted", "Actual", "N", "ECE", "ROI"]


def in_recommended_band(payout: pd.Series) -> pd.Series:
    """Whether each payout sits where a side can be recommended: ``(1, RECOMMENDED_PAYOUT_MAX]``."""
    return payout.between(1, RECOMMENDED_PAYOUT_MAX, inclusive="right")


def recommended(win_prob: pd.Series, payout: pd.Series) -> pd.Series:
    """Whether each side is recommended, by the one rule Receipts and the paper ledger share."""
    return (win_prob * payout - 1 >= RECOMMENDED_EDGE_MIN) & in_recommended_band(payout)


def lower_bound_clears(fit_prob_low: pd.Series, payout: pd.Series) -> pd.Series:
    """Whether the fit's lower bound clears each side's payout: the play ``ev_edge``'s rule.

    The fit's lower bound on the side's win chance, times its payout, reaches 1, at a payout a
    side can be recommended at. A side the fit did not price has no bound and never clears it.
    """
    return (fit_prob_low * payout >= 1) & in_recommended_band(payout)


# What a stored row says of the side its ``Bet`` names: each source's chance of it, and on a
# graded row whether it won.
_BET_SIDE_VALUES = [
    "Win Prob",
    "Uncut Win Prob",
    "Market Prob",
    "Close Market Prob",
    "Book Prob",
    "Book Mean",
    "Sim Prob",
    "Standalone Prob",
    "Offer Fit Prob",
    "Hit",
]
# The EV fit's price of the side a row names (``live_fit.SCORE_COLS``).
_FIT_PRICE = ["Fit Prob", "Fit Prob Low", "EV"]


def other_payout(history: pd.DataFrame) -> pd.Series:
    """The full decimal payout of the side each row does not name; 0 or NaN where none is stored."""
    return history["Payout Under"].where(history["Bet"].eq("Over"), history["Payout Over"])


def fit_price_of_other_side(offers: pd.DataFrame, payout: pd.Series) -> pd.DataFrame:
    """The EV fit's price of each offer's other side, at that side's full decimal ``payout``.

    The fit prices an offer in Over space, so the other side's chance is the complement. Its
    lower bound sits as far under it in log odds: the fit's error is the offer's, whichever
    side is named.

    Returns:
        ``Fit Prob``, ``Fit Prob Low`` and ``EV`` on ``offers``' index.
    """
    prob = offers["Fit Prob"].astype(float)
    low = expit(logit(offers["Fit Prob Low"].astype(float)) - 2 * logit(prob))
    return pd.DataFrame({"Fit Prob": 1 - prob, "Fit Prob Low": low, "EV": (1 - prob) * payout})


def _at_other_side(history: pd.DataFrame, turn: pd.Series) -> pd.DataFrame:
    """``history`` with the rows in ``turn`` named at their other side, which the app sold.

    ``Bet`` and ``Boost`` become that side's, each chance its complement, each closing-line
    move its negative, and the fit's price, the model's EV and Kelly are priced again.
    """
    history = history.copy()
    rows, payout = history.loc[turn], other_payout(history).where(turn)
    history.loc[turn, "Bet"] = np.where(rows["Bet"].eq("Over"), "Under", "Over")
    history.loc[turn, "Boost"] = payout[turn] / np.where(
        rows["Platform"].eq("Underdog"), UNDERDOG_BOOST_BASELINE, 1.0
    )
    values = history.columns.intersection(_BET_SIDE_VALUES)
    # Settled offers hold Hit as a flag: its complement stays one.
    history.loc[turn, values] = (1 - rows[values]).astype(rows[values].dtypes)
    moves = history.columns.intersection(["Market CLV", "Model CLV"])
    history.loc[turn, moves] = -rows[moves]
    history.loc[turn, _FIT_PRICE] = fit_price_of_other_side(rows, payout[turn])
    model_ev = history["Win Prob"] * payout
    history.loc[turn, "Model EV"] = model_ev[turn]
    history.loc[turn, "Kelly"] = leg_kelly(model_ev, payout)[turn.to_numpy()]
    return history


def on_sold_sides(history: pd.DataFrame) -> pd.DataFrame:
    """Stored player rows naming a side their app never sold, turned to the side it did.

    Scoring once named the model's side whether or not the app posted it (``Boost == 0``).
    Such a row is turned (``_at_other_side``) where history holds the other side's payout
    (rows scored from 2026-10-05). A row with no stored payout says nothing of what could be
    bet and is dropped. ``history`` itself comes back when it holds no such row.
    """
    unsold = history["Market Level"].eq("player") & history["Boost"].eq(0)
    if not unsold.any():
        return history
    turn = unsold & other_payout(history).gt(0)
    kept = ~unsold | turn
    return _at_other_side(history.loc[kept], turn.loc[kept])


def on_model_sides(offers: pd.DataFrame) -> pd.DataFrame:
    """Player rows at the side the model favoured, wherever the app sold that side too.

    The board names a two-sided row at the other side where the fit valued it higher
    (``ev_stamp``); the model's own bet there is the side it read over a half, at that side's
    payout, and history keeps that one (``prediction.cli.record_history``), so every reader
    of it scores the model's bets. A row whose app sold no other side is left as it is.
    """
    against = (
        offers["Market Level"].eq("player")
        & offers["Win Prob"].lt(0.5)
        & other_payout(offers).gt(0)
    )
    return _at_other_side(offers, against)


def valued_higher_at_other_side(offers: pd.DataFrame) -> pd.Series:
    """Which player offers the fit values higher at the side they do not name.

    The board names such an offer at that side (``ev_stamp``). An offer nothing moved off the
    app's price is worth the same on both sides, one over its overround, so rounding alone
    marks none; nor is a side the app does not sell worth anything.
    """
    other_ev = fit_price_of_other_side(offers, other_payout(offers))["EV"]
    ev = offers["EV"].astype(float)
    return offers["Market Level"].eq("player") & other_ev.gt(ev) & ~np.isclose(other_ev, ev)


def on_board_sides(offers: pd.DataFrame) -> pd.DataFrame:
    """Player rows at the side a board names them at: the one the fit values higher."""
    return _at_other_side(offers, valued_higher_at_other_side(offers))


def last_scored_lines(history: pd.DataFrame) -> pd.Series:
    """Boolean mask over ``history``: the rows at the lines its props still held when last scored.

    A prop (``Date, Player, Market, Platform``) dated ``COUNT_ONCE_FROM`` or later keeps the
    rows carrying the latest ``Scored At`` among its rows in ``history``: rungs posted side by
    side share that stamp and stay separate legs; a line the platform moved off drops out, as
    does an unstamped row beside a stamped one. A prop never stamped, a frame with no
    ``Scored At`` column and every earlier game keep each row. Take it over every row of a
    prop before any other drop: with a pushed, unsettled or unposted last line gone, an older
    line reads as the last scoring and counts in its place.
    """
    # tail_scorecard's replayed test rows were never scored live and carry no stamp column.
    if "Scored At" not in history.columns:
        return pd.Series(True, index=history.index)
    keys = [history[key] for key in _PROP_KEY]
    if "Game Market" in history:
        keys.append(history["Game ID"].where(history["Game Market"].notna(), "").fillna(""))
    last_scored = history.groupby(keys)["Scored At"].transform("max")
    return (
        (pd.to_datetime(history["Date"]) < COUNT_ONCE_FROM)
        | history["Scored At"].eq(last_scored)
        | last_scored.isna()
    )


def settled_offers(history: pd.DataFrame, *, for_game_validation: bool = False) -> pd.DataFrame:
    """One row per settled offer the platform posted, priced at its platform payout.

    Keeps rows settled Over/Under with a chosen side and ``Win Prob`` on a posted side
    (``Boost > 0``), once per ``(Date, Player, Market, Line, Bet, Platform)``, with every
    input column (Lab and the CSV export read them), and adds ``Payout`` (full decimal
    payout), ``Breakeven`` (``1 / Payout``), ``Hit`` (bool), ``Unit`` (profit on a 1-unit
    stake), ``Recommended`` (an edge ``Win Prob x Payout - 1`` of at least
    ``RECOMMENDED_EDGE_MIN`` at a payout in ``(1, RECOMMENDED_PAYOUT_MAX]``) and ``Quote``
    (``"fallback"`` on the book-priced path, else ``"quoted"`` with a servable sportsbook
    quote, else ``"unquoted"``). Empty input comes back empty with those columns.

    A prop (``Date, Player, Market, Platform``) dated ``COUNT_ONCE_FROM`` or later counts
    only at the lines still posted when it was last scored: :func:`last_scored_lines` over
    every row of the prop handed in, unposted and unsettled ones included.

    Args:
        history: Flat prediction history (``history_schema.HISTORY_COLS``), ``Actual``
            filled by reflect. A frame already carrying ``Result`` (the dashboard's
            ``get_filtered_history``) is used as it stands, not graded again.
        for_game_validation: Keep pending game options so slate timing and edge selection
            use the pregame board. Grade settled refunds and half-payments at their payouts.
    """
    if history.empty:
        return history.assign(
            **{col: pd.Series(dtype=dtype) for col, dtype in _PRICED_DTYPES.items()}
        )
    settled = history if "Result" in history.columns else annotate_offer_outcomes(history)
    games = settled["Game Market"].notna() if "Game Market" in settled else False
    keep_result = settled["Result"].isin(("Over", "Under"))
    posted = last_scored_lines(settled)
    if for_game_validation:
        keep_result |= games
    keep = (
        keep_result
        & settled["Bet"].notna()
        & (((settled["Boost"] > 0) & settled["Win Prob"].notna()) | games)
        & posted
    )
    if "Game Market" in settled:
        player_rows = settled[keep & ~games].drop_duplicates(subset=_OFFER_KEY)
        game_rows = settled[keep & games].drop_duplicates(
            subset=[*_OFFER_KEY, "Game ID", "Game Option ID"]
        )
        offers = pd.concat([player_rows, game_rows])
    else:
        offers = settled[keep].drop_duplicates(subset=_OFFER_KEY)
    payout = platform_payout(offers["Boost"], offers["Platform"])
    if "Game Market" in offers:
        market_payout = offers["Boost"].where(offers["Boost"] > 0)
        payout = payout.where(offers["Game Market"].isna(), market_payout)
    # Derived, not annotate's Hit: that column is absent when no row resolved.
    hit = offers["Bet"] == offers["Result"]
    gross = hit * payout
    if for_game_validation:
        gross = gross.where(offers["Result"].isin(("Over", "Under", "Push")))
        if "Game Result" in offers:
            gross = gross.mask(offers["Game Result"].eq("push"), 1.0)
            gross = gross.mask(offers["Game Result"].eq("half"), payout / 2)
    return offers.assign(
        Payout=payout,
        Breakeven=1 / payout,
        Hit=hit,
        Unit=gross - 1,
        Recommended=recommended(offers["Win Prob"], payout),
        Quote=np.select(
            [
                offers["Model Version"].eq(BOOK_FALLBACK_VERSION),
                offers["Market Projection"].notna(),
            ],
            ["fallback", "quoted"],
            "unquoted",
        ),
    )


def window(offers: pd.DataFrame, days: int, now: datetime) -> pd.DataFrame:
    """The offers dated within the trailing ``days`` of ``now``.

    Receipts and the nightly ledger both cut their windows here, so a 30-day window holds
    the same offers everywhere. ``now`` is tz-stripped, so pass UTC (``datetime.now(UTC)``),
    the anchor nightly's live-metrics frame uses.
    """
    start = pd.Timestamp(now).tz_localize(None) - pd.Timedelta(days=days)
    return offers[pd.to_datetime(offers["Date"]) >= start]


def _realized_stats(groups) -> pd.DataFrame:
    """Realized stats per group of a ``settled_offers`` groupby, the one shared spec."""
    stats = groups.agg(
        n=("Hit", "size"),
        hit_rate=("Hit", "mean"),
        pred_rate=("Win Prob", "mean"),
        book_rate=("Market Prob", "mean"),
        payout=("Payout", "mean"),
        units=("Unit", "sum"),
    )
    # 1 / mean payout is n / sum(Payout): the hit rate at which flat 1-unit stakes break even.
    return stats.assign(breakeven_rate=1 / stats["payout"], roi=stats["units"] / stats["n"])


def by_split(offers: pd.DataFrame) -> pd.DataFrame:
    """Realized stats of ``settled_offers`` rows per (split, key, side).

    ``split`` names a grouping and ``key`` the offer's value in it: side (key ``"all"``),
    league, platform, alt_line, payout_band, cell (``League/Market``), model_version (NaN
    reads ``"legacy"``) or quote (``Quote``). ``side`` is the offer's ``Bet``, or on a game line
    the option it names (``Game Outcome``: ``"Under"``, ``"Away"``). No windows or cohorts:
    callers slice first.

    Returns:
        One row per group: ``split``, ``key``, ``side``, ``n``, ``hit_rate``, ``pred_rate``
        and ``book_rate`` (the mean model and book probabilities of the chosen side),
        ``payout`` (mean decimal payout), ``breakeven_rate`` (``n / sum(Payout)``, the hit
        rate at which flat 1-unit stakes break even), ``units`` (profit in 1-unit stakes)
        and ``roi`` (``units / n``).
    """
    split_keys = {
        "side": "all",
        "league": offers["League"],
        "platform": offers["Platform"],
        "alt_line": np.where(offers["Alt Line"].eq(True), "alt", "main"),
        "payout_band": pd.cut(
            offers["Payout"], _PAYOUT_BAND_BINS, labels=_PAYOUT_BAND_LABELS
        ).astype(str),
        "cell": offers["League"] + "/" + offers["Market"],
        "model_version": offers["Model Version"].fillna("legacy"),
        "quote": offers["Quote"],
    }
    side = offers["Bet"]
    if "Game Outcome" in offers:
        # A game line's Bet reads "Over" for "this option hits"; the option it names is its side.
        # Cast first: with no game line in the frame the column is all NaN, a float one.
        option = offers["Game Outcome"].astype("string").str.replace("_", " ").str.capitalize()
        side = side.where(option.isna(), option.astype(object))
    long = offers.assign(Side=side, **split_keys).melt(
        id_vars=["Side", "Hit", "Win Prob", "Market Prob", "Payout", "Unit"],
        value_vars=list(split_keys),
        var_name="split",
        value_name="key",
    )
    return (
        _realized_stats(long.groupby(["split", "key", "Side"]))
        .reset_index()
        .rename(columns={"Side": "side"})
    )


def cohort_summary(offers: pd.DataFrame) -> dict[str, float]:
    """One cohort's realized stats: ``by_split``'s stats over all of ``offers`` at once.

    Keys ``n, hit_rate, pred_rate, book_rate, payout, breakeven_rate, units, roi``; an
    empty cohort reads ``n == 0`` and NaN elsewhere.
    """
    # One group holding every row keeps this on by_split's aggregation; reindexing to it
    # gives an empty cohort its row.
    stats = _realized_stats(offers.groupby(lambda _: "all")).reindex(["all"])
    return stats.fillna({"n": 0}).astype({"n": "int64"}).to_dict("records")[0]


def compute_realized_by_side(history: pd.DataFrame, *, now: datetime | None = None) -> pd.DataFrame:
    """Realized hit rate and ROI per bet side, long over windows, cohorts and splits.

    ``settled_offers(history)`` inside each ``REALIZED_WINDOWS`` trailing window, in cohort
    ``bettable`` (every row) and ``recommended`` (the ``Recommended`` rows), through
    ``by_split``. ``now`` anchors the windows and the ``computed_at`` stamp; it defaults to
    UTC now, stored tz-naive like the live-metrics frame.

    Returns:
        ``REALIZED_BY_SIDE_COLS`` in order, one row per (window_days, cohort, split, key,
        side). Empty, same dtypes, when nothing settles.
    """
    if history.empty:
        return pd.DataFrame(columns=REALIZED_BY_SIDE_COLS).astype(_DTYPES)
    offers = settled_offers(history)
    now_ts = pd.Timestamp(now or datetime.now(UTC)).tz_localize(None)
    frames = []
    for window_days in REALIZED_WINDOWS:
        recent = window(offers, window_days, now_ts)
        for cohort, rows in (("bettable", recent), ("recommended", recent[recent["Recommended"]])):
            frames.append(by_split(rows).assign(window_days=window_days, cohort=cohort))
    out = pd.concat(frames, ignore_index=True).assign(computed_at=now_ts)
    return out[REALIZED_BY_SIDE_COLS].astype(_DTYPES)


def worst_month(offers: pd.DataFrame) -> dict[str, str | float]:
    """The worst calendar month by realized units at the platform payout.

    ``{month, units, n, win_pct}`` for the ``YYYY-MM`` with the lowest summed ``Unit``,
    ties to the earliest month; ``{}`` when nothing settled.
    """
    if offers.empty:
        return {}
    # groupby sorts the YYYY-MM keys, so idxmin keeps the earliest of tied months.
    months = _realized_stats(offers.groupby(pd.to_datetime(offers["Date"]).dt.strftime("%Y-%m")))
    worst = months["units"].idxmin()
    return {
        "month": worst,
        "units": float(months.at[worst, "units"]),
        "n": int(months.at[worst, "n"]),
        "win_pct": float(months.at[worst, "hit_rate"]),
    }


def calibration_summary(offers: pd.DataFrame) -> pd.DataFrame:
    """Reliability rows per (cohort x alt-line split x ``Win Prob`` bin) of settled offers.

    ``Cohort`` is ``"posted"`` (every ``settled_offers`` row) or ``"recommended"``; ``Alt
    Line`` is the bool split, unstamped rows reading main. Each ``CAL_BINS`` bin carries its
    ``Predicted`` mean ``Win Prob``, ``Actual`` hit rate and ``N``. Each split carries its
    ``ECE`` over its binned rows and its ``ROI``, the mean ``Unit`` over every settled row
    in it: a ``Win Prob`` under the first bin edge counts toward ROI but not ECE. A split
    with no binned row is absent.
    """
    split = ["Cohort", "Alt Line"]
    rows = offers[["Win Prob", "Hit", "Unit"]].assign(**{"Alt Line": offers["Alt Line"].eq(True)})
    cohorts = pd.concat(
        [rows.assign(Cohort="posted"), rows[offers["Recommended"]].assign(Cohort="recommended")],
        ignore_index=True,
    )
    table = (
        cohorts.assign(
            Bin=pd.cut(cohorts["Win Prob"], CAL_BINS),
            ROI=cohorts.groupby(split)["Unit"].transform("mean"),
        )
        .groupby([*split, "Bin"], observed=True)
        .agg(
            Predicted=("Win Prob", "mean"),
            Actual=("Hit", "mean"),
            N=("Hit", "size"),
            ROI=("ROI", "first"),
        )
        .reset_index()
    )
    error = table["N"] * (table["Predicted"] - table["Actual"]).abs()
    per_split = table.assign(error=error).groupby(split)
    table["ECE"] = per_split["error"].transform("sum") / per_split["N"].transform("sum")
    return table.assign(Bin=table["Bin"].astype(str))[_CAL_SUMMARY_COLS]
