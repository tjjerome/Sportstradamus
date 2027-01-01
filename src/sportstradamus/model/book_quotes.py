"""Per-player book quotes for serving: admission, pricing, and the book leg.

Both scoring paths read the same quotes. The model path takes their means as its book
leg (:func:`book_evs_for_players`) and pools them with the model; the book-fallback
path prices the offers off them outright. Admission is shared and deliberately strict —
a DFS platform reposting its own line is not independent support — so neither path can
serve a price the market never made.

A cell whose ``stat_meta`` ``book_leg`` is ``rung`` takes the model path's leg from the
sportsbooks' raw ladder rungs wherever enough of them price the offered line
(:func:`apply_rung_book_leg`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus.helpers import LazyArchive, book_weights, combo_props, get_ev, get_odds
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    COMBO_SUM_SOURCE,
    DFS_PLATFORM_BOOKS,
    TrainingQuote,
    quote_pricing_params,
    resolve_training_quote,
    with_component_sum_shape,
)
from sportstradamus.stats.combo_quote import combo_quote

# LazyArchive defers DuckDB lock acquisition until the first attribute
# access. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()

# X3: a cell whose stat_meta book_leg is helpers.config.RUNG_BOOK_LEG prices its book leg from the
# sportsbooks' raw ladder rungs at the offered line instead of the decoded composite EV
# (docs/ship_gate.md); the rows it re-legs carry this Quote Source.
RUNG_QUOTE_SOURCE = "book_rung"
# Fewer sportsbooks than this at or around the line is one book's opinion, not a market leg.
RUNG_MIN_BOOKS = 2
# Logit interpolation needs a price strictly inside (0, 1).
_RUNG_P_EPS = 1e-3

# A book quote serves only when its same-line cohort holds at least this many real
# sportsbooks. DFS platforms repost (or discount) consensus rather than price
# independently, so a cohort of platforms alone is the platform quoting itself — the
# Sleeper fake-50/50 poisoning vector.
_MIN_FALLBACK_REAL_BOOKS = 1

# Component sums whose components are not fit to quote, so the sum inherits their defect.
# NBA BLK and STL archive a probability that disagrees with their own stored ev at every
# line (+0.17 to +0.27, with 29%/43% of ev NULL); the sum graded claimed 0.141 against a
# realized 0.439. Repairing the components is what lifts this, not a kernel change.
COMBO_SERVE_BLOCKED = frozenset({("NBA", "BLST")})


def book_evs_for_players(
    offer_df: pd.DataFrame,
    league: str,
    market: str,
    dist: str,
    cv: float,
    hist_gate: float,
    date_map: dict,
    stat_data,
    players: pd.Index,
) -> tuple[list[float], list[float], list[TrainingQuote | None]]:
    """Modal-cohort book means and spreads for the model path's book leg.

    Resolves the same admission-gated quotes as the fallback path and inverts each
    at its own cohort line, replacing the old cross-line average of stored per-row
    means (a DFS platform's boundary-line self-quote inverted under a too-narrow
    fitted shape once implied a 2.5-K mean for a 1.1-K batter). A player whose only
    support is the platform's own quote gets NaN: the blend then runs model-only
    and ``offer_records.finalize_records`` prices ``Market Prob`` payout-implied, applying the
    unquoted-disagreement drop.

    The spread is ``cv * mean`` for a single-market quote, which is all that family
    asserts, but a quote carrying a component sum's shape has its own — the kernel
    added the component variances and their correlation, so ``cv * mean`` would
    substitute the composite cell's generic dispersion for a computed quantity.

    Returns:
        ``(means, sds, quotes)``, each aligned with ``players``. ``quotes`` holds the
        quote each mean was inverted from, ``None`` where the mean is NaN.
    """
    servable = servable_fallback_quotes(offer_df, league, market, date_map, stat_data, dist, cv)
    quotes = [servable.get(player) for player in players]
    gate = None if dist == "SkewNormal" else hist_gate or None
    means, sds = [], []
    for quote in quotes:
        if quote is None:
            means.append(np.nan)
            sds.append(np.nan)
            continue
        mean = quote_pricing_params(quote, league, market, dist, cv, gate=gate).mean
        means.append(mean)
        sds.append(quote.sum_sd if quote.sum_sd is not None else cv * mean)
    return means, sds, quotes


def _has_serving_support(quote: TrainingQuote) -> bool:
    """Whether a quote rests on evidence independent of the platform offering the leg.

    A direct cohort quote needs a real sportsbook in it; a component sum already
    demanded one behind every component to exist at all. Everything else — synthetic
    anchors, ev-inversions, DFS-only cohorts — is the platform quoting itself back.
    """
    if quote.source == COMBO_SUM_SOURCE:
        return True
    real_books = sum(book not in DFS_PLATFORM_BOOKS for book in quote.books)
    return quote.source == "book_direct" and real_books >= _MIN_FALLBACK_REAL_BOOKS


def servable_fallback_quotes(
    offer_df: pd.DataFrame,
    league: str,
    market: str,
    date_map: dict,
    stat_data,
    dist: str,
    cv: float,
) -> dict[str, TrainingQuote]:
    """Resolve per-player book quotes; keep only the ones with independent support.

    Mirrors the training-side consumer (``Stats.resolve_player_market_odds``): one
    modal-line cohort quote per player from :func:`resolve_training_quote`, then a
    second pass on the ``combo_props`` sums that prices the market as a weighted
    component sum through :func:`stats.combo_quote.combo_quote`. A quote serves when a real
    sportsbook (non-DFS) sits in its same-line cohort, or when it is a component sum —
    whose own admission already demands a sportsbook behind every component. Pure
    ev-inversions and synthetic quotes never serve: a DFS platform reposting (or
    discounting) a line is not independent support.

    The second pass covers every player, not just the unquoted ones, because the two
    quotes carry different things. Where the book priced the composite it keeps its
    own line, probability and mean, and takes only the sum's shape
    (:func:`with_component_sum_shape`) — a single quoted pair says nothing about any
    other offered line, and on this board a tenth of served legs are priced off the
    quote line. Where it did not, the sum is the whole quote.

    Only the simple ``combo_props`` sums take the second pass. Fantasy-score markets
    build a mean from up to 8 weighted components and stay no-served pending their own
    graded verdict; ``COMBO_SERVE_BLOCKED`` carries the sums whose components are
    themselves unfit to quote.
    """
    weights = book_weights.get(league, {}).get(market, {})
    first_lines = offer_df["Line"].groupby(level=0).first()
    players_by_date: dict[str, list[str]] = {}
    for player in offer_df.index.unique():
        players_by_date.setdefault(date_map.get(player, ""), []).append(player)
    combo_servable = market in combo_props and (league, market) not in COMBO_SERVE_BLOCKED

    quotes: dict[str, TrainingQuote] = {}
    for date, players in players_by_date.items():
        quote_inputs = archive.get_training_quote_inputs(league, market, date, players)
        for player in players:
            rows, legacy_line = quote_inputs.get(player, ([], None))
            quotes[player] = resolve_training_quote(
                rows,
                fallback_ev=None,
                legacy_line=legacy_line,
                # Serving has no Avg10 to mirror base.py's fallback anchor; the
                # player's own offered line anchors the inversion instead.
                fallback_line=max(float(first_lines[player]), 0.5),
                dist=dist,
                cv=cv,
                weights=weights,
            )
        if not combo_servable:
            continue
        # Anchored on the book's own line where it quoted one, so the sum's shape is
        # fitted around the real price rather than replacing it; on the offered line
        # otherwise, where there is no price to preserve.
        lines = {
            player: quotes[player].line
            if quotes[player].source == "book_direct"
            else float(first_lines[player])
            for player in players
        }
        for player, combo in combo_quote(
            stat_data, market, players, date, None, lines=lines
        ).items():
            # Only a direct cohort quote is worth anchoring to. Every other rung's
            # probability is an inversion of a stored ``ev``, which is that quote's
            # gated derivative rather than a native price — untrustworthy enough that
            # `_has_serving_support` refuses to serve it, so anchoring the sum on it
            # would be worse than the sum alone.
            book = quotes[player]
            quotes[player] = (
                with_component_sum_shape(book, combo) if book.source == "book_direct" else combo
            )

    return {player: quote for player, quote in quotes.items() if _has_serving_support(quote)}


def price_offers_at_quotes(
    offer_df: pd.DataFrame,
    quotes: dict[str, TrainingQuote],
    league: str,
    market: str,
    dist: str,
    cv: float,
    step: float,
) -> None:
    """Set ``Market Projection`` and the ``Market EV`` over-probability in place.

    Every offered line for a player is decoded from the one quote-implied mean with
    the same fitted shape (``sigma``/``skew`` or ``phi``) used to invert it, so an
    offer at the quote line reproduces the cohort probability exactly and alternate
    lines price off the same distribution rather than a cross-line average.

    A quote carrying a component sum's shape instead prices every line off that CDF,
    which is the whole reason the kernel exists: the composite cell's marginal family
    has one generic ``cv`` and no component dispersions, and grading the two across
    ±1.5 sd offset lines put the sum ahead on 9 of 10 markets. Its own quoted line is
    unaffected either way — the shape was anchored there.

    Records the distribution it read in place too, so a record can redraw it: ``Book Base
    Mean`` is the quote's mean, ``Book Param`` and ``Book Skew`` the fitted shape passed to
    ``get_odds`` (NaN where ``cv`` set it). The read is ungated, so it sets no ``Book Gate``. A
    component sum's row read no single family: its quote's mean stands in, with no shape.
    """
    combo_cdfs = {p: q.under_prob_at for p, q in quotes.items() if q.under_prob_at is not None}
    priced = {p: quote_pricing_params(q, league, market, dist, cv) for p, q in quotes.items()}
    offer_df["Market Projection"] = offer_df.index.map({p: v.mean for p, v in priced.items()})
    shape_kwargs = {}
    if dist == "SkewNormal":
        shape_kwargs = {
            "sigma": offer_df.index.map({p: v.sigma for p, v in priced.items()}).to_numpy(float),
            "skew_alpha": offer_df.index.map({p: v.skew for p, v in priced.items()}).to_numpy(
                float
            ),
        }
    elif dist == "DPO" and any(v.phi is not None for v in priced.values()):
        shape_kwargs = {
            "phi": offer_df.index.map({p: v.phi for p, v in priced.items()}).to_numpy(float)
        }
    elif dist in ("NegBin", "ZINB") and any(v.r is not None for v in priced.values()):
        shape_kwargs = {
            "r": offer_df.index.map({p: v.r for p, v in priced.items()}).to_numpy(float)
        }
    lines = offer_df["Line"].to_numpy(dtype=float)
    # A component sum carries no fitted shape: left in the batch, its NaN phi leaves the Double
    # Poisson grid no span and sinks the whole market (NBA RA, 11-16).
    marginal = ~offer_df.index.isin(list(combo_cdfs))
    over = np.empty(len(offer_df))
    if marginal.any():
        over[marginal] = 1 - get_odds(
            lines[marginal],
            offer_df["Market Projection"].to_numpy(dtype=float)[marginal],
            dist,
            cv=cv,
            step=step,
            **{name: values[marginal] for name, values in shape_kwargs.items()},
        )
    over[~marginal] = [
        1.0 - combo_cdfs[player](line)
        for player, line in zip(offer_df.index[~marginal], lines[~marginal], strict=True)
    ]
    offer_df["Market EV"] = over
    offer_df["Book Base Mean"] = offer_df["Market Projection"]
    param = shape_kwargs.get("sigma", shape_kwargs.get("phi", shape_kwargs.get("r")))
    skew = shape_kwargs.get("skew_alpha")
    offer_df["Book Param"] = np.nan if param is None else np.where(marginal, param, np.nan)
    offer_df["Book Skew"] = np.nan if skew is None else np.where(marginal, skew, np.nan)


def annotate_quote_provenance(frame: pd.DataFrame, quotes: Sequence[TrainingQuote | None]) -> None:
    """Record which book quote backed each row, in place and row-aligned with ``quotes``.

    The columns let a served leg be traced to its quote (cohort or component sum, how many
    books, what line, how fresh). Two scoring steps read them, both in
    ``model_prob.served_over_and_push``: the model path anchors an offer off an authentic
    quote's ``Quote Line`` at the price it serves there, and a pickle's ``book_pull`` pulls an
    authentic row's price toward the book's. ``None`` marks a row no servable quote backed,
    the model path's model-only blend, and leaves its columns None/NaN/NaT.
    """
    frame["Quote Source"] = [q.source if q else None for q in quotes]
    frame["Quote Authenticity"] = [q.authenticity if q else None for q in quotes]
    frame["Quote Books"] = [float(q.book_count) if q else np.nan for q in quotes]
    frame["Quote Line"] = [q.line if q else np.nan for q in quotes]
    frame["Quote Observed At"] = pd.to_datetime([q.observed_at if q else None for q in quotes])


def rung_book_leg(rungs: pd.DataFrame, line: float) -> tuple[float, int]:
    """The sportsbooks' mean over-probability at ``line`` from their rungs, and how many priced it.

    ``rungs`` is one player's ``Archive.get_ladder_rungs`` frame (``book``, ``line``, ``p_over``).
    Per book: the rung at the line is its price; otherwise the nearest rungs below and above
    interpolate on the logit scale; a ladder whose price does not fall with the line is stale and
    skipped; a book with no bracket says nothing. NaN below ``RUNG_MIN_BOOKS`` books.
    """
    legs = []
    for _, book in rungs.groupby("book"):
        exact = book.loc[book["line"] == line, "p_over"]
        if not exact.empty:
            legs.append(float(exact.iloc[0]))
            continue
        below, above = book[book["line"] < line], book[book["line"] > line]
        if below.empty or above.empty:
            continue
        lo, hi = below.loc[below["line"].idxmax()], above.loc[above["line"].idxmin()]
        if hi["p_over"] >= lo["p_over"]:
            continue
        p_lo, p_hi = np.clip([lo["p_over"], hi["p_over"]], _RUNG_P_EPS, 1 - _RUNG_P_EPS)
        frac = (line - lo["line"]) / (hi["line"] - lo["line"])
        legs.append(float(expit(logit(p_lo) + frac * (logit(p_hi) - logit(p_lo)))))
    if len(legs) < RUNG_MIN_BOOKS:
        return np.nan, len(legs)
    return float(np.mean(legs)), len(legs)


def rung_book_legs(
    offer_df: pd.DataFrame, league: str, market: str, date_map: dict[str, str]
) -> pd.DataFrame:
    """Each offer's rung leg at its line: ``p_over``, ``n_books`` and ``observed_at``.

    ``p_over`` is NaN below ``RUNG_MIN_BOOKS`` books; ``observed_at`` is the newest poll stamp on
    the player's ladder. One ladder read per game date on the slate, each sportsbook's latest poll;
    the DFS boards never count. Positional over the ``Player`` and ``Line`` columns, returned on
    the frame's index.
    """
    players, lines = offer_df["Player"].to_numpy(), offer_df["Line"].to_numpy(float)
    dates = np.array([date_map.get(player) for player in players], dtype=object)
    p_over, n_books = np.full(len(offer_df), np.nan), np.zeros(len(offer_df), dtype=int)
    observed_at = [pd.NaT] * len(offer_df)
    for day in sorted(set(dates) - {None}):
        positions = np.flatnonzero(dates == day)
        rungs = archive.get_ladder_rungs(
            league, market, day, sorted(set(players[positions])), exclude_books=DFS_PLATFORM_BOOKS
        )
        # As pairs first: dict() reads a bare groupby's ``keys`` (the "entity" string) as a
        # mapping's and fails.
        by_player = dict(tuple(rungs.groupby("entity")))
        for pos in positions:
            player_rungs = by_player.get(players[pos])
            if player_rungs is not None:
                p_over[pos], n_books[pos] = rung_book_leg(player_rungs, lines[pos])
                observed_at[pos] = player_rungs["observed_at"].max()
    return pd.DataFrame(
        {"p_over": p_over, "n_books": n_books, "observed_at": pd.to_datetime(observed_at)},
        index=offer_df.index,
    )


def apply_rung_book_leg(
    offer_df: pd.DataFrame,
    league: str,
    market: str,
    dist: str,
    cv: float,
    hist_gate: float,
    date_map: dict[str, str],
) -> int:
    """Re-leg the book side from the sportsbooks' rungs where enough books price the offered line.

    On a qualified row ``Market EV`` becomes the rungs' over-probability and ``Market Projection``
    the mean that decodes back to it under the blend's own book leg (``get_ev`` at the family's
    constant-CV default shape, the one ``fused_loc`` assumes for the book side), so the blend and
    the record read one price. A hurdle count cell (``ZINB`` with a historical gate) prices only
    its 0.5 line: one rung is one equation, so the base mean stays the model's own
    (``Projection``, sanitized, pre-blend) and the rung's P(0) is solved into a per-row
    ``Book Gate`` (clipped to [0, 1]) that ``fused_loc`` pools with the model gate; every other row
    keeps ``hist_gate`` there. The quote provenance columns follow the rung (an authentic
    sportsbook price at the offered line, stamped at the ladder's newest poll), so the record
    never carries the replaced quote's line or freshness on a ``book_rung`` row. The rungs'
    price is no single family's read, so a re-legged row's ``Book Base Mean`` is that mean, a
    stand-in at the cv default with no ``Book Param`` or ``Book Skew``. Edits ``offer_df`` in
    place; returns the number of re-legged rows.
    """
    legs = rung_book_legs(offer_df, league, market, date_map)
    priced = legs["p_over"].notna()
    hurdle = dist == "ZINB" and hist_gate > 0
    if hurdle:
        priced &= offer_df["Line"].eq(0.5)
        offer_df["Book Gate"] = hist_gate
    if not priced.any():
        return 0
    p_over = legs.loc[priced, "p_over"].to_numpy(float)
    if hurdle:
        base = offer_df.loc[priced, "Projection"].to_numpy(float)
        # NegBin P(0): get_odds reads cv == 1 with no r as Poisson, but only an uncalibrated cell
        # has cv exactly 1.0 and such a cell serves no model.
        r = 1 / cv
        zero_base = (r / (r + base)) ** r
        # A base mean of 0 has no mass above 0 for a gate to scale: that row keeps the cell's.
        book_gate = np.full_like(p_over, hist_gate)
        np.divide(1 - p_over - zero_base, 1 - zero_base, out=book_gate, where=zero_base < 1)
        offer_df.loc[priced, "Book Gate"] = np.clip(book_gate, 0, 1)
        offer_df.loc[priced, "Market Projection"] = base
    else:
        lines = offer_df.loc[priced, "Line"].to_numpy(float)
        offer_df.loc[priced, "Market Projection"] = [
            get_ev(line, 1 - p, cv, dist) for line, p in zip(lines, p_over, strict=True)
        ]
    offer_df.loc[priced, "Market EV"] = p_over
    offer_df.loc[priced, "Book Base Mean"] = offer_df.loc[priced, "Market Projection"]
    offer_df.loc[priced, ["Book Param", "Book Skew"]] = np.nan
    offer_df.loc[priced, "Quote Source"] = RUNG_QUOTE_SOURCE
    offer_df.loc[priced, "Quote Authenticity"] = AUTHENTIC
    offer_df.loc[priced, "Quote Books"] = legs.loc[priced, "n_books"].to_numpy(float)
    offer_df.loc[priced, "Quote Line"] = offer_df.loc[priced, "Line"]
    offer_df.loc[priced, "Quote Observed At"] = legs.loc[priced, "observed_at"]
    return int(priced.sum())
