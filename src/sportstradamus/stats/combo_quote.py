"""A combo market priced as the weighted sum of its components' own book quotes.

``combo_quote`` is the one entry point: the training join
(``Stats.resolve_player_market_odds``) and the serving second pass
(``model.book_quotes``) both hand it the league's ``Stats`` object, whose hooks
(``_fantasy_combo_spec``, ``_combo_bernoulli_p``) name each market's components.
"""

import dataclasses
from collections.abc import Callable
from functools import partial

import numpy as np

from sportstradamus.helpers import LazyArchive, book_weights, combo_props, stat_cv, stat_dist
from sportstradamus.helpers.combined_markets import (
    ComboComponent,
    combo_sum_quote,
    load_same_player_rho,
)
from sportstradamus.helpers.training_quotes import (
    COMBO_SUM_SOURCE,
    DERIVED,
    DFS_PLATFORM_BOOKS,
    DIRECT_SOURCES,
    TrainingQuote,
    archive_ev_is_runaway,
    quote_pricing_params,
    resolve_training_quote,
)

# Deferred like every module the dashboard can import: see LazyArchive in helpers/archive.py.
archive = LazyArchive()


@dataclasses.dataclass(frozen=True)
class ComboSpec:
    """Pure config for one derived market: no instance data access at build time."""

    marginals: tuple[tuple[str, float], ...]  # book-quoted components: (submarket, weight)
    sampled: tuple[str, ...] = ()  # book-quoted, weight-0 (post-visible only)
    bernoulli: tuple[tuple[str, float], ...] = ()  # (name, weight); p via Stats._combo_bernoulli_p
    assumable: frozenset[str] = frozenset()  # marginals allowed to fall back to a trailing rate
    post_builder: Callable | None = None  # (stats_obj, player, date) -> post fn | None
    analytics: tuple[str, ...] = ()  # provenance labels (e.g. "hit_shares", "win_map", "hbp")


# A sum still counts as a book quote while at most a quarter of its component markets are
# carried by `_assumed_component` rather than priced. Past that the book information
# no longer dominates and the result is a model, which belongs to the component-model blend
# lane and its scorecard, not to this layer's quote ladder.
_MAX_ASSUMED_COMPONENT_SHARE: float = 0.25


def _relocated_under_prob(under_prob: Callable, shift: float, line: float) -> float:
    """The component sum's CDF moved to a new location: ``F_new(x) = F(x - shift)``."""
    return under_prob(line - shift)


def _assumed_component(stat_data, market: str, weight: float, player: str) -> ComboComponent | None:
    """An unquoted component carried as the player's own trailing rate.

    Rare stats (MLB ``stolen bases``) are priced on a minority of the board,
    and under all-or-nothing admission one missing quote rejects the whole
    player. The substitute is the player's trailing *frequency*, not a point
    mass at its mean: a scaled Bernoulli whose ``p`` is the share of trailing
    games recording the stat and whose weight is rescaled by ``rate / p``, so
    ``E[term] == weight * rate`` exactly while the term keeps a real spread.

    Measured on MLB hitter fantasy over the 1345 player-gamedays where a
    sportsbook *did* price stolen bases, so every arm is paired against the
    real quote: PIT KS 0.0670 real / **0.0540** Bernoulli / 0.1115
    deterministic offset, PIT mean 0.5047 / 0.5066 / 0.4924. The
    deterministic arm's loss is the lost variance rather than the lost quote,
    which is why this returns a distribution. Per-row disagreement with the
    real quote is -0.085 points on a 9.6-point mean, 0.1% of rows moving more
    than half a point.

    A stand-in never displaces a real quote: the books see more than the
    gamelog does, so this runs only where no sportsbook priced the component,
    and ``_MAX_ASSUMED_COMPONENT_SHARE`` bounds how much of a spec it may carry.

    ``None`` when the player never recorded the stat in the trailing window --
    a zero contribution, which the sum expresses by omitting the component.
    """
    games = stat_data.short_gamelog
    games = games[games[stat_data.log_strings["player"]] == player][market]
    p = float((games >= 1).mean()) if not games.empty else 0.0
    if p <= 0:
        return None
    return ComboComponent(market, float(weight) * float(games.mean()) / p, p, "Bernoulli", 0.0)


def _book_mean_shift(league: str, combo, market: str, combo_inputs: dict, player: str) -> float:
    """Half the distance from the component-sum mean to the market's own quoted mean.

    A fantasy spec is an *approximation* of the platform's settlement formula —
    proxied components, terms no book quotes — so the component sum carries a
    residual the market's own line does not, and the market's line carries one
    the sum does not. Averaging the two halves both residuals. Measured on MLB hitter
    fantasy (n=1345, quotes read at first pitch), against the same NORTA shape:
    PIT KS 0.221 component-sum / 0.072 book-only / **0.067 averaged**, PIT mean
    0.435 / 0.521 / **0.505**, mean |claimed-hit| over +/-1.5 sd offset lines
    0.024 / 0.022 / **0.012**.

    Simple ``combo_props`` sums are excluded because their spec is *exact*, so
    the sum is already unbiased and averaging only pulls it off centre: the
    component sum wins PIT KS on all five graded simple combos (WNBA PRA/RA/PR/PA,
    MLB hits+runs+rbi) against this blend.

    The market's own quote is admitted from any book including the DFS platforms,
    unlike a component quote. On a fantasy market the platform's posted line is
    the only quote in existence and it is a projection; the even-money price
    beside it is not, and the ``book_direct`` inversion reads the line.
    """
    rows, legacy_line = combo_inputs.get(player, ([], None))
    dist = stat_dist.get(league, {}).get(market, "Gamma")
    cv = stat_cv.get(league, {}).get(market, 1)
    quote = resolve_training_quote(
        rows,
        legacy_line=legacy_line,
        fallback_line=0.0,
        fallback_ev=None,
        dist=dist,
        cv=cv,
        weights=book_weights.get(league, {}).get(market, {}),
    )
    if quote.source not in DIRECT_SOURCES:
        return 0.0
    book_mean = quote_pricing_params(quote, league, market, dist, cv).mean
    return 0.5 * (book_mean - combo.mean)


def combo_quote(
    stat_data, market, players, date, at, lines=None, *, levelled=False
) -> dict[str, TrainingQuote]:
    """Price a combo market as an honest weighted component sum, per player.

    Resolves each spec component's own modal-line book quote — one batched
    ``archive.get_training_quote_inputs`` call per distinct submarket — and
    prices the weighted sum through the NORTA kernel
    (``helpers.combined_markets``). Admission is strict: every marginal and
    sampled component must resolve a direct source (``DIRECT_SOURCES``) off at least
    one real sportsbook, and every Bernoulli p must be a finite open-interval
    probability, else the player is omitted entirely — never a mix of real
    and fabricated components. A spec may name components as ``assumable``,
    which the books price too rarely to reject a whole player over: those
    fall back to ``_assumed_component`` and are named in ``synthetic_reason``.
    A real quote always wins over the fallback, and no more than
    ``_MAX_ASSUMED_COMPONENT_SHARE`` of a spec's component markets may be
    carried that way — past it the player is omitted like any other
    inadmissible row.
    A registered ``combo_props`` market prices every player off one simple
    sum; a fantasy market takes its spec per player from
    ``Stats._fantasy_combo_spec``, so NFL's one all-position market can carry a
    different component list per position. Submarket fetches are batched over
    the union of the specs in play. A fantasy sum is then relocated halfway to
    the market's own quoted mean where one exists (``_book_mean_shift``); the
    shape is the component sum's either way.
    The combo line is ``lines[player]`` when a mapping is given, else the
    combo market's own archived reference line; no positive line, no quote,
    and none for an archived line the component sum dwarfs.
    Component inversions pass ``gate=None``: this layer's book-quote
    convention is ungated end to end (see ``_authentic_quote``), and a
    population zero-gate on top of an ungated inversion would break
    ``decode(invert(p)) == p`` at the component's own quote line.
    ``levelled`` is the training read; serving prices the live board as stored.
    """
    # style: allow-complexity — one strict-admission-and-pricing pass per player;
    # extracting the admission loop from the quote build would scatter one policy.
    simple = market in combo_props
    if simple:
        simple_sum = ComboSpec(marginals=tuple((m, 1.0) for m in combo_props[market]))
        specs = dict.fromkeys(players, simple_sum)
    else:
        specs = {p: stat_data._fantasy_combo_spec(market, p) for p in players}
        specs = {p: s for p, s in specs.items() if s is not None}
    if not specs:
        return {}

    players = list(specs)
    submarkets = {
        sub
        for spec in specs.values()
        for sub in [name for name, _ in spec.marginals] + list(spec.sampled)
    }
    sub_cfg = {
        sub: (
            stat_dist.get(stat_data.league, {}).get(sub, "Gamma"),
            stat_cv.get(stat_data.league, {}).get(sub, 1),
            book_weights.get(stat_data.league, {}).get(sub, {}),
        )
        for sub in submarkets
    }
    inputs = {
        sub: archive.get_training_quote_inputs(
            stat_data.league, sub, date, players, at=at, levelled=levelled
        )
        for sub in sub_cfg
    }
    combo_inputs = (
        {}
        if simple and lines is not None
        else archive.get_training_quote_inputs(
            stat_data.league, market, date, players, at=at, levelled=levelled
        )
    )
    lines_are_archived = lines is None
    if lines_are_archived:
        lines = {player: combo_inputs.get(player, ([], None))[1] for player in players}
    rho = load_same_player_rho(stat_data.league)

    quotes: dict[str, TrainingQuote] = {}
    for player in players:
        line = lines.get(player)
        if line is None or not np.isfinite(line) or float(line) <= 0:
            continue
        spec = specs[player]
        slots = list(spec.marginals) + [(sub, 0.0) for sub in spec.sampled]
        components, component_quotes, assumed = [], [], []
        admitted = True
        for sub, weight in slots:
            sub_dist, sub_cv, sub_weights = sub_cfg[sub]
            rows, legacy_line = inputs[sub].get(player, ([], None))
            quote = resolve_training_quote(
                rows,
                legacy_line=legacy_line,
                fallback_line=0.0,
                fallback_ev=None,
                dist=sub_dist,
                cv=sub_cv,
                weights=sub_weights,
            )
            # A component priced only by pick'em platforms carries their even-money
            # anchor, not a price: MLB stolen bases archive 100% at under 0.50 where
            # the sportsbooks quote 0.86 and the market settles under 0.90. The sum
            # weights that mean by 4, so one platform-only component moves the combo
            # further than every honest one together.
            if quote.source not in DIRECT_SOURCES or not any(
                book not in DFS_PLATFORM_BOOKS for book in quote.books
            ):
                if sub not in spec.assumable:
                    admitted = False
                    break
                stand_in = _assumed_component(stat_data, sub, weight, player)
                if stand_in is not None:
                    components.append(stand_in)
                assumed.append(sub)
                continue
            mean, sigma, skew, phi, r = quote_pricing_params(
                quote, stat_data.league, sub, sub_dist, sub_cv
            )
            components.append(
                ComboComponent(
                    sub,
                    float(weight),
                    mean,
                    sub_dist,
                    sub_cv,
                    sigma=sigma,
                    skew=skew,
                    phi=phi,
                    r=r,
                )
            )
            component_quotes.append(quote)
        if admitted:
            for name, weight in spec.bernoulli:
                p = stat_data._combo_bernoulli_p(name, player, date)
                if not (np.isfinite(p) and 0.0 < p < 1.0):
                    admitted = False
                    break
                components.append(ComboComponent(name, float(weight), float(p), "Bernoulli", 0.0))
        n_components = len(spec.marginals) + len(spec.sampled) + len(spec.bernoulli)
        if not admitted or len(assumed) > _MAX_ASSUMED_COMPONENT_SHARE * n_components:
            continue
        post = spec.post_builder(stat_data, player, date) if spec.post_builder else None
        combo = combo_sum_quote(components, rho, post=post)
        shift = (
            0.0
            if simple
            else _book_mean_shift(stat_data.league, combo, market, combo_inputs, player)
        )
        # An archived combo line the component sum dwarfs is some other market's
        # line (NFL "qb yards" 6.5 under a 239-yard passing + rushing sum). The
        # pair is the runaway EV the matrix audit rejects, so it earns no quote.
        if lines_are_archived and archive_ev_is_runaway(combo.mean + shift, line):
            continue
        under_prob_at = (
            partial(_relocated_under_prob, combo.under_prob, shift) if shift else combo.under_prob
        )
        observed = [q.observed_at for q in component_quotes if q.observed_at is not None]
        weakest = min(
            component_quotes,
            key=lambda q: sum(book not in DFS_PLATFORM_BOOKS for book in q.books),
        )
        reason = "component_sum"
        if spec.analytics:
            reason += "+" + ",".join(spec.analytics)
        if assumed:
            reason += "+assumed:" + ",".join(assumed)
        if shift:
            reason += "+book_mean"
        quotes[player] = TrainingQuote(
            line=float(line),
            over_probability=1.0 - under_prob_at(float(line)),
            ev=combo.mean + shift,
            source=COMBO_SUM_SOURCE,
            authenticity=DERIVED,
            synthetic_reason=reason,
            observed_at=min(observed, default=None),
            book_count=min(q.book_count for q in component_quotes),
            books=weakest.books,
            sum_sd=combo.sd,
            under_prob_at=under_prob_at,
        )
    return quotes
