"""Beam-search parlay enumeration and push-aware EV evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from operator import itemgetter

import numpy as np
from tqdm import tqdm

from sportstradamus.helpers import cell_market, no_vig_odds, sleeper_payouts, stat_map
from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.joint import pair_joint, parlay_payout_prob, psd_or_none
from sportstradamus.prediction.mixed_entries import all_hit_probability
from sportstradamus.prediction.payouts import (
    PAYOUT_CLIP_HI,
    PAYOUT_CLIP_LO,
    SLEEPER_FLEX_MIN_SIZE,
    sleeper_flex_payout_curve,
)


@dataclass(frozen=True)
class GameArrays:
    """Per-game leg×leg and per-leg numeric grids for one matchup.

    Built once by ``correlation._build_correlation_matrices`` and consumed
    read-only by correlation-column annotation and parlay beam search.
    """

    C: np.ndarray  # leg×leg correlation
    M: np.ndarray  # leg×leg boost modifier
    EV: np.ndarray  # leg×leg pair value at the lead chance (fitted, else the model's)
    lift: np.ndarray  # leg×leg chance both hit over the independent product, at the lead chance
    p_model: np.ndarray  # Win Prob; a line's Fit Prob, as no model scores a line
    p_fit: np.ndarray  # the EV stamp's Fit Prob; nan on a leg the fit did not price
    p_books: np.ndarray
    p_push: np.ndarray
    boosts: np.ndarray
    opp_boost: np.ndarray  # opposite-side payout multiplier; nan unless Sleeper


@dataclass(frozen=True)
class GameScoringContext:
    """One game's scoring bundle, captured so an arbitrary leg-subset can be priced.

    ``find_correlation`` builds the per-game :class:`GameArrays` ``g`` and the
    payout tables for the beam search; the story-menu generator reuses the same
    objects to score story subsets that beam search never enumerates (it only
    keeps both-team parlays). ``leg_indices`` are positions into ``g``'s matrices
    (the player legs of the game's pool); ``bet_df`` maps the same positions to their
    offer records (``Player``/``Team``/``Market``/``Bet``/``EV``/…). Collected per game
    into the opt-in ``story_sink``; one context per ``(platform, game)``.
    """

    platform: str
    league: str
    game: str
    date: str
    g: GameArrays
    bet_df: dict
    leg_indices: tuple[int, ...]
    full_payouts: dict[int, list[float]]
    payout_base_by_size: dict[int, float]
    max_size: int


# --- Beam-search constants --------------------------------------------------

# Leg sets carried from one entry size to the next. A size's admissible sets can sit hundreds
# deep behind one-team and over-boosted ones (a 250-wide beam priced no six-leg entry on a
# synthetic pool of boosted legs); at this width a game at the pool cap costs about 1.4 s.
_BEAM_WIDTH: int = 1000

# Boost-product gates: drop entries whose modifier product implies hard-banned
# pairs (low) or runaway promo stacking (high).
_MIN_PRODUCT_BOOST: float = 0.7

# Admissible sets exact-priced per entry size, from the head of the beam. Each costs a copula
# call of up to 20 ms, so with no value floor left this is what bounds a game's run time.
_EXACT_PRICED_PER_SIZE: int = 12

# Entries a game keeps per size: the exact-priced sets worth most at the fitted chances.
_KEPT_PER_SIZE: int = 3


def _expand_candidates(candidates, leg_indices, clashes, EV, target_size, k):
    next_candidates = []
    for parlay in candidates:
        last_idx = parlay[-1] if parlay[-1] in leg_indices else -1
        for new_leg in leg_indices:
            if new_leg <= last_idx or not clashes[new_leg].isdisjoint(parlay):
                continue
            extended = (*parlay, new_leg)
            n_pairs = target_size * (target_size - 1) // 2
            ev_prod = np.prod(EV[np.ix_(extended, extended)][np.triu_indices(target_size, 1)])
            next_candidates.append((extended, ev_prod ** (1 / n_pairs)))
    next_candidates.sort(key=lambda x: x[1], reverse=True)
    return [parlay for parlay, _ in next_candidates[:k]]


def _parlay_admissible(bet_id, bet_df, team, opp, M, boosts, bet_size, max_boost):
    legs = [bet_df[i] for i in bet_id]
    sides = team_legs.player_teams(legs)
    covers_team = any(team in side for side in sides)
    covers_opp = any(opp in side for side in sides)
    if not (covers_team and covers_opp and team_legs.lines_allowed(legs)):
        return None
    boost = np.prod(M[np.ix_(bet_id, bet_id)][np.triu_indices(bet_size, 1)]) * np.prod(
        boosts[np.ix_(bet_id)]
    )
    if boost <= _MIN_PRODUCT_BOOST or boost > max_boost:
        return None
    return boost


def leg_market_map(league: str, platform: str) -> dict[str, str]:
    """Each of ``platform``'s market labels mapped to ``league``'s own cell key."""
    return {label: cell_market(league, platform, label) for label in stat_map[platform]}


def resolve_leg_stat(market: str, stat_by_label: dict) -> str:
    """Gamelog stat key for a leg's display ``Market``: the league's own name, ``H2H`` dropped."""
    stripped = market.replace("H2H ", "")
    return stat_by_label.get(stripped, stripped)


def _sleeper_flex_payout(g, bet_id, bet_size, payout_base, p, sig):
    """Price a Sleeper Flex candidate: devig each leg, then K(n,k)/P_devigged.

    boost/M's running-product mechanism does not apply here -- devig already
    consumes the same per-leg multipliers as pricing input, so folding boost
    in on top would double-count that information (sleeper-parity §4b-iv).
    boost=1.0 passed to parlay_payout_prob is an inert signature placeholder.
    """
    boosts_leg = g.boosts[np.ix_(bet_id)]
    devigged_p = np.array(
        [
            no_vig_odds(float(over), float(under))[0]
            for over, under in zip(boosts_leg, g.opp_boost[np.ix_(bet_id)], strict=True)
        ]
    )
    flex_curve = sleeper_flex_payout_curve(devigged_p, sleeper_payouts["flex_k"])
    payout = flex_curve[bet_size][0]
    value = parlay_payout_prob(
        p, np.zeros(bet_size), sig, bet_size, 1.0, payout, flex_curve, payout_base
    )
    return payout, value


def _leg_boost_payout(
    g,
    bet_id,
    bet_size,
    boost,
    payout,
    p,
    sig,
    full_payouts,
    payout_base,
    full_refund_below_size,
):
    """Price a Max/Underdog candidate on its legs' own multipliers and the pair-modifier product."""
    boosts_leg = g.boosts[np.ix_(bet_id)]
    return parlay_payout_prob(
        p,
        g.p_push[np.ix_(bet_id)],
        sig,
        bet_size,
        boosts_leg,
        payout,
        full_payouts,
        payout_base,
        full_refund_below_size=full_refund_below_size,
        # M's pairwise product, passed apart from the per-leg multipliers so a
        # Flex loss tier can rank them. Division is safe: _parlay_admissible
        # already gated boost > _MIN_PRODUCT_BOOST (0.7), so no boosts_leg
        # entry can be zero here without the candidate already rejected.
        pair_modifier=boost / np.prod(boosts_leg),
    )


def _price_parlay(
    g, p, bet_id, boost, sig, payout_base, info, full_payouts, full_refund_below_size
):
    """``(payout, value of a unit staked)`` for one admissible candidate.

    ``p`` is a game-wide chance array (``g.p_fit`` or ``g.p_model``), read at ``bet_id``.
    """
    bet_size = len(bet_id)
    p_legs = p[np.ix_(bet_id)]
    if info["Platform"] == "Sleeper" and bet_size >= SLEEPER_FLEX_MIN_SIZE:
        return _sleeper_flex_payout(g, bet_id, bet_size, payout_base, p_legs, sig)
    payout = np.clip(payout_base * boost, PAYOUT_CLIP_LO, PAYOUT_CLIP_HI)
    value = _leg_boost_payout(
        g,
        bet_id,
        bet_size,
        boost,
        payout,
        p_legs,
        sig,
        full_payouts,
        payout_base,
        full_refund_below_size,
    )
    return payout, value


def _parlay_row(
    g, bet_id, boost, sig, payout_base, payout, ev, model_ev, bet_df, info, stat_by_label
):
    """The board row of one kept entry: its fitted value beside the model's claim."""
    bet_size = len(bet_id)
    p_model, p_books = g.p_model[np.ix_(bet_id)], g.p_books[np.ix_(bet_id)]
    prev_p = np.prod(p_model) * boost * payout_base
    prev_pb = np.prod(p_books) * boost * payout_base
    legs = [
        build_leg(
            {
                **leg,
                "Platform": info["Platform"],
                "Stat": resolve_leg_stat(leg["Market"], stat_by_label),
            }
        )
        for leg in itemgetter(*bet_id)(bet_df)
    ]
    return info | {
        "EV": ev,
        "Model EV": model_ev,
        # The books' price of the entry, approximated: the model's exact value scaled by the
        # ratio of the independent prices at the books' and at the model's chances.
        "Market EV": model_ev / prev_p * prev_pb,
        # Display Boost: the payout-inclusive value, so the column matches the
        # EV that drove ranking.
        "Boost": payout,
        # An entry gets no stake until the entries' money record supports one
        # (docs/handoffs/profit-engine.md 5.3).
        "Rec Bet": 0.0,
        "legs": legs,
        "Bet ID": bet_id,
        "P": prev_p,
        "PB": prev_pb,
        "Bet Size": bet_size,
        "Corr Pairs": tuple(sig[np.triu_indices(bet_size, 1)]),
        "Boost Pairs": tuple(g.M[np.ix_(bet_id, bet_id)][np.triu_indices(bet_size, 1)]),
        "Indep P": float(np.prod(p_model) * payout),
        "Indep PB": float(np.prod(p_books) * payout),
    }


def mixed_entry_candidates(g: GameArrays, bet_df: dict, info: dict, max_size: int) -> list[dict]:
    """Enumerate structurally eligible mixed entries without assuming a payout."""
    lines = [i for i, leg in bet_df.items() if team_legs.pair_market(leg)]
    if not lines:
        return []
    players = sorted(i for i, leg in bet_df.items() if not team_legs.is_line(leg))
    if len(players) < 2:
        return []
    win = g.p_fit * (1 - g.p_push)
    pair_strength = pair_joint(np.clip(win, 1e-6, 1 - 1e-6), g.C)
    clashes = {
        i: {
            j
            for j in bet_df
            if i != j and (g.M[i, j] == 0 or team_legs.same_subject(bet_df[i], bet_df[j]))
        }
        for i in players
    }
    mapped = leg_market_map(info["League"], info["Platform"])
    candidates = [(i,) for i in lines]
    output = []
    for size in range(2, max_size + 1):
        candidates = _expand_candidates(
            candidates, players, clashes, pair_strength, size, _BEAM_WIDTH
        )
        if size >= 3:
            output.extend(_mixed_rows(candidates, g, bet_df, info, mapped, win))
    return output


def _mixed_rows(candidates, g, bet_df, info, mapped, win):
    priced = []
    for indexes in candidates:
        legs = [bet_df[i] for i in indexes]
        if not team_legs.lines_allowed(legs, info["Platform"]):
            continue
        sig = psd_or_none(g.C[np.ix_(indexes, indexes)])
        joint = all_hit_probability(win[np.asarray(indexes)], sig)
        if joint <= 0:
            continue
        priced.append((joint, legs))
        if len(priced) == _EXACT_PRICED_PER_SIZE:
            break

    rows = []
    for joint, legs in sorted(priced, key=itemgetter(0), reverse=True)[:_KEPT_PER_SIZE]:
        rows.append(
            info
            | {
                "Entry Type": "Combo",
                "Joint Prob": joint,
                "Break-even Payout": 1 / joint,
                "Bet Size": len(legs),
                "legs": [
                    build_leg(
                        {
                            **leg,
                            "Platform": info["Platform"],
                            "Stat": resolve_leg_stat(leg["Market"], mapped),
                        }
                    )
                    for leg in legs
                ],
            }
        )
    return rows


def beam_search_parlays(
    idx,
    g,
    payouts,
    full_payouts,
    max_boost,
    bet_df,
    info,
    team,
    opp,
    *,
    full_refund_below_size: int | None = None,
):
    """Build a game's entries: a beam ranks leg sets, the fitted chances price the best.

    Extends leg sets one leg at a time up to ``len(payouts) + 1`` legs, carrying the
    ``_BEAM_WIDTH`` sets of each size with the highest geometric-mean pair value
    (``g.EV``), no two legs of one subject (``team_legs.same_subject``). At each size the
    first ``_EXACT_PRICED_PER_SIZE`` admissible sets of the beam (a player leg of each team,
    each line beside a player of each of its teams, boost product in range) are priced on
    the fitted chances through the copula, and the ``_KEPT_PER_SIZE`` worth most become
    rows. No value floor applies: an entry's rank decides.

    Args:
        idx: DataFrame of candidate legs (filtered from the game DataFrame); every one
            carries a fitted chance.
        g: Per-game leg arrays (correlation/boost matrices, pair-value grid, per-leg
            model/fitted/book/push probabilities and boosts). See :class:`GameArrays`.
        payouts: Search-list payout multipliers (length = max_size - 1),
            indexed by ``bet_size - 2``.
        full_payouts: Per-(size, miss-count) payout curve. Drives push-aware
            EV and the displayed ``Boost`` column.
        max_boost: Max allowed product boost for a parlay.
        bet_df: Dict of leg metadata keyed by DataFrame index.
        info: ``{Game, Date, League, Platform}`` metadata dict.
        team: One of the game's two team abbreviations.
        opp: The other; a parlay must hold a player leg of each.
        full_refund_below_size: Threaded to :func:`payouts.expected_payout_with_pushes`
            — entries at or below this size refund in full on any push
            (Sleeper's 2-pick divergence). ``None`` keeps the generic
            drop-and-reprice rule at every size.

    Returns:
        list[dict]: One row per kept entry, highest ``EV`` first. ``EV`` is the value of
        a unit staked at the fitted chances; ``Model EV`` is the same pricing at the
        model's own chances, a line's its fitted one.
    """
    max_bet_size = len(payouts) + 1
    leg_indices = sorted(i for i in idx.index.to_numpy() if not team_legs.pair_market(bet_df[i]))
    clashes = {
        i: {j for j in leg_indices if j != i and team_legs.same_subject(bet_df[i], bet_df[j])}
        for i in leg_indices
    }
    stat_by_label = leg_market_map(info["League"], info["Platform"])

    candidates = [(i,) for i in leg_indices]
    parlay_rows = []

    for target_size in tqdm(
        range(2, max_bet_size + 1), desc=f"{info['League']}, {team}/{opp} Parlays", leave=False
    ):
        candidates = _expand_candidates(
            candidates, leg_indices, clashes, g.EV, target_size, _BEAM_WIDTH
        )
        payout_base = payouts[target_size - 2]
        if payout_base == 0:
            # A variant's list is zero-padded at the sizes it does not offer.
            continue
        pricing = (payout_base, info, full_payouts, full_refund_below_size)
        priced = []
        for bet_id in candidates:
            boost = _parlay_admissible(
                bet_id, bet_df, team, opp, g.M, g.boosts, target_size, max_boost
            )
            if boost is None:
                continue
            sig = psd_or_none(g.C[np.ix_(bet_id, bet_id)])
            payout, ev = _price_parlay(g, g.p_fit, bet_id, boost, sig, *pricing)
            priced.append((ev, payout, bet_id, boost, sig))
            if len(priced) == _EXACT_PRICED_PER_SIZE:
                break
        priced.sort(key=itemgetter(0), reverse=True)
        for ev, payout, bet_id, boost, sig in priced[:_KEPT_PER_SIZE]:
            _, model_ev = _price_parlay(g, g.p_model, bet_id, boost, sig, *pricing)
            parlay_rows.append(
                _parlay_row(
                    g,
                    bet_id,
                    boost,
                    sig,
                    payout_base,
                    payout,
                    ev,
                    model_ev,
                    bet_df,
                    info,
                    stat_by_label,
                )
            )

    return sorted(parlay_rows, key=itemgetter("EV"), reverse=True)
