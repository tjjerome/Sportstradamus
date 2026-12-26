"""Price a user slip using one game-correlation block per matchup.

The Board retains the offers' fitted and claimed probabilities separately. Both
are priced against the same entry tiers, with model value omitted on game lines.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import combinations

import numpy as np
import pandas as pd

from sportstradamus.leg_schema import build_leg, leg_label
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.entry_pricing import entry_tiers, expected_entry
from sportstradamus.prediction.joint import psd_or_none
from sportstradamus.prediction.mixed_entries import (
    MixedQuote,
    all_hit_probability,
    quoted_value,
    underdog_quote,
)
from sportstradamus.prediction.payouts import POWER_MAX_SIZE, UNDERDOG_FLEX_CAP
from sportstradamus.prediction.stories.context import GameCtx
from sportstradamus.prediction.stories.engine import thesis_variants
from sportstradamus.prediction.stories.legs import enrich_legs, offer_index
from sportstradamus.prediction.team_legs import corr_key
from sportstradamus.strategies.kelly import fractional_kelly_stake

# norm.ppf blows up at the open-interval ends; clip win probs just inside.
_PROB_EPS: float = 1e-6

# Astrolabe crown reference maxima — fixed shared axis scale, spec §4.4c.
_CROWN_WIN: float = 0.50
_CROWN_EV: float = 0.10
_CROWN_EV_MIN: float = -0.15
_CROWN_KELLY: float = 0.03

# Game -> frozenset of a leg pair's two ``corr_key`` keys -> that pair's ρ or payout modifier.
PairValues = Mapping[str, Mapping[frozenset, float]]

# current_pair_modifiers sentinel: this value means the platform refuses the pair
# outright, not just downweights it.
REFUSED_MODIFIER: float = 0.0


@dataclass(frozen=True)
class SlipScore:
    """Live pricing of one user slip (≤6 legs).

    ``ev``, ``indep_p`` and ``joint_p`` read the legs' fitted chances and are ``None`` on a
    slip holding a leg the fit did not price; ``model_ev`` is the same pricing on the
    model's claimed chances, ``None`` on a slip holding a leg no model prices (a line).
    """

    ev: float | None  # fitted expected payout per $1 (push/flex-aware): the lead number
    indep_p: float | None  # fitted independent all-hit joint, ∏ per-leg p
    joint_p: float | None  # fitted correlation-adjusted all-hit joint (Gaussian copula)
    payout: float  # payout multiplier per $1 staked
    model_ev: float | None  # the model's claim: the same pricing on each leg's win_prob
    bet_size: int
    play_type: str  # Power | Max | Flex
    stake: Decimal  # fractional-Kelly stake on ev, in dollars; 0 on an unpriced slip
    payout_approximate: bool
    pair_mods: tuple[tuple[int, int, float], ...] = ()  # (i, j, modifier) per pair on record

    quote: MixedQuote | None = None
    tiers: tuple[float, ...] = ()

    @property
    def banned(self) -> bool:
        """Whether the platform refuses a pair on the slip (a 0.0 modifier)."""
        return any(modifier == REFUSED_MODIFIER for _, _, modifier in self.pair_mods)

    @property
    def lockable(self) -> bool:
        """A mixed entry needs a quote, entered or estimated; player slips use their schedule."""
        return (
            not self.banned
            and self.payout > 0
            and (self.play_type != "Combo" or self.quote is not None)
        )


def _chances(legs: Sequence[Mapping], field: str) -> np.ndarray | None:
    """The legs' ``field`` win chances clipped inside (0, 1); ``None`` if a leg has none."""
    if any(leg[field] is None for leg in legs):
        return None
    return np.clip([float(leg[field]) for leg in legs], _PROB_EPS, 1 - _PROB_EPS)


def _unpriced(legs, platform, push, fit, claim, mods):
    n = len(legs)
    indep_p = None if fit is None else float(np.prod(fit * (1 - push)))
    play_type = play_type_for(platform, n)
    return SlipScore(
        ev=None if fit is None else 0.0,
        indep_p=indep_p,
        joint_p=indep_p,
        payout=0.0,
        model_ev=None if claim is None else 0.0,
        bet_size=n,
        play_type=play_type,
        stake=Decimal("0"),
        payout_approximate=play_type == "Flex"
        and (platform == "Sleeper" or any(leg["boost"] != 1 for leg in legs)),
        pair_mods=tuple(_same_game_pairs(legs, mods.get(platform, {}))),
    )


def score_slip(
    legs: Sequence[Mapping],
    ctxs: Mapping[str, GameCtx],
    mods: Mapping[str, PairValues],
    *,
    platform: str,
    bankroll: Decimal,
    shrinkage: float = 1.0,
    mixed_quote: MixedQuote | None = None,
    payout_tiers: tuple[float, ...] | None = None,
) -> SlipScore:
    """Price a user slip by reusing the parlay copula scorer.

    ``legs`` are canonical structured legs (``sportstradamus.leg_schema.LEG_FIELDS``);
    ``ctxs`` is the per-game context map, whose ``rho`` the copula reads, and ``mods``
    the per-platform pair modifiers ``modifier_map`` indexes. A slip holding a pair
    ``platform`` refuses scores zero. Explicit payout tiers include every modifier.
    """
    if any(map(team_legs.pair_market, legs)):
        return _score_mixed(legs, ctxs, mods.get(platform, {}), platform, mixed_quote)
    n = len(legs)
    claim, fit = _chances(legs, "win_prob"), _chances(legs, "fit_prob")
    push = np.array([float(leg.get("push_prob") or 0.0) for leg in legs])
    zero = _unpriced(legs, platform, push, fit, claim, mods)
    if zero.banned or not 2 <= n <= UNDERDOG_FLEX_CAP:
        return zero
    sig = psd_or_none(_block_diagonal_sig(legs, ctxs))
    modifier = float(np.prod([m for _, _, m in zero.pair_mods]))
    flex = zero.play_type == "Flex"
    tiers = (
        entry_tiers(legs, platform, modifier, flex=flex) if payout_tiers is None else payout_tiers
    )
    joint = None if fit is None else all_hit_probability(fit * (1 - push), sig)
    if not tiers:
        return replace(zero, ev=None, model_ev=None, joint_p=joint)
    payout = tiers[0]

    ev = expected_entry(legs, platform, tiers, modifier, fit, push, sig, joint=joint)
    result = replace(
        zero,
        payout=payout,
        model_ev=expected_entry(legs, platform, tiers, modifier, claim, push, sig),
        ev=ev,
        joint_p=joint,
        tiers=tiers,
        payout_approximate=payout_tiers is None and zero.payout_approximate,
    )
    if ev is None:
        return result
    stake = fractional_kelly_stake(
        bankroll=bankroll,
        win_prob=ev / payout,
        payout_multiplier=Decimal(repr(payout)),
        model_shrinkage=shrinkage,
    )
    return replace(result, stake=stake)


def _score_mixed(
    legs: Sequence[Mapping],
    ctxs: Mapping[str, GameCtx],
    mods: PairValues,
    platform: str,
    quote: MixedQuote | None,
) -> SlipScore:
    """Price a Combo on the entered quote, else on the payout Underdog's posted prices imply."""
    score = SlipScore(
        ev=None,
        indep_p=None,
        joint_p=None,
        payout=0,
        model_ev=None,
        bet_size=len(legs),
        play_type="Combo",
        stake=Decimal(0),
        payout_approximate=False,
        pair_mods=tuple(_same_game_pairs(legs, mods)),
    )
    fit = _chances(legs, "fit_prob")
    if fit is None or score.banned or not team_legs.lines_allowed(legs, platform):
        return score
    game_leg = next(i for i, leg in enumerate(legs) if team_legs.is_line(leg))
    push = np.asarray([leg.get("push_prob") or 0.0 for leg in legs], dtype=float)
    win = fit * (1 - push)
    sig = psd_or_none(_block_diagonal_sig(legs, ctxs))
    joint = all_hit_probability(win, sig)
    score = replace(score, joint_p=joint, indep_p=float(win.prod()))
    estimated = quote is None and platform == "Underdog"
    if estimated:
        boosts = np.array([leg["boost"] for leg in legs], dtype=float)
        modifier = float(np.prod([m for _, _, m in score.pair_mods]))
        quote = underdog_quote(boosts, game_leg, win, sig, modifier)
    if quote is None:
        return score
    tie = "half" if legs[game_leg].get("game_tie") == "half" else "push"
    value = quoted_value(win, push, sig, game_leg, quote, joint, tie_result=tie)
    return replace(
        score, ev=value, payout=float(quote.all_hit), quote=quote, payout_approximate=estimated
    )


def banned_partners(
    legs: Sequence[Mapping], mods: Mapping[str, PairValues], *, platform: str
) -> dict[str, str]:
    """Map each star ``platform`` won't pair with the slip to its card's "won't pair" text.

    Walks every slip leg, other-game satellites included, against the platform's 0.0
    pairs in that leg's own game; the star is the pair's other side. Two slip legs that
    refuse each other both land, and a same-player pair marks a slip player's other
    markets.
    """
    by_game = mods.get(platform, {})
    conflicts: dict[str, list[str]] = defaultdict(list)
    for leg in legs:
        key = corr_key(leg)
        for pair, modifier in by_game.get(leg["game"], {}).items():
            if modifier == REFUSED_MODIFIER and key in pair:
                (star,) = pair - {key}
                conflicts[star].append(leg_label(leg))
    return {
        star: f"{platform} won't pair this with {', '.join(labels)}"
        for star, labels in conflicts.items()
    }


def slip_correlation(
    offers: pd.DataFrame, legs: Sequence[Mapping], ctxs: Mapping[str, GameCtx]
) -> pd.Series:
    """Each offer's strongest ρ with a slip leg, NaN where it pairs with none.

    Reads the pairs the slip's own pricing would (``_same_game_pairs``): one game, the
    official game on a doubleheader, a rung's own line across a player and a line. Cross-game
    pairs carry no ρ. A slip leg, or an offer one subject with one, never joins the entry and
    reads NaN.
    """
    rho = {game: ctx.rho for game, ctx in ctxs.items()}
    out = pd.Series(np.nan, index=offers.index)
    same_game = offers.loc[offers["Game"].isin({leg["game"] for leg in legs})]
    for idx, row in same_game.iterrows():
        offer = build_leg(row)
        if any(team_legs.same_subject(offer, leg) for leg in legs):
            continue
        values = [value for leg in legs for _, _, value in _same_game_pairs([leg, offer], rho)]
        if values:
            out[idx] = max(values)
    return out


def modifier_map(mods: pd.DataFrame) -> dict[str, dict[str, dict[frozenset, float]]]:
    """Index a ``current_pair_modifiers`` frame as ``Platform`` → ``Game`` → pair → modifier.

    The lookup ``score_slip`` and ``banned_partners`` read. Built once per snapshot, so a
    price never walks the slate's hundred thousand pairs.
    """
    out: dict[str, dict[str, dict[frozenset, float]]] = {}
    for platform, game, leg_a, leg_b, modifier in zip(
        mods["Platform"],
        mods["Game"],
        mods["leg_a"],
        mods["leg_b"],
        mods["modifier"].tolist(),
        strict=True,
    ):
        out.setdefault(platform, {}).setdefault(game, {})[frozenset((leg_a, leg_b))] = modifier
    return out


def astrolabe_payload(score: SlipScore) -> dict:
    """JSON contract for the astrolabe component: the dials draw the fitted numbers.

    A slip the fit did not price draws no dials: it gets the bare
    ``{"legs": n}`` rest payload the builder sends below two legs.
    """
    if score.ev is None or score.play_type == "Combo":
        return {"legs": score.bet_size}
    kelly = (score.ev - 1) / (score.payout - 1) if score.payout > 1 else 0.0
    return {
        "legs": score.bet_size,
        "play_type": score.play_type,
        "payout": score.payout,
        "payout_approximate": score.payout_approximate,
        "win_corr": score.joint_p,
        "win_indep": score.indep_p,
        "ev": score.ev - 1,
        "kelly": max(kelly, 0.0),
        "crowns": {
            "win": _CROWN_WIN,
            "ev": _CROWN_EV,
            "ev_min": _CROWN_EV_MIN,
            "kelly": _CROWN_KELLY,
        },
    }


def play_type_for(platform: str, n: int) -> str:
    """Power (Underdog) or Max (Sleeper) up to the platform's all-or-nothing cap, else Flex."""
    if n > POWER_MAX_SIZE:
        return "Flex"
    return "Max" if platform == "Sleeper" else "Power"


def payout_check(
    legs: Sequence[Mapping], play_type: str, joint_p: float | None, payout: float
) -> list[str]:
    """The lines that tell the bettor what payout makes an entry worth a bet.

    An all-or-nothing entry (Power or Max) the fit priced breaks even at ``1 / joint_p``,
    printed beside the ``payout`` we assume so the bettor can hold the app's against it. A
    Flex entry has no single payout and an unpriced one no fitted joint, so neither gets a
    number. The app cuts a same-game entry by its own read of how often the picks hit
    together, known only for the pairs on record, so legs sharing a game add that the value
    is unproven until that check.
    """
    if play_type == "Flex" or joint_p is None or joint_p <= 0:
        return []
    if play_type == "Combo":
        return [f"All-hit break-even payout {1 / joint_p:.2f}x."]
    if not payout:
        return [f"All-hit break-even payout {1 / joint_p:.2f}x. Confirm the app quote."]
    lines = [f"Worth a bet if the app pays at least {1 / joint_p:.2f}x (we assume {payout:.2f}x)."]
    if max(Counter(leg["game"] for leg in legs).values()) > 1:
        lines.append(
            "Legs here share a game, so this value is unproven until you check the app's "
            "payout against that number."
        )
    return lines


def _block_diagonal_sig(legs: Sequence[Mapping], ctxs: Mapping[str, GameCtx]) -> np.ndarray:
    """Correlation matrix: within-game ρ off each game's context, cross-game pairs ρ=0."""
    sig = np.eye(len(legs))
    rho = {game: ctx.rho for game, ctx in ctxs.items()}
    for i, j, value in _same_game_pairs(legs, rho):
        sig[i, j] = sig[j, i] = value
    return sig


def _same_game_pairs(legs: Sequence[Mapping], values: PairValues) -> list[tuple[int, int, float]]:
    """``(i, j, value)`` for each same-game leg pair ``values`` holds.

    A pair is keyed as a ``frozenset``, so it matches whichever order the slip lists
    its two legs in.
    """
    keys = [corr_key(leg) for leg in legs]
    pairs = []
    for i, j in combinations(range(len(legs)), 2):
        if legs[i]["game"] != legs[j]["game"]:
            continue
        first, second = (team_legs.game_identity(legs[i]), team_legs.game_identity(legs[j]))
        if first and second and first != second:
            continue
        pair_values = values.get(legs[i]["game"], {})
        value = pair_values.get(frozenset((keys[i], keys[j])))
        if team_legs.is_line(legs[i]) != team_legs.is_line(legs[j]):
            pair = frozenset(team_legs.corr_key(legs[k], explicit_line=True) for k in (i, j))
            value = pair_values.get(pair, value)
        if value is not None:
            pairs.append((i, j, value))
    return pairs


def slip_headline(legs: Sequence[Mapping], offers: pd.DataFrame, ctxs: Mapping) -> str:
    """Deterministic thesis headline for the slip's legs (path-independent).

    Reuses the P2 thesis engine; the variant is md5-seeded on the canonical
    leg-set, so identical legs always yield the identical string regardless of
    edit history. ``ctxs`` is the caller's ``ctxs_from_frame`` mapping.
    """
    if not legs:
        return ""
    # Canonicalize leg order so the headline is a pure function of the leg-set:
    # the engine's md5 seed already sorts, but routing tie-breaks can read order.
    ordered = sorted(legs, key=lambda leg: (leg["player"], leg["market"], leg["bet"], leg["line"]))
    variants, vi, _ = thesis_variants(enrich_legs(ordered, offer_index(offers)), ctxs)
    return variants[vi] if variants else ""
