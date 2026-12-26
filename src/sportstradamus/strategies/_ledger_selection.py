"""One entry search and daily budget shared by the forward ledger and chronological replay."""

from __future__ import annotations

import datetime
import hashlib
import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from sportstradamus.dashboard.slip_engine import modifier_map, score_slip
from sportstradamus.leg_schema import build_leg, game_key
from sportstradamus.prediction.entry_pricing import contextual_ev
from sportstradamus.prediction.payouts import (
    MAX_PRODUCT_BOOST,
    MIN_PRODUCT_BOOST,
    UNDERDOG_FLEX_CAP,
)
from sportstradamus.prediction.stories.context import ctxs_from_frame
from sportstradamus.prediction.stories.legs import validate_parlay_legs
from sportstradamus.prediction.team_legs import corr_key

# Keep all returns on a flat one-unit stake. See the paper ledger's ensemble study.
FLAT_STAKE = Decimal("1.00")
LEDGER_REPLICATES = 40
MAX_ENTRIES_PER_DAY = 3
PERSONAS = ("exploratory", "probability", "value", "strongest")
RUN_SLOTS = ("morning", "afternoon")
# Limit combinatorics on exceptional boards while retaining substitutes for locked legs.
_POOL_SIZE = 16
# Bound expensive correlated draws per platform and size.
_MAX_CORRELATED = 80

StatKey = tuple[str, str, str]


def stat_key(leg: dict) -> StatKey:
    return leg["league"], leg["player"], leg["stat"]


@dataclass(frozen=True)
class Entry:
    legs: tuple[dict, ...]
    keys: frozenset[StatKey]
    platform: str
    probability: float
    value: float
    tiers: tuple[float, ...]
    modifier: float
    approximate: bool


def _price(legs, platform, ctxs, mods):
    if not validate_parlay_legs(legs, platform=platform)[0]:
        return None
    score = score_slip(legs, ctxs, mods, platform=platform, bankroll=Decimal(0))
    if score.ev is None or score.ev <= 1 or score.banned:
        return None
    modifier = math.prod(m for _, _, m in score.pair_mods)
    boost = math.prod(leg["boost"] for leg in legs) * modifier
    if not MIN_PRODUCT_BOOST < boost <= MAX_PRODUCT_BOOST[platform]:
        return None
    return Entry(
        legs,
        frozenset(map(stat_key, legs)),
        platform,
        float(score.joint_p),
        float(score.ev),
        tuple(map(float, score.tiers)),
        float(modifier),
        bool(score.payout_approximate),
    )


def _eligible_sets(offers, size, ctxs, mods):
    ranked = offers[offers["Contribution"].gt(1)].sort_values(
        ["Contribution", "Player", "Market", "Line"], ascending=[False, True, True, True]
    )
    legs = [build_leg(row) for row in ranked.to_dict("records")]
    unique = {}
    for leg in legs:
        unique.setdefault(stat_key(leg), leg)
    pool = list(unique.values())[:_POOL_SIZE]
    correlated = 0
    for combo in combinations(pool, size):
        same = [(a, b) for a, b in combinations(combo, 2) if game_key(a) == game_key(b)]
        if same:
            if correlated >= _MAX_CORRELATED or not all(
                _known_pair(a, b, ctxs, mods) for a, b in same
            ):
                continue
            correlated += 1
        entry = _price(combo, combo[0]["platform"], ctxs, mods)
        if entry:
            yield entry


def _known_pair(a, b, ctxs, mods):
    league, game = game_key(a)
    pair = frozenset((corr_key(a), corr_key(b)))
    # ``candidates`` builds the contexts from pairs alone, which carry no date.
    ctx = ctxs.get((league, "", game))
    return (
        ctx is not None
        and pair in ctx.rho
        and mods.get(a["platform"], {}).get((league, game), {}).get(pair, 0) > 0
    )


def candidates(offers: pd.DataFrame, pairs: pd.DataFrame) -> list[Entry]:
    """Price one simultaneous board. Without pair evidence only distinct games qualify."""
    if offers.empty:
        return []
    players = offers[
        offers["Market Level"].eq("player") & offers["Fit Prob"].notna() & offers.Boost.gt(0)
    ]
    entries = []
    for platform, group in players.groupby("Platform"):
        corr = pairs if pairs.empty else pairs[pairs.Platform.eq(platform)]
        ctxs = ctxs_from_frame(None, corr)
        mods = {} if corr.empty else modifier_map(corr)
        frame = group.reset_index(drop=True)
        for n in range(2, min(len(frame), UNDERDOG_FLEX_CAP) + 1):
            frame["Contribution"] = contextual_ev(frame, n)
            if frame["Contribution"].gt(1).sum() >= n:
                entries.extend(_eligible_sets(frame, n, ctxs, mods))
    return entries


def _strongest(pool: list[Entry], limit: int) -> list[Entry]:
    if not pool or limit < 1:
        return []
    if limit == 1:
        return [max(pool, key=lambda c: c.value)]
    # Each variable selects a whole slip. A separate constraint covers every shared stat.
    keys = sorted(set().union(*(entry.keys for entry in pool)))
    matrix = [[key in entry.keys for entry in pool] for key in keys]
    matrix.append([1] * len(pool))
    result = milp(
        [1 - entry.value for entry in pool],
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, [1] * len(keys) + [limit]),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return [pool[i] for i in np.flatnonzero(result.x > 0.5)]


def _draw(pool, persona, rng):
    # Choose an app/size first so a combinatorial explosion at six legs cannot
    # crowd out every two-pick entry in the exploratory sample.
    groups = defaultdict(list)
    for entry in pool:
        groups[entry.platform, len(entry.legs)].append(entry)
    group = list(groups.values())[rng.integers(len(groups))]
    if persona == "exploratory":
        return group[rng.integers(len(group))]
    weights = np.array([e.probability if persona == "probability" else e.value - 1 for e in group])
    return group[rng.choice(len(group), p=weights / weights.sum())]


def select_entries(
    date: datetime.date,
    batches: Iterator[tuple[str, list[Entry]]],
    previous: list[dict],
    replicates: int = LEDGER_REPLICATES,
) -> Iterator[tuple[str, str, int, Entry]]:
    """Lock before seeing later prices. A deterministic optimizer needs just one copy."""
    locks = defaultdict(set)
    counts = defaultdict(int)
    for rec in previous:
        key = rec["persona"], rec["replicate_id"]
        locks[key].update(map(stat_key, rec["canonical_legs"]))
        counts[key] += 1
    for slot, batch in batches:
        if not batch:
            continue
        for persona in PERSONAS:
            for copy in range(1 if persona == "strongest" else replicates):
                key = persona, copy
                limit = MAX_ENTRIES_PER_DAY - counts[key]
                if limit <= 0:
                    continue
                pool = [c for c in batch if c.keys.isdisjoint(locks[key])]
                for entry in _choose(pool, persona, limit, f"{date}|{slot}|{persona}|{copy}"):
                    locks[key].update(entry.keys)
                    counts[key] += 1
                    yield slot, persona, copy, entry


def _choose(pool, persona, limit, seed):
    if persona == "strongest":
        yield from _strongest(pool, limit)
        return
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "big"))
    for _ in range(limit):
        if not pool:
            break
        picked = _draw(pool, persona, rng)
        yield picked
        pool = [c for c in pool if c.keys.isdisjoint(picked.keys)]
