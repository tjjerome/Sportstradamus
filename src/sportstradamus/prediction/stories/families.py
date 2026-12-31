"""A game's families of entries: one tight pair of legs, and the best entries grown around it.

How tight a pair is is its correlation in ``GameArrays.C``: the pair table's record of games
played mixed with the game's own simulated games. A family's core is a tight pair, its kin the
legs that pull against neither core leg, and every one of its entries holds the core. Cores are
taken tightest first and no two share a subject, so each family is a different read of the game.

A family offers two entries, both worth at least ``MIN_ENTRY_EV``: the Bankroll Builder, the
likeliest to hit, and the Shoot the Moon, the best paid.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from sportstradamus.prediction import team_legs
from sportstradamus.prediction.joint import pair_joint
from sportstradamus.prediction.mixed_entries import LINE_SHARE, PICK_TABLES
from sportstradamus.prediction.parlay import GameScoringContext
from sportstradamus.prediction.payouts import MAX_PRODUCT_BOOST, MIN_PRODUCT_BOOST
from sportstradamus.prediction.stories.legs import validate_parlay_legs
from sportstradamus.prediction.stories.pricing import score_subset

# The least a preset may be worth, per unit staked. Owner rule (2026-12-26): presets load
# winning entries, and slightly losing ones so a night of thin edges still has some.
MIN_ENTRY_EV = 0.95
# A leg correlated with a core leg below this pulls against it. Nearer zero is noise, and the
# apps want a leg of the other team, which seldom rises with the core.
_AGAINST = -0.02
# Entries a family carries from one size to the next.
_FAMILY_BEAM = 300
# Entries priced exactly before a family gives up on a preset. The quick read that orders them
# is close, so the first or second nearly always clears.
_EXACT_TRIES = 12


class _Quick(NamedTuple):
    """What the quick read of an entry adds up: logs by leg and by pair of legs."""

    chance: np.ndarray
    pay: np.ndarray
    pair_chance: np.ndarray
    pair_pay: np.ndarray
    is_line: np.ndarray


def find_families(
    sctx: GameScoringContext, stat_by_label: dict, most: int
) -> list[tuple[dict, dict]]:
    """Up to ``most`` families of one game, tightest core first.

    Returns:
        Each family's (Bankroll Builder, Shoot the Moon), as ``pricing.score_subset`` reads one.
    """
    ids = np.asarray(sctx.leg_indices)
    ties = sctx.g.C[np.ix_(ids, ids)]
    legs = [sctx.bet_df[i] for i in ids]
    quick = _quick_read(sctx, ids, legs)
    playable = (sctx.g.M[np.ix_(ids, ids)] > 0) & ~np.logical_and.outer(
        quick.is_line, quick.is_line
    )
    both_teams = len(team_legs.player_teams(legs)) > 1

    def valid(entry: Sequence[int]) -> bool:
        return validate_parlay_legs([legs[i] for i in entry], require_both_teams=both_teams)[0]

    first, second = np.triu_indices(len(ids), 1)
    tied = playable[first, second] & (ties[first, second] > 0)
    order = np.argsort(-ties[first, second][tied], kind="stable")
    families: list[tuple[dict, dict]] = []
    told: list[dict] = []
    for core in zip(first[tied][order].tolist(), second[tied][order].tolist(), strict=True):
        if len(families) == most:
            break
        if any(team_legs.same_subject(legs[i], leg) for i in core for leg in told):
            continue
        beside = (ties[list(core)] > _AGAINST) & playable[list(core)]
        kin = np.flatnonzero(beside.all(axis=0))
        entries = _family_entries(core, kin, playable, quick, sctx, valid)
        presets = _presets(entries, ids, valid, sctx, stat_by_label)
        if presets is not None:
            families.append(presets)
            told += [legs[i] for i in core]
    return families


def _quick_read(sctx: GameScoringContext, ids: np.ndarray, legs: Sequence[dict]) -> _Quick:
    g = sctx.g
    win = np.clip(g.p_fit[ids] * (1 - g.p_push[ids]), 1e-6, 1 - 1e-6)
    is_line = np.array([team_legs.is_line(leg) for leg in legs])
    rises = np.log(pair_joint(win, g.C[np.ix_(ids, ids)]) / np.outer(win, win))
    np.fill_diagonal(rises, 0.0)
    boosts = np.where(is_line, 1 - LINE_SHARE + LINE_SHARE * g.boosts[ids], g.boosts[ids])
    with np.errstate(divide="ignore"):
        pair_pay = np.log(g.M[np.ix_(ids, ids)])
    np.fill_diagonal(pair_pay, 0.0)
    # The app takes back what a line gains by rising with a pick (``mixed_entries.posted_quote``).
    mixed = np.logical_or.outer(is_line, is_line)
    pair_pay = np.where(mixed, pair_pay - np.maximum(rises, 0.0), pair_pay)
    return _Quick(np.log(win), np.log(boosts), rises, pair_pay, is_line)


def _family_entries(
    core: tuple[int, int],
    kin: np.ndarray,
    playable: np.ndarray,
    quick: _Quick,
    sctx: GameScoringContext,
    valid: Callable[[Sequence[int]], bool],
) -> list[tuple[float, float, tuple[int, ...]]]:
    """``(log chance, log payout, legs)`` of the family's entries the quick read clears.

    An entry's two numbers are read off its pairs. An entry grows from the core, or from the
    core and the leg that makes it one the apps take, so it stays one at every size.
    """
    grown = np.array([core])
    if not valid(core):
        grown = np.array([(*core, k) for k in kin if valid((*core, k))], dtype=int).reshape(-1, 3)
    lowest, highest = np.log(MIN_PRODUCT_BOOST), np.log(MAX_PRODUCT_BOOST[sctx.platform])
    table = PICK_TABLES[sctx.platform]
    kept = []
    while len(grown):
        size = grown.shape[1]
        chance = quick.chance[grown].sum(axis=1) + _pair_sums(quick.pair_chance, grown)
        boost = quick.pay[grown].sum(axis=1) + _pair_sums(quick.pair_pay, grown)
        with_line = quick.is_line[grown].any(axis=1)
        base = np.where(with_line, table.get(size - 1, 0.0), sctx.payout_base_by_size[size])
        best = np.argsort(-(chance + boost), kind="stable")[:_FAMILY_BEAM]
        placeable = (base > 0) & (boost > lowest) & (boost <= highest)
        with np.errstate(divide="ignore"):
            pay = boost + np.log(base)
        clears = placeable & (chance + pay >= np.log(MIN_ENTRY_EV))
        kept += [
            (float(chance[at]), float(pay[at]), tuple(grown[at].tolist()))
            for at in best
            if clears[at]
        ]
        if size == sctx.max_size:
            break
        grown = _extend(grown[best], kin, playable)
    return kept


def _pair_sums(by_pair: np.ndarray, entries: np.ndarray) -> np.ndarray:
    return by_pair[entries[:, :, None], entries[:, None, :]].sum(axis=(1, 2)) / 2


def _extend(entries: np.ndarray, kin: np.ndarray, playable: np.ndarray) -> np.ndarray:
    """Every entry with one more leg of ``kin`` it may hold, each set of legs once."""
    row, column = np.nonzero(playable[entries][:, :, kin].all(axis=1))
    wider = np.sort(np.column_stack([entries[row], kin[column]]), axis=1)
    # An entry as one number, its legs the digits: many times faster than ``unique`` by row.
    places = len(playable) ** np.arange(wider.shape[1])[::-1]
    _, once = np.unique(wider @ places, return_index=True)
    return wider[once]


def _presets(
    entries: list[tuple[float, float, tuple[int, ...]]],
    ids: np.ndarray,
    valid: Callable[[Sequence[int]], bool],
    sctx: GameScoringContext,
    stat_by_label: dict,
) -> tuple[dict, dict] | None:
    """The family's (Builder, Moon), None where no entry of it clears the exact price."""
    likeliest = sorted(entries, key=lambda e: (-round(e[0], 6), -e[1], e[2]))
    builder = _first_clear(likeliest, ids, valid, sctx, stat_by_label)
    if builder is None:
        return None
    best_paid = sorted(entries, key=lambda e: (-round(e[1], 6), -e[0], e[2]))
    return builder, _first_clear(best_paid, ids, valid, sctx, stat_by_label) or builder


def _first_clear(entries, ids, valid, sctx, stat_by_label) -> dict | None:
    """The first entry whose exact price clears ``MIN_ENTRY_EV``, among the first few."""
    tried = 0
    for _, _, entry in entries:
        if not valid(entry):
            continue
        priced = score_subset([int(ids[i]) for i in entry], sctx, stat_by_label)
        if priced is not None and priced["ev"] >= MIN_ENTRY_EV:
            return priced
        tried += 1
        if tried == _EXACT_TRIES:
            return None
    return None
