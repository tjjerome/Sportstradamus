"""Per-game story menu: the game's families of entries, each with two starting parlays.

``build_game_stories`` turns each game's scoring bundle (``GameScoringContext``, captured by
``find_correlation``'s ``story_sink``) into up to five *stories*, one per family of entries
(``families.find_families``): legs that rise together, on record and in the game's own simulated
games, tightest family first. Each story loads one of two entries, both worth at least
``families.MIN_ENTRY_EV`` at the fitted chances:

* **Bankroll Builder**: the family's likeliest entry to hit.
* **Shoot the Moon**: the family's best-paid entry. A family with one such entry repeats it.

A game with no entry worth that has no story. Each row also prices the same entry on the
model's claimed chances (``model_ev``) and stakes nothing (``kelly_stake`` is 0).

A story is *led* by the most prominent player of the legs its presets share
(``lead.story_lead``), and ``lead.assign_leads`` flags the one each menu headlines.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from sportstradamus.prediction import team_legs
from sportstradamus.prediction.parlay import GameScoringContext, leg_market_map
from sportstradamus.prediction.stories.context import CtxKey, GameCtx, ctxs_from_frame
from sportstradamus.prediction.stories.engine import thesis_variants
from sportstradamus.prediction.stories.families import find_families
from sportstradamus.prediction.stories.lead import assign_leads, story_lead
from sportstradamus.prediction.stories.legs import (
    enrich_legs,
    lower_leg,
    offer_index,
    offer_key,
)
from sportstradamus.prediction.stories.pricing import entry_value
from sportstradamus.prediction.stories.thesis import next_unique_variant
from sportstradamus.prediction.stories.why import story_dek

if TYPE_CHECKING:
    from sportstradamus.simulation.scripts import GameScripts, ScriptRead

# Owner-locked menu cap: at most five stories per (platform, game).
_MAX_STORIES: int = 5

# What a story keeps of its script read (``simulation.scripts.ScriptRead``), for the story
# card to show beside the dek: how often the legs both presets share all land together, the
# script that lifts them most, their chance inside it, its threshold and, for a win, the team.
_READ_COLS = ["sim_joint", "script", "script_joint", "script_mark", "script_team"]
# Legs land "together" only from two up.
_MIN_TOGETHER: int = 2

# ``lead`` is written by ``assign_leads`` over the finished frame, not per row.
_STORY_COLS = [
    "platform",
    "League",
    "Game",
    "story_id",
    "objective",
    "headline",
    "legs",
    "joint_p",
    "ev",
    "model_ev",
    "kelly_stake",
    "bet_size",
    "Date",
    "dek",
    "lead_side",
    "lead_player",
    "star",
    "lead",
    *_READ_COLS,
]


def build_game_stories(
    story_ctxs: Sequence[GameScoringContext],
    offers: pd.DataFrame,
    context: pd.DataFrame,
    corr: list[dict] | None,
    sims: Mapping[tuple[str, str, str], GameScripts] | None = None,
) -> pd.DataFrame:
    """One menu (≤5 stories × 2 objectives) per ``(platform, game)``, lead-flagged.

    ``story_ctxs`` is the ``story_sink`` filled by ``find_correlation`` (one per
    game per platform); ``offers`` carries ``Star`` (``lead.attach_prominence``);
    ``context``/``corr`` are the already-built ``current_game_context`` frame and
    ``current_game_corr`` slices, reused to headline each story via the P2
    thesis engine. Headlines dedupe across each (platform, date) slate, and
    ``assign_leads`` breaks its star ties by tip: the first non-empty
    ``Commence`` on any context of the game, since Sleeper rows carry none.
    ``sims`` is each simulated game's scripts by league, date and ``Game``
    (``simulation.board_scripts``): a story of a game it holds reads its
    dek's binding script and its ``_READ_COLS`` off it; without it, or for a game it
    lacks, the dek falls to the plain clause and the columns stay blank.
    """
    ctxs = ctxs_from_frame(context, corr)
    index = offer_index(offers)
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    commence_by_game: dict[tuple[str, str], str] = {}
    rows: list[dict] = []
    for sctx in story_ctxs:
        key = (sctx.date, sctx.game)
        commence_by_game[key] = commence_by_game.get(key) or next(
            (rec["Commence"] for rec in sctx.bet_df.values() if rec["Commence"]), ""
        )
        scripts = (sims or {}).get((sctx.league, sctx.date, sctx.game))
        rows.extend(_stories_for_game(sctx, index, ctxs, seen[sctx.platform, sctx.date], scripts))
    return assign_leads(pd.DataFrame(rows, columns=_STORY_COLS), commence_by_game)


def _stories_for_game(
    sctx: GameScoringContext,
    index: Mapping[tuple, Mapping],
    ctxs: Mapping[CtxKey, GameCtx],
    seen: set[str],
    scripts: GameScripts | None,
) -> list[dict]:
    stat_by_label = leg_market_map(sctx.league, sctx.platform)
    stars = {}
    for i in sctx.leg_indices:
        key = offer_key(lower_leg(sctx.bet_df[i], stat_by_label, sctx.league))
        stars[i] = index.get(key, {}).get("Star", 0.0)
    ctx = ctxs.get((sctx.league, sctx.date, sctx.game))
    rows: list[dict] = []
    for rank, (builder, moon) in enumerate(find_families(sctx, stat_by_label, _MAX_STORIES)):
        shared = sorted(set(builder["bet_id"]) & set(moon["bet_id"]))
        side, lead = story_lead(shared, sctx.bet_df, stars, ctx.shape if ctx else "even")
        read = _read(scripts, sctx, shared)
        headline, dek = _story_prose(shared, sctx, index, ctxs, stat_by_label, seen, lead, read)
        story = {
            **_shown(read),
            "story_id": f"{sctx.game}#{rank}",
            "headline": headline,
            "dek": dek,
            "lead_side": side,
            "lead_player": lead,
            "star": max(stars[i] for i in {*builder["bet_id"], *moon["bet_id"]}),
        }
        rows.append(_row(sctx, "builder", builder, story))
        rows.append(_row(sctx, "moon", moon, story))
    return rows


def _read(
    scripts: GameScripts | None, sctx: GameScoringContext, bet_ids: Sequence[int]
) -> ScriptRead | None:
    """The script read of a story's shared legs together.

    None where the game is not simulated or the presets share fewer than two legs: one leg
    lands together with nothing.
    """
    if scripts is None or len(bet_ids) < _MIN_TOGETHER:
        return None
    return scripts.read([sctx.bet_df[i] for i in bet_ids])


def _shown(read: ScriptRead | None) -> dict:
    if read is None:
        return dict(zip(_READ_COLS, (np.nan, "", np.nan, np.nan, ""), strict=True))
    shown = (read.chance, read.script, read.script_chance, read.mark, read.team)
    return dict(zip(_READ_COLS, shown, strict=True))


def _row(sctx: GameScoringContext, objective: str, sub: Mapping, story: Mapping) -> dict:
    """One preset row: the subset's numbers under the story's shared prose and lead fields.

    ``joint_p`` and ``ev`` are the entry's fitted chance and value; ``model_ev`` is
    the value the model claims for it.
    """
    return {
        "platform": sctx.platform,
        "League": sctx.league,
        "Game": sctx.game,
        "objective": objective,
        "legs": sub["legs"],
        "joint_p": sub["win_prob"],
        "ev": sub["ev"],
        "model_ev": entry_value(sub["bet_id"], sctx, sctx.g.p_model)[1],
        # An entry gets no stake until the entries' money record supports one
        # (docs/handoffs/profit-engine.md §5.3).
        "kelly_stake": 0.0,
        "bet_size": sub["bet_size"],
        "Date": sctx.date,
        **story,
    }


def _story_prose(
    shared: Sequence[int],
    sctx: GameScoringContext,
    index: Mapping[tuple, Mapping],
    ctxs: Mapping[CtxKey, GameCtx],
    stat_by_label: dict,
    seen: set[str],
    lead_player: str,
    read: ScriptRead | None,
) -> tuple[str, str]:
    """One (headline, dek) per story — the mode chips swap legs, never the prose.

    The headline renders from the legs the two presets share, the family's core
    among them, so a player it names is on whichever preset loads. A led story's
    headline and dek are routed to ``lead_player`` (``""`` for an unled one).
    ``index`` is the board's ``offer_index``, for the legs and the dek; ``seen``
    dedupes headlines across the (platform, date) slate; ``read`` is the shared
    legs' script read, for the dek.
    """
    legs = [sctx.bet_df[i] for i in shared]
    parsed = [
        lower_leg(leg, stat_by_label, sctx.league) for leg in legs if not team_legs.is_line(leg)
    ]
    variants, vi, _subject = thesis_variants(
        enrich_legs(parsed, index), ctxs, lead=lead_player or None
    )
    dek = story_dek(shared, sctx, index, stat_by_label, lead_player, read)
    headline = next_unique_variant(variants, vi, seen) if variants else ""
    if headline:
        seen.add(headline)
    return headline, dek
