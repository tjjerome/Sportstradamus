"""Per-offer "the case" string and the story-menu dek: facts in code, prose in data.

Builds deterministic clause sentences from columns already on
``current_offers``. Every template string lives in ``why_bank.json`` (clause →
branch → variants); this module computes the facts, picks the branch, and
rotates the variant by an md5 of the row key — repeat users see varied phrasing
that never changes for the same row and date. The narrator knows sports and the
future and no arithmetic: a fact picks a branch and never prints as a figure.
``Avg 5`` / ``Avg H2H`` are stored as average-minus-line deviations; the edge
clause prefers explicit ``Fit Prob`` vs ``Market Prob`` and falls back to the
fitted/book EV multiples (``EV`` / ``Market EV``, payout x where > 1.0 is
+EV); the foresight clause reads the simulation's chance (``Sim Prob``) and the
game script that most lifts the bet (``Script``, ``simulation.scripts``); the MLB
lineup clauses read the columns ``stories.lineup`` attaches. Both texts are held
to a word cap by dropping whole clauses, least telling first (``_fit``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction import team_legs
from sportstradamus.prediction.stories.bank import seeded_index, team_nickname, why_bank
from sportstradamus.prediction.stories.compose import stat_noun
from sportstradamus.prediction.stories.legs import lower_leg, offer_key
from sportstradamus.prediction.stories.lineup import batting_slot

if TYPE_CHECKING:
    from sportstradamus.simulation.scripts import ScriptRead

# Win-chance gap (fitted vs book) below which the two sides effectively agree and the edge
# clause is dropped.
_EDGE_CLAUSE_FLOOR: float = 0.02

# Fitted-vs-book EV-multiple gap below which the two prices agree and the gap clause is
# dropped. The columns are payout multiples; >1.0 is +EV.
_EV_GAP_FLOOR: float = 0.03

# A rolling-average-minus-line deviation this small reads as "right at the
# number" and is phrased as such instead of above/below.
_FORM_AT_LINE: float = 0.25

# A core whose mean pairwise rho sits below the menu's cluster floor (or is
# negative) would contradict the "move together" cluster prose — drop the clause.
_DEK_CLUSTER_RHO_FLOOR: float = 0.05

# DVPOA (defense-vs-position-over-average) magnitude that separates a matchup
# worth calling out from neutral noise. The live column rides ~[-0.30, 0.60]
# with most mass inside ±0.05, so 0.05 keeps the clause for genuine edges.
_DVPOA_NOTE_FLOOR: float = 0.05

# A simulated chance within this of even reads as no lean either way, the edge clause's floor.
_FORESIGHT_EVEN: float = 0.02
# A simulated chance at or past this reads as a strong lean: about what each leg of a
# two-pick entry paid three to one must hit for the entry to break even.
_FORESIGHT_STRONG: float = 0.58

# The most words the details screen's case and a story's dek may run to (owner, 2026-12-19).
_WHY_MAX_WORDS: int = 25
_DEK_MAX_WORDS: int = 20

# What a text keeps first when its cap bites, most telling first.
_FORESIGHT, _EDGE, _FORM, _MATCHUP, _LINEUP = range(5)


class _Clause(NamedTuple):
    """One clause of a case or a dek: its rank under the cap, its text, and a tail it may lose."""

    rank: int
    text: str
    tail: str = ""


def _fit(clauses: Sequence[_Clause], cap: int) -> list[str]:
    """Each clause as it is kept within ``cap`` words, ``""`` where it is dropped.

    Clauses are taken in rank order while they fit, each followed by its own tail if that
    fits too: a tail goes before its clause does, and nothing is cut mid-clause.
    """
    kept = [""] * len(clauses)
    left = cap
    for at in sorted(range(len(clauses)), key=lambda at: clauses[at].rank):
        text, tail = clauses[at].text, clauses[at].tail
        if len(text.split()) > left:
            continue
        left -= len(text.split())
        if tail and len(tail.split()) <= left:
            text += f", {tail}"
            left -= len(tail.split())
        kept[at] = text
    return kept


def attach_offer_why(offers: pd.DataFrame) -> pd.DataFrame:
    """Add a ``Why`` column: a deterministic case per offer row, three short sentences at most.

    The first sentence holds what is known (form, matchup, lineup), the second what
    is foreseen, the third how the books price it. Each clause is guarded on its source
    column being present and non-null, so rows missing a feature simply contribute
    fewer clauses; a row with no usable columns gets ``""``. Built only from columns
    already on the frame (``Avg 5``, ``Avg H2H``, ``Line``, ``DVPOA``, ``Fit Prob`` /
    ``Market Prob`` / ``EV`` / ``Market EV``, ``Sim Prob``, ``Script`` /
    ``Script Team``, ``Bet``, ``Position`` / ``Bats`` / ``Opp Hand`` / ``Lineup``, with
    ``League``, ``Stat`` and ``Opponent`` for the names a clause says) and
    never longer than ``_WHY_MAX_WORDS``. The frame is mutated in place and returned.
    """
    if offers.empty:
        offers["Why"] = pd.Series(dtype=str)
        return offers
    offers["Why"] = [_offer_case(row) for _, row in offers.iterrows()]
    return offers


def _offer_case(row: pd.Series) -> str:
    sentences = (
        (_form_clause(row), _matchup_clause(row), _lineup_clause(row)),
        (_foresight_clause(row),),
        (_edge_clause(row),),
    )
    found = [(at, clause) for at, group in enumerate(sentences) for clause in group if clause]
    kept = _fit([clause for _, clause in found], _WHY_MAX_WORDS)
    texts = (
        ", ".join(text for (of, _), text in zip(found, kept, strict=True) if of == at and text)
        for at in range(len(sentences))
    )
    return " ".join(text[0].upper() + text[1:] + "." for text in texts if text)


def _num(row: Mapping, col: str) -> float | None:
    v = row.get(col)
    return None if v is None or pd.isna(v) else float(v)


def _text(row: Mapping, col: str) -> str:
    """A string column read where missing and NaN both mean "no fact"."""
    v = row.get(col)
    return "" if v is None or pd.isna(v) else str(v)


def _pick(variants: Sequence[str], seed: str) -> str:
    """The md5-rotated variant for a stable seed — deterministic, never random."""
    return variants[seeded_index(seed, len(variants))]


def _row_key(row: Mapping) -> str:
    return "|".join(str(row.get(c) or "") for c in ("League", "Player", "Market", "Bet", "Date"))


def _why_variant(row: Mapping, clause: str, branch: str) -> str:
    return _pick(why_bank()["why"][clause][branch], f"{clause}|{_row_key(row)}")


def _script_phrase(script: str, team: str, league: str, seed: str) -> str:
    """The words for a game script, ``""`` for none: a win names its team by nickname."""
    if not script:
        return ""
    phrase = _pick(why_bank()["scripts"][script], f"script|{seed}")
    return phrase.format(team=team_nickname(league, team))


def _form_branch(deviation: float, bet: str) -> str:
    """``for`` when the deviation points the bet's way (above on an Over, below on an Under)."""
    if abs(deviation) < _FORM_AT_LINE:
        return "at_line"
    above = deviation > 0
    side = "for" if above == (bet == "Over") else "against"
    return ("above_" if above else "below_") + side


def _pronoun(row: pd.Series) -> str:
    pronouns = why_bank()["pronouns"]
    return pronouns.get(str(row.get("League", "")), pronouns["default"])


def _form_clause(row: pd.Series) -> _Clause | None:
    """Form vs the line. ``Avg 5`` / ``Avg H2H`` are stored as average-minus-line.

    The recent read says whether form backs the bet or cuts against it; the
    head-to-head tail only says which side of the line its average sits on.
    ``Avg H2H == 0`` is the no-head-to-head-history sentinel (set in
    ``model_prob`` when ``H2HPlayed == 0``), so an exact 0.0 H2H is dropped
    rather than read as "even with the line".
    """
    avg5 = _num(row, "Avg 5")
    if avg5 is None or _num(row, "Line") is None:
        return None
    text = _why_variant(row, "form", _form_branch(avg5, row.get("Bet"))).format(
        pronoun=_pronoun(row)
    )
    h2h, opponent = _num(row, "Avg H2H"), _opponent(row)
    if h2h is None or abs(h2h) < _FORM_AT_LINE or not opponent:
        return _Clause(_FORM, text)
    tail = _why_variant(row, "form_h2h", "above" if h2h > 0 else "below")
    return _Clause(_FORM, text, tail.format(opp=opponent))


def _opponent(row: Mapping) -> str:
    """The opposing team's nickname, ``""`` where the row names none."""
    return team_nickname(_text(row, "League"), _text(row, "Opponent"))


def _noun(row: Mapping) -> str:
    """The row's stat as its league says it, ``""`` for a market the board's map lacks."""
    stat = _text(row, "Stat")
    return stat_noun(row["League"], stat) if stat else ""


def _matchup_clause(row: pd.Series) -> _Clause | None:
    """What the opponent does with the stat, true on either side: the edge clause names the bet."""
    dvpoa, opponent, noun = _num(row, "DVPOA"), _opponent(row), _noun(row)
    if dvpoa is None or abs(dvpoa) < _DVPOA_NOTE_FLOOR or not opponent or not noun:
        return None
    text = _why_variant(row, "matchup", "gives" if dvpoa > 0 else "takes")
    return _Clause(_MATCHUP, text.format(opp=opponent, noun=noun))


def _lineup_clause(row: pd.Series) -> _Clause | None:
    """Batting slot, plus the platoon read against tonight's probable starter.

    A ``"usual"`` slot is the modal one ``get_depth`` fell back to before the card
    is posted, so it reads as habit ("usually third") from the ``lineup_usual``
    family rather than asserting tonight's order. Guarded on ``Lineup`` as well as
    the slot label: ``attach_lineup_columns`` fills it only for MLB hitters, which
    keeps an NBA bench label (``B1`` is a bench rank there) out of baseball prose.
    """
    slot, lineup = batting_slot(row.get("Position")), _text(row, "Lineup")
    if slot is None or not lineup:
        return None
    throws = _text(row, "Opp Hand")
    clause = "lineup" if lineup == "posted" else "lineup_usual"
    text = _why_variant(row, clause, _lineup_branch(_text(row, "Bats"), throws)).format(
        slot=slot, throws=why_bank()["hands"].get(throws, "")
    )
    return _Clause(_LINEUP, text)


def _lineup_branch(bats: str, throws: str) -> str:
    if not bats or not throws:
        return "slot_only"
    if bats == "S":
        return "switch"
    return "same_side" if bats == throws else "platoon_edge"


def _foresight_clause(row: pd.Series) -> _Clause | None:
    """How often the bet's side lands in the games foreseen, and the script that helps it most.

    A chance near even says nothing alone: it is voiced only with a script that tips it.
    A line tells no story, so only a player's offer is read.
    """
    chance = _num(row, "Sim Prob")
    if chance is None or team_legs.is_line(row):
        return None
    side = _text(row, "Bet").lower()
    script = _script_phrase(
        _text(row, "Script"), _text(row, "Script Team"), _text(row, "League"), _row_key(row)
    )
    lean = chance - 0.5
    if abs(lean) < _FORESIGHT_EVEN:
        if not script:
            return None
        text = _why_variant(row, "foresight_even", "script")
        return _Clause(_FORESIGHT, text.format(side=side, script=script))
    branch = "doubt" if lean < 0 else "strong" if chance >= _FORESIGHT_STRONG else "lean"
    text = _why_variant(row, "foresight", branch).format(side=side)
    if not script:
        return _Clause(_FORESIGHT, text)
    tail = _why_variant(row, "foresight_script", "against" if lean < 0 else "for")
    return _Clause(_FORESIGHT, text, tail.format(script=script))


def _edge_clause(row: pd.Series) -> _Clause | None:
    """Which of the two, the fitted chance or the book's, likes the bet's side more.

    Prefers explicit hit probabilities (``Fit Prob`` vs ``Market Prob``) when the
    book column is present, else the EV multiples (``EV`` / ``Market EV``,
    payout x where > 1.0 is +EV); when no consensus book exists those two are
    equal and the clause says only whether the price pays.
    """
    fit_p, book_p = _num(row, "Fit Prob"), _num(row, "Market Prob")
    if book_p is not None and fit_p is not None:
        gap = fit_p - book_p
        return None if abs(gap) < _EDGE_CLAUSE_FLOOR else _gap_clause(row, gap)
    fit_ev, book_ev = _num(row, "EV"), _num(row, "Market EV")
    if fit_ev is None:
        return None
    if book_ev is None or abs(fit_ev - book_ev) < _EV_GAP_FLOOR:
        return _Clause(_EDGE, _why_variant(row, "ev", "solo")) if fit_ev >= 1.0 else None
    return _gap_clause(row, fit_ev - book_ev)


def _gap_clause(row: pd.Series, gap: float) -> _Clause:
    branch = "model_ahead" if gap > 0 else "book_back"
    return _Clause(_EDGE, _why_variant(row, "edge", branch).format(side=_text(row, "Bet").lower()))


def story_dek(
    core_bet_ids: Sequence[int],
    sctx,
    index: Mapping[tuple, Mapping],
    stat_by_label: dict,
    lead_player: str,
    read: ScriptRead | None = None,
) -> str:
    """A story card's one-line dek: what binds the legs, anchor form, matchup.

    Built from the legs shared by both of the story's presets, so it stays
    valid whichever mode chip is active. ``index`` is ``legs.offer_index`` of
    the offers frame, built once a board by the menu, and ``stat_by_label`` the
    platform's market map a leg's key into it is resolved with. A led story's dek is
    about ``lead_player``'s own leg, like its headline; an unled one (``""``)
    keeps the core leg with the highest fitted chance. ``read`` is the core
    legs' script read where the game is simulated: a script that lifts them
    together is what binds them, else the cluster clause speaks. Clause-guarded
    and empty-safe — a sub-2-leg core carries no cluster clause and missing offer
    facts drop their clauses; everything deterministic via the md5 rotation, and
    never longer than ``_DEK_MAX_WORDS``.
    """
    # The label reads the display Market, so the seed needs no platform map to
    # resolve the slug lower_leg carries for enrich_legs.
    descs = [leg_label(lower_leg(sctx.bet_df[i], {})) for i in core_bet_ids]
    seed_tail = "|".join(sorted(descs)) + f"|{sctx.date}"
    clauses = _together_clause(read, sctx, seed_tail) or _cluster_clause(
        core_bet_ids, sctx, seed_tail
    )
    anchor = _dek_anchor(core_bet_ids, sctx, index, stat_by_label, lead_player)
    if anchor is not None:
        clauses += _anchor_clauses(*anchor, seed_tail)
    return " · ".join(text for text in _fit(clauses, _DEK_MAX_WORDS) if text)


def _together_clause(read: ScriptRead | None, sctx, seed_tail: str) -> list[_Clause]:
    if read is None or not read.script:
        return []
    template = _pick(why_bank()["dek"]["together"], f"dek.together|{seed_tail}")
    script = _script_phrase(read.script, read.team, sctx.league, seed_tail)
    return [_Clause(_FORESIGHT, template.format(script=script))]


def _cluster_clause(core_bet_ids: Sequence[int], sctx, seed_tail: str) -> list[_Clause]:
    if len(core_bet_ids) < 2:
        return []
    pairs = list(combinations(core_bet_ids, 2))
    rho = sum(float(sctx.g.C[a, b]) for a, b in pairs) / len(pairs)
    if rho < _DEK_CLUSTER_RHO_FLOOR:
        return []
    return [_Clause(_FORESIGHT, _pick(why_bank()["dek"]["cluster"], f"dek.cluster|{seed_tail}"))]


def _anchor_clauses(player: str, match: Mapping, seed_tail: str) -> list[_Clause]:
    """Form, matchup, and lineup dek clauses for the anchor leg, each fact-guarded.

    Only a read that backs the bet is said here: form running against it and a
    matchup opposing it stay on the per-offer Why, never in a story's dek.
    """
    bank = why_bank()["dek"]
    bet = match.get("Bet")
    noun = stat_noun(match["League"], match["Stat"])
    clauses = []
    avg5 = _num(match, "Avg 5")
    if avg5 is not None and _num(match, "Line") is not None:
        branch = _form_branch(avg5, bet)
        if not branch.endswith("_against"):
            text = _pick(bank["form"][branch], f"dek.form|{seed_tail}")
            clauses.append(_Clause(_FORM, text.format(p=player, noun=noun)))
    dvpoa, opponent = _num(match, "DVPOA"), _opponent(match)
    if dvpoa is not None and abs(dvpoa) >= _DVPOA_NOTE_FLOOR and opponent:
        gives = dvpoa > 0
        if gives == (bet == "Over"):
            branch = "gives" if gives else "takes"
            text = _pick(bank["matchup"][branch], f"dek.matchup|{seed_tail}")
            clauses.append(_Clause(_MATCHUP, text.format(p=player, opp=opponent, noun=noun)))
    lineup_clause = _dek_lineup_clause(player, match, seed_tail)
    if lineup_clause:
        clauses.append(_Clause(_LINEUP, lineup_clause))
    return clauses


def _dek_lineup_clause(player: str, match: Mapping, seed_tail: str) -> str:
    """The anchor's batting slot, said as posted or usual and named with the starter's hand."""
    slot, lineup = batting_slot(match.get("Position")), _text(match, "Lineup")
    if slot is None or not lineup:
        return ""
    throws = why_bank()["hands"].get(_text(match, "Opp Hand"), "")
    branch = f"{lineup}_hand" if throws else lineup
    template = _pick(why_bank()["dek"]["lineup"][branch], f"dek.lineup|{seed_tail}")
    return template.format(p=player, slot=slot, throws=throws)


def _dek_anchor(
    core_bet_ids: Sequence[int],
    sctx,
    index: Mapping[tuple, Mapping],
    stat_by_label: dict,
    lead_player: str,
) -> tuple[str, Mapping] | None:
    """The dek's subject and its offer record: the lead's leg, else the likeliest player's."""
    players = [i for i in core_bet_ids if not team_legs.is_line(sctx.bet_df[i])]
    if not players:
        return None
    anchor_id = max(
        players,
        key=lambda i: (sctx.bet_df[i]["Player"] == lead_player, float(sctx.g.p_fit[i])),
    )
    row = sctx.bet_df[anchor_id]
    match = index.get(offer_key(lower_leg(row, stat_by_label, sctx.league)))
    if match is None:
        return None
    return row["Player"], match
