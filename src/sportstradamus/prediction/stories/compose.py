"""A headline composed from an entry's legs: who, which stat, which way.

The headline says what the entry is and nothing about why: the dek names the one cause
(``why.story_dek``). Every word comes from the leg's own league in ``stat_words.json``, set
in a frame from ``why_bank.json``, so a stat is named as its sport names it and no other
sport's word can be reached. The first clause is the lead player's leg, or the likeliest
leg where nobody leads; an entry too long to say whole counts the legs it leaves unnamed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from sportstradamus.helpers import market_display_name
from sportstradamus.prediction.stories.bank import (
    seeded_index,
    stat_words,
    team_nickname,
    why_bank,
)
from sportstradamus.prediction.stories.context import Leg

# A headline's cap (owner, 2026-12-26): past it an entry counts the legs it leaves unnamed.
_MAX_WORDS: int = 16
# A line under one asks only whether the stat happens at all.
_YES_NO_LINE: float = 1.0
# The verb ending a phrase marks: "pile(s) up", "go(es) without".
_VERB_ENDING = re.compile(r"\((e?s)\)")


def thesis_variants(legs: Sequence[Leg], *, lead: str | None = None) -> tuple[list[str], int]:
    """A leg-set's headline in each of its wordings, and the seeded pick among them.

    The caller's slate pass steps on from the pick when two entries read alike, so the
    whole list comes back. ``lead`` names the player the headline opens on.
    """
    if not legs:
        return [], 0
    ordered = sorted(legs, key=lambda leg: (leg.player != lead, *_likeliest_first(leg)))
    wordings = max(len(_phrases(leg)) for leg in ordered[:2])
    fitting = sorted(
        (form for turn in range(wordings) for form in _fitting_forms(ordered, turn)),
        key=lambda form: form[0],
    )
    variants = list(dict.fromkeys(text for _, text in fitting))
    # The pick is among the wordings that say the most; the rest only break a tie on a slate.
    most_telling = len({text for rank, text in fitting if rank == fitting[0][0]})
    leg_ids = sorted(f"{leg.player}|{leg.market}|{leg.bet}" for leg in legs)
    return variants, seeded_index("|".join([*leg_ids, ordered[0].date]), most_telling)


def _likeliest_first(leg: Leg) -> tuple:
    return (-(leg.fit_prob or 0.0), leg.player, leg.market, leg.bet, leg.line)


def stat_noun(league: str, market: str) -> str:
    """The stat as its league says it mid-sentence; a market the table lacks reads as its
    display name, since a board posts a new market before anyone words it.
    """
    words = stat_words()[league]["markets"].get(market)
    return words["noun"] if words else market_display_name(league, market).lower()


def _fitting_forms(legs: Sequence[Leg], turn: int) -> list[tuple[int, str]]:
    """Each form that keeps the cap in this wording, with its rank; the shortest if none does."""
    forms = list(enumerate(_forms(legs[0], legs[1:], turn)))
    return [form for form in forms if len(form[1].split()) <= _MAX_WORDS] or forms[-1:]


def _forms(first: Leg, rest: Sequence[Leg], turn: int) -> Iterator[str]:
    """What the legs can read as, most telling first; the last is the shortest."""
    if not rest:
        yield _clause(first, turn)
        return
    frames = why_bank()["headline"]
    legs = [first, *rest]
    if _one_stat_one_way(legs):
        names = frames["names"].format(
            head=", ".join(leg.player for leg in legs[:-1]), last=legs[-1].player
        )
        yield _counted(
            frames["together"],
            len(rest),
            names=names,
            predicate=_predicate(first, turn, plural=True),
        )
    if len(rest) == 1:
        yield _pair(first, rest[0], turn)
    else:
        yield from _several(first, rest, turn)
    yield _counted(frames["rest"], len(rest), clause=_clause(first, turn))


def _several(first: Leg, rest: Sequence[Leg], turn: int) -> Iterator[str]:
    frames = why_bank()["headline"]
    if first.team and all((leg.team, leg.bet) == (first.team, first.bet) for leg in rest):
        yield frames["team"].format(
            clause=_clause(first, turn),
            count=_count(len(rest)),
            team=team_nickname(first.league, first.team),
        )
    # A leg on the other side says the entry is split, which one more name on the same
    # side would not.
    second = next((leg for leg in rest if leg.bet != first.bet), rest[0])
    yield _counted(frames["plus"], len(rest) - 1, pair=_pair(first, second, turn))


def _one_stat_one_way(legs: Sequence[Leg]) -> bool:
    """Whether one predicate is true of every leg: one stat, one side, different players."""
    asked = {(leg.league, leg.market, leg.bet, leg.line < _YES_NO_LINE) for leg in legs}
    return len(asked) == 1 and len({leg.player for leg in legs}) == len(legs)


def _counted(frames: dict, others: int, **slots: str) -> str:
    return frames["one" if others == 1 else "many"].format(count=_count(others), **slots)


def _count(number: int) -> str:
    return why_bank()["counts"][str(number)]


def _pair(first: Leg, second: Leg, turn: int) -> str:
    # The second clause takes the next wording, so two legs of one market do not echo.
    wording = turn + 1
    same_player = second.player == first.player
    said = _predicate(second, wording) if same_player else _clause(second, wording)
    frame = why_bank()["headline"]["pair"]["same" if first.bet == second.bet else "split"]
    return frame.format(a=_clause(first, turn), b=said)


def _clause(leg: Leg, turn: int) -> str:
    # A combo leg ("A + B") is several players under one name.
    predicate = _predicate(leg, turn, plural=" + " in leg.player)
    return why_bank()["headline"]["clause"].format(p=leg.player, predicate=predicate)


def _predicate(leg: Leg, turn: int, *, plural: bool = False) -> str:
    phrases = _phrases(leg)
    phrase = _VERB_ENDING.sub("" if plural else r"\1", phrases[turn % len(phrases)])
    return phrase.format(noun=stat_noun(leg.league, leg.market))


def _phrases(leg: Leg) -> list[str]:
    """The verb phrases for the leg's side: the market's own, else its league's."""
    league = stat_words()[leg.league]
    words = league["markets"].get(leg.market, {})
    side = leg.bet.lower()
    if leg.line < _YES_NO_LINE and "low" in words:
        return words["low"][side]
    return words.get(side, league[side])
