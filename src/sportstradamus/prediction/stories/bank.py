"""Story-text word tables: the JSON under ``data/config/`` and the lookups every reader shares.

Words are data, not code. ``stat_words.json`` holds, per league and market, the stat's noun
and the verb phrases a headline says a player's Over and Under with; ``why_bank.json`` holds
the headline's sentence frames, the per-offer case clauses and the story-dek clauses
(``{clause: {branch: [variants]}}``), the script phrases, pronouns and count words. This
module is the only reader and stays pure stdlib so the dashboard can import it live.
"""

import functools
import hashlib
import importlib.resources as pkg_resources
import json

from sportstradamus import data

# Nicknames that run to two words; every other team's is the last word of its name.
_TWO_WORD_NICKNAMES = frozenset(
    {
        "trail blazers",
        "red sox",
        "white sox",
        "blue jays",
        "maple leafs",
        "golden knights",
        "red wings",
        "blue jackets",
    }
)


@functools.cache
def _bank(filename: str) -> dict:
    resource = pkg_resources.files(data) / "config" / filename
    return json.loads(resource.read_text(encoding="utf-8"))


def why_bank() -> dict:
    """Sentence frames and clause variants for the headline, the per-offer case and the dek."""
    return _bank("why_bank.json")


def team_assets() -> dict:
    """Team display assets: ``{league: {abbrev: {primary, secondary, name}}}``."""
    return _bank("team_assets.json")


def stat_words() -> dict:
    """Each league's own stat words: ``{league: {over, under, markets}}``.

    ``markets`` maps a market's ``Stat`` key to its ``noun`` and, where the league's
    ``over`` / ``under`` phrases would misread it, its own; ``low`` holds the phrases for a
    line under one. A phrase marks its verb ending ("pile(s) up {noun}"): kept for one
    player, dropped for several.
    """
    return _bank("stat_words.json")


def team_nickname(league: str, team: str) -> str:
    """The team's nickname ("Celtics"); its code where the assets name no such team."""
    name = team_assets().get(league, {}).get(team, {}).get("name")
    if not name:
        return team
    words = name.split()
    last_two = " ".join(words[-2:])
    return last_two if last_two.lower() in _TWO_WORD_NICKNAMES else words[-1]


def seeded_index(seed: str, size: int) -> int:
    """The md5 rotation: a stable seed's place among ``size`` variants, never random."""
    return int(hashlib.md5(seed.encode(), usedforsecurity=False).hexdigest(), 16) % size
