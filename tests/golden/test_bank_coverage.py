"""Coverage, grammar and leak pins for the story word tables.

``stat_words.json`` words every market a board posts in its own league's terms, and
``why_bank.json`` holds the frames and clauses every league shares, so it may hold no
sport's own word at all. A phrase must read for one player and for several, keep the
headline cap behind the longest name, and say no figure, no machinery and no time of day:
games are played at every hour.
"""

from __future__ import annotations

import ast
import importlib.resources as pkg_resources
import json
import re
from pathlib import Path

import pandas as pd

from sportstradamus import data
from sportstradamus.prediction.stories import attach_offer_why, compose
from sportstradamus.prediction.stories.bank import (
    stat_words,
    team_assets,
    team_nickname,
    why_bank,
)
from sportstradamus.prediction.stories.compose import thesis_variants
from sportstradamus.prediction.stories.context import Leg

_SLOT_RE = re.compile(r"\{([^{}]*)\}")
_VERB_ENDING_RE = re.compile(r"\((e?s)\)")
_OVER_WORD_RE = re.compile(r"\b(over|overs)\b", re.I)
_UNDER_WORD_RE = re.compile(r"\b(under|unders)\b", re.I)
_BET_WORD_RE = re.compile(r"\b(over|overs|under|unders)\b", re.I)
# The narrator knows sports and the future and nothing of computers or arithmetic (owner,
# 2026-12-19): no story text names the machinery behind a read or prints a figure.
_MACHINE_WORD_RE = re.compile(r"\b(sims?|simulations?|simulated|models?)\b", re.I)
_DIGIT_RE = re.compile(r"\d")
_TIME_OF_DAY_RE = re.compile(r"\b(nights?|tonight|evening|afternoon|morning|today)\b", re.I)
# "all are held" does not read, so the form naming several players needs a plain verb.
_BE_VERB_RE = re.compile(r"^(is|are|was|were)\b")

# Words only one sport says. A word two sports share (points, assists, hits, shots, blocks,
# steals, runs) marks neither.
_SPORT_WORDS = {
    "basketball": r"rebounds?|threes|a three|from three|three-point|fouls?|baskets?|free throws?",
    "football": r"yards?|touchdowns?|sacks?|fumbles?|football|end zone|pocket|catch(es)?"
    r"|carries|targets|completions?|interceptions?|first downs?",
    "hockey": r"goals?|puck|ice|net|scoresheet|faceoff|power-play|saves?",
    "baseball": r"innings?|strikeouts?|rbis?|bases?|walks?|pitch(es)?|home runs?|hitless"
    r"|singles?|doubles?|triples?|plate|outs",
}
_SPORT = {
    "NBA": "basketball",
    "WNBA": "basketball",
    "NFL": "football",
    "NHL": "hockey",
    "MLB": "baseball",
}
# Baseball's lineup clauses are said only of an MLB hitter (``Lineup`` is filled for no
# one else), so they alone may speak baseball in the shared bank.
_BASEBALL_ONLY_CLAUSES = {"lineup", "lineup_usual"}

# The longest name a board posts runs to three words.
_LONG_NAME = "Jaren Jackson Jr."
# The headline cap the owner set on 2026-12-26.
_MAX_HEADLINE_WORDS = 16
_MAX_WHY_WORDS = 25


def _foreign_words(league: str) -> re.Pattern:
    others = [words for sport, words in _SPORT_WORDS.items() if sport != _SPORT[league]]
    return re.compile(rf"\b({'|'.join(others)})\b", re.I)


def _league_phrases(league: str):
    """Every ``(market, side, low, phrase)`` a league's legs can be said with."""
    table = stat_words()[league]
    for market, words in table["markets"].items():
        for side in ("over", "under"):
            for phrase in words.get(side, table[side]):
                yield market, side, False, phrase
            for phrase in words.get("low", {}).get(side, []):
                yield market, side, True, phrase


def _walk_why_branches():
    """Yield ``((section, clause, branch | None), variants)`` over the case and dek clauses."""
    bank = why_bank()
    for section in ("why", "dek"):
        for clause, branches in bank[section].items():
            if isinstance(branches, list):
                yield (section, clause, None), branches
                continue
            for branch, variants in branches.items():
                yield (section, clause, branch), variants


def _headline_frames():
    for frame in why_bank()["headline"].values():
        yield from [frame] if isinstance(frame, str) else frame.values()


def _shared_texts():
    """Every string of the bank all leagues share, with the clause it belongs to."""
    bank = why_bank()
    for (_, clause, _), variants in _walk_why_branches():
        yield from ((clause, variant) for variant in variants)
    for frame in _headline_frames():
        yield "headline", frame
    for group in ("scripts", "counts", "pronouns", "hands"):
        for value in bank[group].values():
            yield from ((group, text) for text in ([value] if isinstance(value, str) else value))


def test_every_posted_market_has_its_leagues_words():
    """The table words exactly the markets a board can post, league by league, so a leg
    never falls to its display name and no entry outlives its market."""
    posted = json.loads((pkg_resources.files(data) / "config/market_display.json").read_text())
    assert set(stat_words()) == set(_SPORT)
    for league, table in stat_words().items():
        assert set(table["markets"]) == set(posted[league]), league
        for side in ("over", "under"):
            assert len(table[side]) >= 2, (league, side)
        for market, words in table["markets"].items():
            assert words["noun"], (league, market)
            assert set(words) <= {"noun", "over", "under", "low"}, (league, market)
            assert set(words.get("low", {"over": 0, "under": 0})) == {"over", "under"}


def test_every_phrase_reads_for_one_player_and_for_several():
    """A phrase marks one verb ending, opens on a plain verb, takes only the noun, and
    names no bet side: the verb says which way."""
    for league in stat_words():
        for market, side, _low, phrase in _league_phrases(league):
            where = (league, market, side, phrase)
            assert len(_VERB_ENDING_RE.findall(phrase.split()[0])) == 1, where
            assert len(_VERB_ENDING_RE.findall(phrase)) == 1, where
            assert not _BE_VERB_RE.match(phrase), where
            assert set(_SLOT_RE.findall(phrase)) <= {"noun"}, where
            assert not _BET_WORD_RE.search(phrase), where


def test_every_legs_headline_keeps_the_cap_in_its_own_leagues_words():
    """Each market, side and kind of line, alone and beside two more legs behind the longest
    name: within the cap, starting on the name, and free of every other sport's words."""
    for league in stat_words():
        foreign = _foreign_words(league)
        seen = {(market, side, low) for market, side, low, _ in _league_phrases(league)}
        for market, side, low in sorted(seen):
            leg = Leg(_LONG_NAME, side.title(), 0.5 if low else 5.5, market, league)
            others = [
                Leg(name, "Over", 5.5, "fantasy points prizepicks", "NBA")
                for name in ("Other One", "Other Two")
            ]
            for legs in ([leg], [leg, *others]):
                variants, _ = thesis_variants(legs, lead=_LONG_NAME)
                for headline in variants:
                    where = (league, market, side, headline)
                    assert headline.startswith(_LONG_NAME), where
                    assert len(headline.split()) <= _MAX_HEADLINE_WORDS, where
                    assert "{" not in headline and "(" not in headline, where
                    assert not foreign.search(headline.removeprefix(_LONG_NAME)), where


def test_every_offers_case_keeps_the_cap_in_its_own_leagues_words():
    """Every clause at once, for each market: the case stays within its cap, prints no
    figure, and names the stat and the opponent in the league's own words."""
    for league, table in stat_words().items():
        team = min(team_assets()[league])
        rows = [
            {
                "League": league,
                "Date": "2026-06-13",
                "Player": "A Player",
                "Market": market,
                "Stat": market,
                "Opponent": team,
                "Bet": "Over",
                "Line": 1.5,
                "Avg 5": 0.6,
                "Avg H2H": 0.5,
                "DVPOA": 0.2,
                "Fit Prob": 0.61,
                "Market Prob": 0.52,
                "Sim Prob": 0.63,
                "Script": "wins",
                "Script Team": team,
            }
            for market in table["markets"]
        ]
        foreign = _foreign_words(league)
        nickname = team_nickname(league, team)
        for why in attach_offer_why(pd.DataFrame(rows))["Why"]:
            assert 0 < len(why.split()) <= _MAX_WHY_WORDS, why
            assert not _DIGIT_RE.search(why.replace(nickname, "")), why
            assert not foreign.search(why.replace(nickname, "")), (league, why)


def test_the_shared_bank_speaks_no_sports_own_words():
    """A clause every league says may hold no word only one sport uses."""
    any_sport = re.compile(rf"\b({'|'.join(_SPORT_WORDS.values())})\b", re.I)
    for clause, text in _shared_texts():
        if clause not in _BASEBALL_ONLY_CLAUSES:
            assert not any_sport.search(text), (clause, text)


def test_a_league_table_speaks_no_other_sports_words():
    for league, table in stat_words().items():
        foreign = _foreign_words(league)
        nouns = [words["noun"] for words in table["markets"].values()]
        phrases = [phrase for *_, phrase in _league_phrases(league)]
        for text in (*nouns, *phrases):
            assert not foreign.search(text), (league, text)


def test_no_story_text_names_the_machinery_a_figure_or_a_time_of_day():
    texts = [text for _, text in _shared_texts()]
    for league, table in stat_words().items():
        texts += [words["noun"] for words in table["markets"].values()]
        texts += [phrase for *_, phrase in _league_phrases(league)]
    for text in texts:
        assert not _MACHINE_WORD_RE.search(text), text
        assert not _DIGIT_RE.search(text), text
        assert not _TIME_OF_DAY_RE.search(text), text


# Exact slot vocabulary per why_bank branch, keyed (section, clause, branch);
# a list-valued clause (dek.cluster) carries branch None. Every variant must
# use exactly these slots — the facts are the clause.
_WHY_SLOTS = {
    ("why", "form", "above_for"): {"pronoun"},
    ("why", "form", "above_against"): {"pronoun"},
    ("why", "form", "below_for"): {"pronoun"},
    ("why", "form", "below_against"): {"pronoun"},
    ("why", "form", "at_line"): {"pronoun"},
    ("why", "form_h2h", "above"): {"opp"},
    ("why", "form_h2h", "below"): {"opp"},
    ("why", "matchup", "gives"): {"opp", "noun"},
    ("why", "matchup", "takes"): {"opp", "noun"},
    ("why", "foresight", "strong"): {"side"},
    ("why", "foresight", "lean"): {"side"},
    ("why", "foresight", "doubt"): {"side"},
    ("why", "foresight_even", "script"): {"side", "script"},
    ("why", "foresight_script", "for"): {"script"},
    ("why", "foresight_script", "against"): {"script"},
    ("why", "edge", "model_ahead"): {"side"},
    ("why", "edge", "book_back"): {"side"},
    ("why", "ev", "solo"): set(),
    ("why", "lineup", "platoon_edge"): {"slot", "throws"},
    ("why", "lineup", "same_side"): {"slot", "throws"},
    ("why", "lineup", "switch"): {"slot", "throws"},
    ("why", "lineup", "slot_only"): {"slot"},
    ("why", "lineup_usual", "platoon_edge"): {"slot", "throws"},
    ("why", "lineup_usual", "same_side"): {"slot", "throws"},
    ("why", "lineup_usual", "switch"): {"slot", "throws"},
    ("why", "lineup_usual", "slot_only"): {"slot"},
    ("dek", "cluster", None): set(),
    ("dek", "together", None): {"script"},
    ("dek", "form", "above_for"): {"p", "noun"},
    ("dek", "form", "below_for"): {"p", "noun"},
    ("dek", "form", "at_line"): {"p", "noun"},
    ("dek", "matchup", "gives"): {"p", "opp", "noun"},
    ("dek", "matchup", "takes"): {"p", "opp", "noun"},
    ("dek", "lineup", "posted"): {"p", "slot"},
    ("dek", "lineup", "posted_hand"): {"p", "slot", "throws"},
    ("dek", "lineup", "usual"): {"p", "slot"},
    ("dek", "lineup", "usual_hand"): {"p", "slot", "throws"},
}
# The fewest variants a branch needs for the seeded rotation to vary it.
_MIN_VARIANTS: int = 2


def test_why_bank_branch_inventory_slots_and_style():
    """Every branch the code picks exists with exactly its facts as slots, is deep enough to
    rotate, and renders mid-sentence: no trailing period, no leading capital but a slot's
    own or the narrator's "I"."""
    seen = dict(_walk_why_branches())
    assert set(seen) == set(_WHY_SLOTS)
    for key, variants in seen.items():
        assert len(variants) >= _MIN_VARIANTS, key
        assert len(set(variants)) == len(variants), key
        for variant in variants:
            assert set(_SLOT_RE.findall(variant)) == _WHY_SLOTS[key], (key, variant)
            assert not variant.endswith("."), (key, variant)
            assert variant[0] == "{" or variant[0].islower() or variant.startswith("I "), variant


def test_headline_frames_take_only_what_the_composer_fills():
    slots = {slot for frame in _headline_frames() for slot in _SLOT_RE.findall(frame)}
    filled = {"p", "predicate", "a", "b", "head", "last", "names", "clause", "count", "team"}
    assert slots == {*filled, "pair"}
    for frame in _headline_frames():
        assert frame.startswith("{"), frame


def test_scripts_and_counts_cover_what_a_story_asks_for():
    """Each script the simulation can name has its phrases, a win's naming its team, and
    every count of legs an entry can leave unnamed has its word."""
    bank = why_bank()
    assert set(bank["scripts"]) == {"wins", "high_total", "low_total", "lopsided", "tight"}
    for script, phrases in bank["scripts"].items():
        assert phrases, script
        for phrase in phrases:
            assert set(_SLOT_RE.findall(phrase)) == ({"team"} if script == "wins" else set())
            assert phrase[0].islower() and not phrase.endswith("."), phrase
    assert set(bank["counts"]) == {str(n) for n in range(1, 13)}


def test_why_bank_side_words_follow_the_branch():
    """A bet-relative form branch implies one side (above_for and below_against are
    Overs), so its prose may name that side, never the other. Matchup branches read
    the opponent, true on either side, so they name neither. The dek carries no
    against branch: a story's dek never argues against its own bet."""
    bank = why_bank()
    over_branches = {"above_for", "below_against"}
    assert set(bank["dek"]["form"]) == {"above_for", "below_for", "at_line"}
    for section in ("why", "dek"):
        for branch, variants in bank[section]["form"].items():
            if branch == "at_line":
                continue
            wrong_side = _UNDER_WORD_RE if branch in over_branches else _OVER_WORD_RE
            for variant in variants:
                assert not wrong_side.search(variant), (section, branch, variant)
        for branch, variants in bank[section]["matchup"].items():
            for variant in variants:
                assert not _BET_WORD_RE.search(variant), (section, branch, variant)


def test_why_bank_pronouns_and_hands():
    """Both throwing hands decode to a word — a missing key renders "a -hander"."""
    pronouns = why_bank()["pronouns"]
    assert {"WNBA", "default"} <= set(pronouns)
    assert all(isinstance(v, str) and v for v in pronouns.values())
    hands = why_bank()["hands"]
    assert set(hands) == {"L", "R"}
    assert all(isinstance(v, str) and v.islower() for v in hands.values())


def test_a_team_is_said_by_its_nickname():
    said = {
        ("NBA", "POR"): "Trail Blazers",
        ("NBA", "PHI"): "76ers",
        ("NHL", "TOR"): "Maple Leafs",
        ("MLB", "ATH"): "Athletics",
        ("NFL", "KC"): "Chiefs",
        ("NFL", "ZZZ"): "ZZZ",
    }
    for (league, team), nickname in said.items():
        assert team_nickname(league, team) == nickname


def test_no_prose_literals_in_stories_source():
    """Prose lives in the JSON banks, never in code (owner directive).

    Cheap guard: no string literal in stories/*.py may carry a bank slot
    token — a template hiding in code shows up as a literal "{p}"-style
    slot. Docstrings are exempt (they may cite slot names when documenting
    the bank contract); the eyeball pass remains the real gate.
    """
    slot_re = re.compile(
        r"\{(?:p|n|team|opp|noun|predicate|clause|names|count|pronoun|side|script|slot|throws)\}"
    )
    package_dir = Path(compose.__file__).parent
    for source_path in sorted(package_dir.glob("*.py")):
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                assert not slot_re.search(node.value), (source_path.name, node.value)
