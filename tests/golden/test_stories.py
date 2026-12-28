"""Pins for ``prediction.stories``: composed headlines, the per-offer Why and the dek.

The exact-string pins freeze the ``Thesis`` / ``Why`` text for fixed fixtures, so the
composer's forms, each league's own stat words, the md5 seeding and the slate-uniqueness
pass are proven. ``Date`` is fixed because it seeds the wording.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pandas as pd

from sportstradamus.prediction.stories import attach_offer_why, attach_parlay_theses
from sportstradamus.prediction.stories.bank import why_bank
from sportstradamus.prediction.stories.compose import thesis_variants
from sportstradamus.prediction.stories.legs import enrich_legs, offer_index
from sportstradamus.prediction.stories.lineup import attach_lineup_columns
from sportstradamus.prediction.stories.why import story_dek
from sportstradamus.stats.base import Stats

_DATE = "2026-06-13"


def _legs(*specs: tuple[str, str, float, str]) -> list[dict]:
    """A ``legs`` column value from ``(player, bet, line, market)`` tuples."""
    return [
        {"league": "NBA", "player": p, "bet": b, "line": ln, "market": m, "stat": m}
        for p, b, ln, m in specs
    ]


# Two games. BOS/PHI: half-totals 120+118 = 238, BOS favored 0.74 → blowout.
# DEN/MIA: 112+112 = 224, ML ~ coin flip (0.55) → coinflip. ``Moneyline`` is the
# team's implied win probability; ``Position`` is the resolved depth-chart label.
# fmt: off
_OFFER_COLUMNS = (
    "Game", "Team", "Opponent", "Player", "Market", "Bet", "Line", "O/U", "Moneyline", "DVPOA",
    "Position", "Avg 5", "Avg H2H", "Fit Prob", "Market Prob", "EV",
)
_OFFERS = pd.DataFrame(
    [
        ("BOS/PHI", "BOS", "PHI", "Jayson Tatum", "PTS", "Over", 28.5, 120.0, 0.74, 0.10, "F1",
         3.5, 2.0, 0.59, 0.52, 1.18),
        ("BOS/PHI", "BOS", "PHI", "Jayson Tatum", "REB", "Over", 8.5, 120.0, 0.74, 0.02, "F1",
         1.0, 0.0, 0.56, 0.50, 1.10),
        ("BOS/PHI", "PHI", "BOS", "Joel Embiid", "PTS", "Under", 30.5, 118.0, 0.26, -0.08, "C1",
         -2.0, -1.5, 0.57, 0.51, 1.12),
        ("DEN/MIA", "DEN", "MIA", "Nikola Jokic", "AST", "Over", 9.5, 112.0, 0.55, 0.06, "C1",
         1.5, 0.0, 0.60, 0.53, 1.20),
        ("DEN/MIA", "DEN", "MIA", "Nikola Jokic", "REB", "Over", 12.5, 112.0, 0.55, 0.03, "C1",
         2.0, 1.0, 0.58, 0.52, 1.15),
    ],
    columns=_OFFER_COLUMNS,
).assign(League="NBA", Date=_DATE, **{"Market EV": 1.00})
_OFFERS["Stat"] = _OFFERS["Market"]
# fmt: on

# Three families: two of Tatum's markets beside an Embiid Under, the Embiid-Under /
# Tatum-Over split alone, and two of Jokic's markets.
_PARLAYS = pd.DataFrame(
    [
        {
            "Game": "BOS/PHI",
            "Family": 1.0,
            "legs": _legs(
                ("Jayson Tatum", "Over", 28.5, "PTS"),
                ("Jayson Tatum", "Over", 8.5, "REB"),
                ("Joel Embiid", "Under", 30.5, "PTS"),
            ),
        },
        {
            "Game": "BOS/PHI",
            "Family": 2.0,
            "legs": _legs(
                ("Joel Embiid", "Under", 30.5, "PTS"), ("Jayson Tatum", "Over", 28.5, "PTS")
            ),
        },
        {
            "Game": "DEN/MIA",
            "Family": 1.0,
            "legs": _legs(
                ("Nikola Jokic", "Over", 9.5, "AST"), ("Nikola Jokic", "Over", 12.5, "REB")
            ),
        },
    ]
).assign(League="NBA", Date=_DATE)


def _theses_by_family(parlays: pd.DataFrame, offers: pd.DataFrame) -> dict[tuple, str]:
    out = attach_parlay_theses(parlays.copy(), offers.copy())
    heads = out.drop_duplicates(["Game", "Family"])
    return {(r["Game"], r["Family"]): r["Thesis"] for _, r in heads.iterrows()}


def _parlay(game: str, *legs: tuple[str, str, float, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"League": "NBA", "Game": game, "Date": _DATE, "Family": 1.0, "legs": _legs(*legs)}]
    )


# Each form a headline takes: the legs as (league, team, player, stat, bet, line, fitted
# chance), the lead, and the first wording.
_HEADLINES = [
    (
        [("NFL", "BUF", "Josh Allen", "passing yards", "Over", 224.5, 0.60)],
        None,
        "Josh Allen piles up passing yards",
    ),
    (
        [
            ("NFL", "BUF", "Josh Allen", "passing yards", "Over", 224.5, 0.60),
            ("NFL", "DEN", "Bo Nix", "passing tds", "Under", 1.5, 0.55),
        ],
        "Bo Nix",
        "Bo Nix falls short on touchdown passes while Josh Allen racks up passing yards",
    ),
    (
        [
            ("NFL", "CHI", "Caleb Williams", "passing yards", "Over", 236.5, 0.55),
            ("NFL", "GB", "Jordan Love", "passing yards", "Over", 248.5, 0.58),
        ],
        None,
        "Jordan Love and Caleb Williams both pile up passing yards",
    ),
    (
        [
            ("NHL", "FLA", "Matthew Tkachuk", "goals", "Under", 0.5, 0.70),
            ("NHL", "STL", "Jimmy Snuggerud", "goals", "Under", 0.5, 0.68),
            ("NHL", "OTT", "Brady Tkachuk", "goals", "Under", 0.5, 0.66),
        ],
        None,
        "Matthew Tkachuk, Jimmy Snuggerud and Brady Tkachuk all go without a goal",
    ),
    (
        [
            ("NBA", "IND", "Pascal Siakam", "PTS", "Under", 22.5, 0.55),
            ("NBA", "IND", "Andrew Nembhard", "AST", "Under", 8.5, 0.60),
            ("NBA", "IND", "Aaron Nesmith", "REB", "Under", 4.5, 0.58),
        ],
        "Pascal Siakam",
        "Pascal Siakam falls short on points, and two more Pacers follow",
    ),
    (
        [
            ("NBA", "IND", "Pascal Siakam", "PTS", "Over", 22.5, 0.62),
            ("NBA", "IND", "Andrew Nembhard", "AST", "Over", 8.5, 0.60),
            ("NBA", "LAC", "Brook Lopez", "REB", "Under", 4.5, 0.58),
        ],
        None,
        "Pascal Siakam piles up points while Brook Lopez struggles for rebounds, plus one more",
    ),
    (
        [
            ("NBA", "POR", "Deni Avdija", "PRA", "Under", 38.5, 0.62),
            ("NBA", "BKN", "Danny Wolf", "PR", "Over", 12.5, 0.60),
            ("NBA", "POR", "Jrue Holiday", "PRA", "Over", 21.5, 0.58),
        ],
        None,
        "Deni Avdija falls short on points, rebounds and assists, and two more ride with it",
    ),
    (
        [
            ("NFL", "KC", "Patrick Mahomes", "interceptions", "Over", 0.5, 0.60),
            ("NBA", "BOS", "Jayson Tatum", "TOV", "Under", 2.5, 0.55),
        ],
        None,
        "Patrick Mahomes throws an interception while Jayson Tatum keeps the turnovers down",
    ),
    (
        [
            ("NBA", "DEN", "Nikola Jokic", "AST", "Over", 9.5, 0.60),
            ("NBA", "DEN", "Nikola Jokic", "REB", "Over", 12.5, 0.58),
        ],
        None,
        "Nikola Jokic piles up assists and racks up rebounds",
    ),
    (
        [("MLB", "NYY", "Aaron Judge", "barrels", "Over", 1.5, 0.60)],
        None,
        "Aaron Judge piles up barrels",
    ),
]


def test_a_headline_says_who_which_stat_and_which_way():
    """Each stat is said in its own league's words and on the bet's literal side, the lead
    or the likeliest leg first; a line under one reads as yes or no; and a market nobody
    has worded yet reads as its board name."""
    columns = ["League", "Team", "Player", "Stat", "Bet", "Line", "Fit Prob"]
    for specs, lead, headline in _HEADLINES:
        offers = pd.DataFrame(specs, columns=columns).assign(Date=_DATE)
        legs = [
            {"league": league, "player": player, "stat": stat, "bet": bet, "line": line}
            for league, _, player, stat, bet, line, _ in specs
        ]
        variants, pick = thesis_variants(enrich_legs(legs, offer_index(offers)), lead=lead)
        assert variants[0] == headline
        assert 0 <= pick < len(variants) == len(set(variants))


def test_why_exact_strings():
    out = attach_offer_why(_OFFERS.copy())
    whys = {(r["Player"], r["Market"], r["Bet"]): r["Why"] for _, r in out.iterrows()}
    # The matchup clause is the one the cap drops here: form and the price outrank it.
    assert whys[("Jayson Tatum", "PTS", "Over")] == (
        "His recent games run past this line, and above it against the 76ers. My read likes "
        "the over more than the books do."
    )
    assert whys[("Joel Embiid", "PTS", "Under")] == (
        "His recent games run short of this line, with the Celtics matchup holding points "
        "down. The books undersell the under, by my read."
    )
    assert whys[("Nikola Jokic", "AST", "Over")] == (
        "His recent games keep clearing this line, with the Heat matchup pointing to more "
        "assists. My read likes the over more than the books do."
    )


# One row per way a case can be built: every clause at once, each foresight branch, a script
# of each kind, and the lineup clauses beside them.
_FULL_CASE = {
    "League": "MLB",
    "Date": _DATE,
    "Player": "Aaron Judge",
    "Market": "total bases",
    "Stat": "total bases",
    "Opponent": "BOS",
    "Bet": "Over",
    "Line": 1.5,
    "Avg 5": 0.6,
    "Avg H2H": 0.5,
    "DVPOA": 0.2,
    "Position": "B3",
    "Bats": "R",
    "Opp Hand": "L",
    "Lineup": "posted",
    "Fit Prob": 0.61,
    "Market Prob": 0.52,
    "Sim Prob": 0.63,
    "Script": "wins",
    "Script Team": "NYY",
}
_CASES = [
    ({}, "strong", "wins"),
    ({"Sim Prob": 0.55, "Script": "high_total", "Script Team": ""}, "lean", "high_total"),
    ({"Sim Prob": 0.41, "Script": "tight", "Script Team": ""}, "doubt", "tight"),
    ({"Sim Prob": 0.50, "Script": "lopsided", "Script Team": ""}, None, "lopsided"),
    ({"Sim Prob": 0.50, "Script": "", "Script Team": ""}, None, ""),
    ({"Sim Prob": 0.66, "Script": "", "Lineup": "usual", "Bet": "Under"}, "strong", ""),
]


def test_a_case_keeps_its_cap_says_no_figure_and_voices_the_foresight():
    """Every clause at once still fits the cap, in words alone, and the foresight clause
    follows the simulated chance: a lean either way, or near even only a script that tips it."""
    bank = why_bank()
    for changed, branch, script in _CASES:
        row = {**_FULL_CASE, **changed}
        why = attach_offer_why(pd.DataFrame([row]))["Why"].iloc[0]
        assert len(why.split()) <= 25, why
        assert not re.search(r"\d", why), why
        side, said = row["Bet"].lower(), why.lower()
        phrases = {v.format(team="Yankees").lower() for v in bank["scripts"].get(script, [])}
        if branch:
            spoken = bank["why"]["foresight"][branch]
            assert any(v.format(side=side).lower() in said for v in spoken), why
        elif script:
            even = bank["why"]["foresight_even"]["script"]
            assert any(v.format(side=side, script=p) in said for v in even for p in phrases), why
        else:
            spoken = [v for group in bank["why"]["foresight"].values() for v in group]
            assert not any(v.format(side=side).lower() in said for v in spoken), why
        if branch and script:
            assert any(p in said for p in phrases), (why, phrases)


def test_the_edge_clause_reads_the_fitted_chance_not_the_models():
    """The model likes the side more than the book does and the fit likes it less."""
    row = {"Player": "A", "Market": "PTS", "Bet": "Over", "Line": 20.5, "Date": _DATE}
    row |= {"Win Prob": 0.66, "Fit Prob": 0.45, "Market Prob": 0.52}
    why = attach_offer_why(pd.DataFrame([row]))["Why"].iloc[0]
    spoken = why_bank()["why"]["edge"]["book_back"]
    assert any(v.format(side="over").lower() in why.lower() for v in spoken), why


def test_why_ev_fallback_and_wnba_pronoun():
    """No ``Books P`` column ⇒ edge clause comes from the EV multiples; WNBA reads "her"."""
    row = pd.DataFrame(
        [
            {
                "Player": "Solo Star",
                "Market": "REB",
                "Bet": "Under",
                "Line": 6.5,
                "Avg 5": None,
                "DVPOA": None,
                "Fit Prob": 0.72,
                "EV": 1.41,
                "Market EV": 1.41,
            }
        ]
    )
    assert attach_offer_why(row)["Why"].iloc[0] == "The payout outweighs the risk, by my read."
    wnba = pd.DataFrame(
        [
            {
                "League": "WNBA",
                "Player": "A. Wilson",
                "Market": "PTS",
                "Bet": "Over",
                "Line": 22.5,
                "Avg 5": 3.0,
                "Date": _DATE,
            }
        ]
    )
    assert "her" in attach_offer_why(wnba)["Why"].iloc[0].lower().split()


def _star_offer(game, team, opp, player, pos, market="PTS", line=25.5, bet="Over") -> dict:
    return {
        "League": "NBA",
        "Game": game,
        "Date": _DATE,
        "Team": team,
        "Opponent": opp,
        "Player": player,
        "Market": market,
        "Stat": market,
        "Bet": bet,
        "Line": line,
        "O/U": 112.0,
        "Moneyline": 0.5,
        "DVPOA": 0.0,
        "Position": pos,
    }


def test_slate_uniqueness_guaranteed():
    """No two leg-sets in the same (League, Date) share a thesis."""
    games = [("AAA/BBB", "AAA", "BBB", "Star One"), ("CCC/DDD", "CCC", "DDD", "Star Two")]
    games.append(("EEE/FFF", "EEE", "FFF", "Star Three"))
    offers = pd.DataFrame([_star_offer(g, t, o, p, "G1") for g, t, o, p in games])
    parlays = pd.concat(
        [_parlay(g, (p, "Over", 25.5, "PTS"), (p, "Over", 5.5, "REB")) for g, _, _, p in games],
        ignore_index=True,
    )
    heads = list(_theses_by_family(parlays, offers).values())
    assert len(set(heads)) == len(heads)
    assert all(heads)


def test_theses_and_whys_are_deterministic_across_calls():
    """The md5 variant rotation is a pure function of the row — reruns are identical."""
    a = attach_parlay_theses(_PARLAYS.copy(), _OFFERS.copy())["Thesis"].tolist()
    b = attach_parlay_theses(_PARLAYS.copy(), _OFFERS.copy())["Thesis"].tolist()
    assert a == b
    assert (
        attach_offer_why(_OFFERS.copy())["Why"].tolist()
        == attach_offer_why(_OFFERS.copy())["Why"].tolist()
    )


def test_degenerate_inputs_degrade_gracefully():
    """Empty frames gain their columns, unparseable legs a blank thesis, and a leg whose
    offer carries no game still a headline."""
    empty_parlays = pd.DataFrame(columns=["League", "Game", "Family", "Date", "legs"])
    empty_offers = pd.DataFrame(
        columns=["League", "Game", "Player", "Market", "Stat", "Bet", "Line"]
    )
    assert "Thesis" in attach_parlay_theses(empty_parlays, empty_offers).columns
    assert "Why" in attach_offer_why(empty_offers).columns
    unparsed = pd.DataFrame(
        [{"League": "NBA", "Game": "X/Y", "Date": _DATE, "Family": 1.0, "legs": None}]
    )
    assert attach_parlay_theses(unparsed, pd.DataFrame())["Thesis"].iloc[0] == ""
    offers_no_game = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Player": "Lone Star",
                "Market": "PTS",
                "Stat": "PTS",
                "Bet": "Over",
                "Line": 25.5,
            }
        ]
    )
    parlays = _parlay("L/M", ("Lone Star", "Over", 25.5, "PTS"))
    assert _theses_by_family(parlays, offers_no_game)[("L/M", 1.0)]


def _case_and_dek(facts: dict) -> tuple[str, str]:
    """One offer's case, and the dek of a story whose only leg is that offer."""
    offers = pd.DataFrame([facts])
    leg = {key: facts[key] for key in ("Player", "Bet", "Line", "Market")}
    sctx = SimpleNamespace(
        league=facts["League"], date=_DATE, bet_df={0: leg}, g=SimpleNamespace(p_fit=[0.5])
    )
    dek = story_dek([0], sctx, offer_index(offers), {}, "")
    return attach_offer_why(offers)["Why"].iloc[0], dek


def _sentences(variants: list[str], **said: str) -> set[str]:
    """Each variant as a case says it alone: capitalized, with its full stop."""
    texts = (variant.format(**said) for variant in variants)
    return {text[0].upper() + text[1:] + "." for text in texts}


def test_why_and_dek_clauses_are_bet_factual():
    """The per-offer matchup says what the defense does with the stat, true on either side
    of the bet; form running above the line cuts against an Under. The dek carries only the
    clauses that back the bet."""
    bank = why_bank()
    offer = {"League": "NBA", "Player": "Joel Embiid", "Market": "PTS", "Stat": "PTS"}
    offer |= {"Opponent": "BOS", "Bet": "Under", "Line": 30.5}
    said = {"opp": "Celtics", "noun": "points"}
    for dvpoa, branch, in_dek in ((-0.10, "takes", True), (0.10, "gives", False)):
        why, dek = _case_and_dek({**offer, "DVPOA": dvpoa})
        assert why in _sentences(bank["why"]["matchup"][branch], **said)
        expected = {v.format(p="Joel Embiid", **said) for v in bank["dek"]["matchup"][branch]}
        assert dek in expected if in_dek else dek == ""
    # A market the board's map lacks has no league key to name the stat by.
    assert attach_offer_why(pd.DataFrame([{**offer, "DVPOA": 0.10, "Stat": None}]))["Why"][0] == ""
    for avg5, branch, in_dek in ((2.0, "above_against", False), (-2.0, "below_for", True)):
        why, dek = _case_and_dek({**offer, "Avg 5": avg5})
        assert why in _sentences(bank["why"]["form"][branch], pronoun="his")
        if in_dek:
            assert dek in {v.format(p="Joel Embiid", **said) for v in bank["dek"]["form"][branch]}
        else:
            assert dek == ""


# Two Luis Garcias, a batter and a pitcher — the registry is id-keyed, so a
# single name map would let the pitcher shadow the hitter's batting side. The two
# Max Muncys are the same collision within one role, and they disagree.
_MLB_PLAYERS = {
    592450: {"name": "Aaron Judge", "bats": "R"},
    605141: {"name": "Mookie Betts", "bats": "R"},
    677651: {"name": "Luis Garcia", "bats": "L"},
    571970: {"name": "Max Muncy", "bats": "L"},
    676059: {"name": "Max Muncy", "bats": "R"},
    543037: {"name": "Gerrit Cole", "throws": "R"},
    472610: {"name": "Luis Garcia", "throws": "R"},
}
# NYY and HOU have a probable starter and a posted card; LAD has neither yet.
_MLB_UPCOMING = {
    "NYY": {"Opponent Pitcher": "Gerrit Cole", "Batting Order": ["Aaron Judge"]},
    "HOU": {"Opponent Pitcher": "Luis Garcia", "Batting Order": ["Mookie Betts"]},
    "LAD": {"Opponent Pitcher": "", "Batting Order": []},
}


def _fake_mlb() -> Stats:
    """A ``Stats`` holding the ``StatsMLB`` data ``attach_lineup_columns`` reads."""
    mlb = Stats()
    mlb.players = _MLB_PLAYERS
    mlb.upcoming_games = _MLB_UPCOMING
    return mlb


def _mlb_offer(*, position="B3", bats="R", opp_hand="L", lineup="posted") -> pd.DataFrame:
    """One MLB hitter offer already carrying the lineup columns."""
    return pd.DataFrame(
        [
            {
                "League": "MLB",
                "Date": _DATE,
                "Team": "NYY",
                "Player": "Aaron Judge",
                "Market": "total bases",
                "Stat": "total bases",
                "Bet": "Over",
                "Line": 1.5,
                "Avg 5": 0.6,
                "Position": position,
                "Bats": bats,
                "Opp Hand": opp_hand,
                "Lineup": lineup,
            }
        ]
    )


def _lineup_variants(family: str, branch: str, **slots: str) -> set[str]:
    return {variant.format(**slots) for variant in why_bank()["why"][family][branch]}


def test_lineup_clause_reads_the_slot_and_the_platoon_split():
    """A posted slot is tonight's card; a usual one is only the modal slot get_depth fell
    back to, and each has its own clause family. An unresolved starter arrives as NaN off
    the parquet, not a blank string, and reads as the slot alone."""
    cases = [
        ("L", "R", "platoon_edge", {"throws": "right"}),
        ("R", "R", "same_side", {"throws": "right"}),
        ("S", "R", "switch", {"throws": "right"}),
        ("R", "", "slot_only", {}),
        ("R", float("nan"), "slot_only", {}),
    ]
    for lineup, family in (("posted", "lineup"), ("usual", "lineup_usual")):
        for bats, opp_hand, branch, slots in cases:
            offer = _mlb_offer(bats=bats, opp_hand=opp_hand, lineup=lineup)
            why = attach_offer_why(offer)["Why"].iloc[0]
            assert "third" in why, (lineup, branch)
            variants = _lineup_variants(family, branch, slot="third", **slots)
            assert any(v in why for v in variants), why
            if branch == "slot_only":
                assert "-hander" not in why
    # The modal slot is habit, so none of the posted-card wording may appear.
    why = attach_offer_why(_mlb_offer(lineup="usual"))["Why"].iloc[0]
    posted = _lineup_variants("lineup", "platoon_edge", slot="third", throws="left")
    assert not any(v in why for v in posted), why


def test_dek_names_the_posted_batting_slot():
    """A hitter-anchored story's subhead carries the batting order and the starter's hand.

    ``story_dek`` reads only ``date``, ``bet_df``, and ``g.p_fit`` off the
    scoring context for a single-leg core (the cluster clause needs two legs).
    """
    sctx = SimpleNamespace(
        league="MLB",
        date=_DATE,
        bet_df={0: {"Player": "Aaron Judge", "Bet": "Over", "Line": 1.5, "Market": "total bases"}},
        g=SimpleNamespace(p_fit=[0.61]),
    )
    dek = story_dek([0], sctx, offer_index(_mlb_offer()), {}, "")
    assert "Aaron Judge" in dek
    assert "third" in dek and "left" in dek


def test_a_dek_keeps_its_cap_says_no_figure_and_names_the_binding_script():
    """With every clause on hand the dek still fits its cap in words alone, and the script
    that lifts its legs, a win named by the team's nickname, is the clause it keeps first."""
    sctx = SimpleNamespace(
        league="MLB",
        date=_DATE,
        bet_df={0: {"Player": "Aaron Judge", "Bet": "Over", "Line": 1.5, "Market": "total bases"}},
        g=SimpleNamespace(p_fit=[0.61]),
    )
    read = SimpleNamespace(script="wins", team="NYY")
    dek = story_dek([0], sctx, offer_index(_mlb_offer().assign(DVPOA=0.2)), {}, "", read)
    clauses = dek.split(" · ")
    # The cap counts words; the dot between clauses is not one.
    assert sum(len(clause.split()) for clause in clauses) <= 20, dek
    assert not re.search(r"\d", dek), dek
    assert "Yankees" in clauses[0]


def test_attach_lineup_columns_reads_the_posted_order_and_probable_starter():
    """Posted vs usual, the no-starter blank, and the rows that carry no lineup at all.

    The NBA row is the reason the League check exists: ``B1`` is a bench label
    there, not a leadoff hitter. The two Luis Garcia rows cover the cross-role
    name collision from both sides — the hitter keeps his own batting side, and
    the pitcher of that name still resolves as a starter's throwing hand. Max
    Muncy is the same-role collision: two batters, opposite sides, so the side is
    dropped rather than guessed at.
    """
    offers = pd.DataFrame(
        [
            {"League": "MLB", "Team": "NYY", "Player": "Aaron Judge", "Position": "B3"},
            {"League": "MLB", "Team": "NYY", "Player": "Mookie Betts", "Position": "B1"},
            {"League": "MLB", "Team": "LAD", "Player": "Mookie Betts", "Position": "B2"},
            {"League": "MLB", "Team": "NYY", "Player": "Luis Garcia", "Position": "B4"},
            {"League": "MLB", "Team": "NYY", "Player": "Max Muncy", "Position": "B5"},
            {"League": "MLB", "Team": "HOU", "Player": "Mookie Betts", "Position": "B2"},
            {"League": "MLB", "Team": "NYY", "Player": "Gerrit Cole", "Position": "P"},
            {"League": "NBA", "Team": "BOS", "Player": "Jayson Tatum", "Position": "B1"},
        ]
    ).assign(Date=_DATE)
    out = attach_lineup_columns(offers, {"MLB": _fake_mlb()})
    assert out[["Bats", "Opp Hand", "Lineup"]].to_numpy().tolist() == [
        ["R", "R", "posted"],
        ["R", "R", "usual"],
        ["R", "", "usual"],
        ["L", "R", "usual"],
        ["", "R", "usual"],
        ["R", "R", "posted"],
        ["", "", ""],
        ["", "", ""],
    ]
    # Out of season MLB is never loaded, so every row keeps blank lineup columns.
    unloaded = attach_lineup_columns(offers.iloc[:1].copy(), {"NBA": _fake_mlb()})
    assert unloaded[["Bats", "Opp Hand", "Lineup"]].to_numpy().tolist() == [["", "", ""]]
    empty = attach_lineup_columns(pd.DataFrame(), {"MLB": _fake_mlb()})
    assert {"Bats", "Opp Hand", "Lineup"} <= set(empty.columns)


def test_attach_lineup_columns_reads_the_game_of_the_rows_own_date():
    """Judge is on tonight's card against a right-hander; tomorrow his team faces a
    left-hander and no card is posted yet.
    """
    tomorrow = "2026-06-14"
    mlb = _fake_mlb()
    mlb.players = _MLB_PLAYERS | {1: {"name": "Lefty Arm", "throws": "L"}}
    mlb.upcoming_games_by_date = {
        ("NYY", _DATE): _MLB_UPCOMING["NYY"],
        ("NYY", tomorrow): {"Opponent Pitcher": "Lefty Arm", "Batting Order": []},
    }
    judge = {"League": "MLB", "Team": "NYY", "Player": "Aaron Judge", "Position": "B3"}
    offers = pd.DataFrame([judge | {"Date": _DATE}, judge | {"Date": tomorrow}])

    out = attach_lineup_columns(offers, {"MLB": mlb})

    assert out[["Opp Hand", "Lineup"]].to_numpy().tolist() == [["R", "posted"], ["L", "usual"]]
