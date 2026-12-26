"""Pins for the v2 thesis engine and the game-context layer it routes on.

``build_game_context`` aggregates the finished offers frame into one row per
``(League, Game, Date)``: the league-relative game shape, derived spread, favorite,
and positional DVPOA edges. ``classify_shape`` is the league-agnostic ratio-band
classifier that replaced v1's per-league ``_TOTAL_BANDS`` (which mis-fired because the
snapshot ``O/U`` is the team half-total, not the raw game total). The routing pins are
bank-free: they prove the engine picks archetype, subject, direction, and category from a
leg-set + game context; a slip with no standout player routes to ``game-script``, never
an arbitrary alphabetical "star".
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import io
import json
import re
from itertools import combinations

import pandas as pd

from sportstradamus import data
from sportstradamus.prediction.parlay import leg_market_map
from sportstradamus.prediction.stories import engine
from sportstradamus.prediction.stories.context import (
    GameCtx,
    Leg,
    build_game_context,
    classify_shape,
    ctx_from_row,
    ctxs_from_frame,
)
from sportstradamus.prediction.stories.engine import (
    _city_from_name,
    _direction,
    _home_city,
    _localize_g,
    _stack_focus,
    _subject_legs,
    route,
    thesis_variants,
)
from sportstradamus.prediction.stories.legs import (
    _NEGATIVE_MARKETS,
    _stat_category,
    enrich_legs,
    lower_leg,
    narrative_side,
    offer_index,
)
from sportstradamus.stats import StatsNBA, StatsNFL, StatsNHL, StatsWNBA


def test_enrich_legs_joins_offer_context():
    """The joined offer supplies the game context and win chance, the leg's own slug its
    market and valence; a leg no offer matches keeps only its parsed fields. One player's
    two markets at one line are two offers."""
    guarded = {"Player": "Guarded Guy", "Bet": "Under", "Line": 2.5, "Stat": "TOV"}
    offers = pd.DataFrame(
        [
            {"Player": "Jokic", "Bet": "Over", "Line": 9.5, "Stat": "AST", "Position": "C1"},
            {"Player": "Jokic", "Bet": "Over", "Line": 9.5, "Stat": "REB", "Position": "C2"},
            {**guarded, "Position": "G1", "Win Prob": 0.70, "Fit Prob": 0.62},
        ]
    ).assign(League="NBA", Date="2026-06-13", Game="DEN/MIA", Team="DEN")
    index = offer_index(offers)

    def leg(player, bet, line, stat):
        return {"league": "NBA", "player": player, "bet": bet, "line": line, "stat": stat}

    assists, boards = enrich_legs(
        [leg("Jokic", "Over", 9.5, "AST"), leg("Jokic", "Over", 9.5, "REB")], index
    )
    assert (assists.market, assists.position) == ("AST", "C1")
    assert (boards.market, boards.position) == ("REB", "C2")
    assert (assists.league, assists.date) == ("NBA", "2026-06-13")
    assert assists.game == "DEN/MIA" and assists.team == "DEN"
    assert assists.category == "playmaking"
    (guarded,) = enrich_legs([leg("Guarded Guy", "Under", 2.5, "TOV")], index)
    assert guarded.negative is True and guarded.fit_prob == 0.62
    assert guarded.category == "mistakes"
    (ghost,) = enrich_legs([leg("Ghost", "Under", 3.5, "PTS")], index)
    assert ghost.market == "PTS" and ghost.game is None and ghost.team is None
    assert ghost.category == "scoring"
    assert ghost.negative is False and ghost.fit_prob is None


def test_enrich_legs_reads_the_slug_when_the_offer_join_misses():
    """A display-name leg categorizes as the negative market it stands for.

    The menu path hands ``enrich_legs`` a platform display name ("INTs Thrown"),
    and the offers frame it joins against is post-remap. On a miss the leg used to
    fall back to that display name, which categorizes as ``production`` and can
    never match the exact-equality ``_NEGATIVE_MARKETS`` table — so the direction
    ``narrative_side`` hands the bank silently inverted. ``lower_leg`` carries the
    resolved slug, so both spellings of the same leg read the same.
    """
    stat_by_label = leg_market_map("NFL", "Underdog")
    rows = [
        {"Player": "Pocket Passer", "Bet": "Under", "Line": 0.5, "Market": name}
        for name in ("INTs Thrown", "interceptions")
    ]
    for leg in enrich_legs([lower_leg(row, stat_by_label) for row in rows], {}):
        assert leg.market == "interceptions"
        assert leg.category == "mistakes"
        assert leg.negative is True
        assert narrative_side(leg) == "Over"


def test_every_market_resolves_to_a_category_and_negatives_to_mistakes():
    """Every live market key resolves, and every negative-market slug lands in "mistakes"
    ahead of the needle loop: interceptions/sacks taken once read as stops, batter
    strikeouts as k's, goalsAgainst / runs allowed / hits allowed as scoring."""
    meta = json.loads(
        (pkg_resources.files(data) / "config" / "stat_meta.json").read_text(encoding="utf-8")
    )
    for market in sorted({market for markets in meta.values() for market in markets} | {"TOV"}):
        category = _stat_category(market)
        assert isinstance(category, str) and category, market
    for slug in sorted(_NEGATIVE_MARKETS):
        assert _stat_category(slug) == "mistakes", slug
    for slug in ("interceptions", "sacks taken", "batter strikeouts", "goalsAgainst"):
        assert _stat_category(slug) == "mistakes", slug
    for slug in ("runs allowed", "hits allowed", "1st inning hits allowed", "TOV"):
        assert _stat_category(slug) == "mistakes", slug
    assert _stat_category("walks") != "mistakes"
    assert _stat_category("pitcher strikeouts") == "k's"
    assert _stat_category("hits") == "scoring"
    assert _stat_category("goals") == "scoring"


def _engine_legs(*specs: tuple) -> list[Leg]:
    out = []
    for spec in specs:
        p, b, ln, m, g, t, pos, c, *extra = spec
        out.append(
            Leg(
                player=p,
                bet=b,
                line=ln,
                market=m,
                game=g,
                team=t,
                position=pos,
                category=c,
                negative=extra[0] if extra else False,
                fit_prob=extra[1] if len(extra) > 1 else None,
            )
        )
    return out


def _stack_ctxs(legs: list[Leg], rho: float = 0.3) -> dict[tuple, GameCtx]:
    ids = [f"{leg.player}|{leg.market}|{leg.bet}" for leg in legs]
    pairs = {frozenset({a, b}): rho for a, b in combinations(ids, 2)}
    game = legs[0].game
    return {("", "", game): GameCtx(league="NBA", game=game, shape="even", rho=pairs)}


_STAR_VS_FIELD = _engine_legs(
    ("Star", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring", False, 0.55),
    ("Field A", "Under", 8.5, "REB", "X/Y", "Y", "F1", "boards", False, 0.70),
    ("Field B", "Under", 4.5, "AST", "X/Y", "Y", "G2", "playmaking", False, 0.72),
)


def test_home_city_reads_location_slots_and_falls_back_to_the_matchup():
    """A locative preposition before {g}, or a venue/crowd noun after it, means the home
    city; two-word nicknames strip both words; no home team keeps the matchup."""
    assert _city_from_name("Oklahoma City Thunder") == "Oklahoma City"
    assert _city_from_name("Portland Trail Blazers") == "Portland"
    assert _city_from_name("Boston Red Sox") == "Boston"
    assert _city_from_name("LA Clippers") == "LA"
    assert _localize_g("the points pile up in {g}") == "the points pile up in {home}"
    assert _localize_g("the {g} faithful roar") == "the {home} faithful roar"
    assert _localize_g("{g} goes the distance") == "{g} goes the distance"
    out = _localize_g("{g} tips off in {g}").format(g="CHI/SEA", home="Chicago")
    assert out == "CHI/SEA tips off in Chicago"
    chi = GameCtx(league="NBA", game="CHI/SEA", home_team="CHI")
    assert _home_city(chi, "CHI/SEA") == "Chicago"
    assert _home_city(GameCtx(league="NBA", game="CHI/SEA"), "CHI/SEA") == "CHI/SEA"
    assert _home_city(None, "CHI/SEA") == "CHI/SEA"
    legs = _engine_legs(
        ("Tatum", "Over", 28.5, "PTS", "BOS/PHI", "BOS", "F1", "scoring"),
        ("Tatum", "Over", 8.5, "REB", "BOS/PHI", "BOS", "F1", "boards"),
        ("Embiid", "Under", 30.5, "PTS", "BOS/PHI", "PHI", "C1", "scoring"),
    )
    ctx = GameCtx(league="NBA", game="BOS/PHI", shape="blowout", home_team="BOS")
    rendered, idx, _ = thesis_variants(legs, {"BOS/PHI": ctx})
    assert rendered and 0 <= idx < len(rendered)
    assert all("{" not in variant for variant in rendered)


def test_player_direction_is_valence_unanimous():
    """Overs plus a TOV Under all thrive together — Over; a TOV Over beside a PTS Over
    splits the player's own legs — Mixed."""
    legs = _engine_legs(
        ("Star", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring"),
        ("Star", "Over", 6.5, "AST", "X/Y", "X", "G1", "playmaking"),
        ("Star", "Under", 2.5, "TOV", "X/Y", "X", "G1", "mistakes", True),
    )
    archetype, subject = route(legs, {("", "", "X/Y"): GameCtx(league="NBA", game="X/Y")})
    assert archetype == "player" and subject["p"] == "Star"
    assert _direction(legs) == "Over"
    split = _engine_legs(
        ("Star", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring"),
        ("Star", "Over", 2.5, "TOV", "X/Y", "X", "G1", "mistakes", True),
    )
    assert route(split, {("", "", "X/Y"): GameCtx(league="NBA", game="X/Y")})[0] == "player"
    assert _direction(split) == "Mixed"


def test_stack_focus_head_to_head_anchor_is_conviction_not_alphabet():
    """Both sides single-player: conviction picks the anchor even when the
    alphabet and the leg count both point at the other player (anti-Fox)."""
    legs = _engine_legs(
        ("Aaron Early", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring", False, 0.55),
        ("Aaron Early", "Over", 8.5, "REB", "X/Y", "X", "G1", "boards", False, 0.58),
        ("Zed Late", "Under", 30.5, "PTS", "X/Y", "Y", "C1", "scoring", False, 0.80),
    )
    assert _stack_focus(legs) == ("ContrastUnder", "Zed Late")


def test_unit_headline_names_every_position_group():
    """Every depth-chart group the resolver emits renders as a word, never its letters:
    each league's Stats.positions, and MLB's B / P (correlation labels its slots B1..B9 / P
    from the batting order)."""
    groups = [
        *(
            (stats.league, position)
            for stats in (StatsNBA(), StatsNFL(), StatsNHL(), StatsWNBA())
            for position in stats.positions
        ),
        ("MLB", "B"),
        ("MLB", "P"),
    ]
    for league, position in groups:
        legs = _engine_legs(
            ("A", "Over", 60.5, "yards", "AAA/BBB", "AAA", f"{position}1", "scoring"),
            ("B", "Over", 40.5, "yards", "AAA/BBB", "AAA", f"{position}2", "scoring"),
        )
        edges = {"AAA": {position: {"dvpoa": 0.12, "n": 2}}}
        ctx = {("", "", "AAA/BBB"): GameCtx(league=league, game="AAA/BBB", pos_edges=edges)}
        archetype, subject = route(legs, ctx)
        assert archetype == "unit", (league, position)
        word = engine._UNIT_GROUP_DISPLAY[(league, position)]
        assert subject["grp"] == word
        for variant in thesis_variants(legs, ctx)[0]:
            assert word in variant, (league, position, variant)
            assert not re.search(rf"\b{position}s?\b", variant), (league, position, variant)


def test_route_lead_hint_routes_player_on_the_lead(monkeypatch):
    """Short of a stack the lead anchors, a led cluster is the lead's own story —
    their narrative side and stat family — over a unit edge or a teammate's majority."""
    calls = []

    def fake_bank_cell(voice, archetype, shape, direction, category):
        calls.append((archetype, direction, category))
        return ["{p} carries {g}"]

    monkeypatch.setattr(engine, "bank_cell", fake_bank_cell)
    unit_pair = _engine_legs(
        ("A", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring"),
        ("B", "Over", 6.5, "AST", "X/Y", "X", "G2", "playmaking"),
    )
    edge = {
        ("", "", "X/Y"): GameCtx(
            league="NBA", game="X/Y", pos_edges={"X": {"G": {"dvpoa": 0.12, "n": 2}}}
        )
    }
    assert route(unit_pair, edge)[0] == "unit"
    variants, vi, _ = thesis_variants(unit_pair, edge, lead="B")
    assert (calls[-1], variants[vi]) == (("player", "Over", "playmaking"), "B carries X/Y")

    majority = _engine_legs(
        ("Volume", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring"),
        ("Volume", "Over", 2.5, "FG3M", "X/Y", "X", "G1", "scoring"),
        ("Lead", "Under", 9.5, "REB", "X/Y", "Y", "C1", "boards"),
    )
    plain = {("", "", "X/Y"): GameCtx(league="NBA", game="X/Y")}
    assert route(majority, plain)[1]["p"] == "Volume"
    variants, vi, _ = thesis_variants(majority, plain, lead="Lead")
    assert (calls[-1], variants[vi]) == (("player", "Under", "boards"), "Lead carries X/Y")


def test_route_lead_hint_contrast_only_when_lead_is_the_lone_side():
    """A contrast fronts its lone-side player, so it survives a lead only when that
    player is the lead — never anchored on an opponent the story isn't about."""
    assert route(_STAR_VS_FIELD, _stack_ctxs(_STAR_VS_FIELD), lead="Star") == (
        "stack",
        {"n": 3, "p": "Star", "g": "X/Y", "dir": "ContrastOver"},
    )
    teammates = _engine_legs(
        ("Star", "Over", 25.5, "PTS", "X/Y", "X", "G1", "scoring"),
        ("Mate", "Over", 8.5, "REB", "X/Y", "X", "F1", "boards"),
        ("Opp", "Under", 22.5, "PTS", "X/Y", "Y", "G1", "scoring"),
    )
    ctxs = _stack_ctxs(teammates)
    assert route(teammates, ctxs)[1] == {"n": 3, "p": "Opp", "g": "X/Y", "dir": "ContrastUnder"}
    archetype, subject = route(teammates, ctxs, lead="Star")
    assert (archetype, subject) == ("player", {"p": "Star", "g": "X/Y"})
    assert _direction(_subject_legs(teammates, "X/Y", archetype, subject)) == "Over"


def test_classify_shape_ratio_bands():
    assert classify_shape(1.10, 0.05) == "shootout"
    assert classify_shape(0.90, 0.05) == "grind"
    assert classify_shape(1.00, 0.05) == "coinflip"
    assert classify_shape(1.00, None) == "even"
    assert classify_shape(None, None) == "even"
    # A lopsided win probability beats the total band either way.
    assert classify_shape(1.00, 0.25) == "blowout"
    assert classify_shape(1.10, 0.25) == "blowout"


def test_build_game_context_two_team_game():
    """One game: total = sum of the two team half-totals, spread = their diff,
    favorite = higher win prob, positional DVPOA edges aggregated by group."""
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "BOS",
                "Opponent": "PHI",
                "O/U": 120.0,
                "Moneyline": 0.74,
                "DVPOA": 0.10,
                "Position": "F1",
                "Player": "A",
                "Market": "PTS",
            },
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "BOS",
                "Opponent": "PHI",
                "O/U": 120.0,
                "Moneyline": 0.74,
                "DVPOA": 0.20,
                "Position": "F1",
                "Player": "B",
                "Market": "REB",
            },
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "PHI",
                "Opponent": "BOS",
                "O/U": 118.0,
                "Moneyline": 0.26,
                "DVPOA": -0.05,
                "Position": "C1",
                "Player": "C",
                "Market": "PTS",
            },
        ]
    )
    ctx = build_game_context(offers, {"NBA": 111.667})
    assert len(ctx) == 1
    row = ctx.iloc[0]
    assert row["game_total"] == 238.0
    assert row["spread"] == 2.0
    assert row["fav_team"] == "BOS"
    assert round(row["ml_margin"], 2) == 0.24
    assert row["n_offers"] == 3
    # 1 game (< 4) ⇒ baseline = 2 × 111.667 ≈ 223.33; ratio ≈ 1.066 ⇒ shootout band,
    # but the 0.24 win-prob margin is lopsided ⇒ blowout wins.
    assert row["shape"] == "blowout"
    edges = json.loads(row["pos_edges"])
    assert edges["BOS"]["F"]["n"] == 2
    assert round(edges["BOS"]["F"]["dvpoa"], 3) == 0.15
    assert edges["PHI"]["C"]["n"] == 1


def test_build_game_context_duplicate_index_favorite_is_scalar():
    """Regression: ``groupby`` keeps offers' index, which can repeat a label across
    two teams (a real slate hit ``23 SAS`` / ``23 NYK``). The favorite lookup must
    stay a scalar so the context row serializes to parquet instead of carrying a
    two-row ``Team`` Series."""
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "SAS/NYK",
                "Date": "2026-06-13",
                "Team": "SAS",
                "Opponent": "NYK",
                "O/U": 112.0,
                "Moneyline": 0.40,
                "Player": "A",
                "Market": "PTS",
            },
            {
                "League": "NBA",
                "Game": "SAS/NYK",
                "Date": "2026-06-13",
                "Team": "NYK",
                "Opponent": "SAS",
                "O/U": 116.0,
                "Moneyline": 0.60,
                "Player": "B",
                "Market": "PTS",
            },
        ],
        index=[23, 23],  # the non-unique label that produced the Series-not-scalar crash
    )
    ctx = build_game_context(offers, {"NBA": 111.667})
    row = ctx.iloc[0]
    assert row["fav_team"] == "NYK" and isinstance(row["fav_team"], str)
    ctx.to_parquet(io.BytesIO(), engine="pyarrow", index=False)  # must not raise ArrowInvalid


def test_build_game_context_slate_median_baseline():
    """Four games on a league slate ⇒ baseline is the slate-median game total,
    and the shape rides the league-relative ratio when the game is tight."""
    rows = []
    for game, half in [
        ("AAA/BBB", 100.0),
        ("CCC/DDD", 110.0),
        ("EEE/FFF", 120.0),
        ("GGG/HHH", 130.0),
    ]:
        a, b = game.split("/")
        rows += [
            {
                "League": "NBA",
                "Game": game,
                "Date": "2026-06-13",
                "Team": a,
                "Opponent": b,
                "O/U": half,
                "Moneyline": 0.5,
                "Player": "x",
                "Market": "PTS",
            },
            {
                "League": "NBA",
                "Game": game,
                "Date": "2026-06-13",
                "Team": b,
                "Opponent": a,
                "O/U": half,
                "Moneyline": 0.5,
                "Player": "y",
                "Market": "PTS",
            },
        ]
    ctx = build_game_context(pd.DataFrame(rows), {"NBA": 111.667}).set_index("Game")
    assert (ctx["baseline_total"] == 230.0).all()  # median of 200/220/240/260
    assert ctx.loc["AAA/BBB", "shape"] == "grind"  # 200/230 = 0.87
    assert ctx.loc["GGG/HHH", "shape"] == "shootout"  # 260/230 = 1.13


def test_build_game_context_derives_home_team_from_home_flag():
    """``home_team`` is the team whose offers carry ``Home`` — the only home/away signal in the
    frame, since the ``Game`` key is alphabetically sorted and its order can't encode it."""
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "PHI",
                "Opponent": "BOS",
                "Home": True,
                "O/U": 118.0,
                "Moneyline": 0.55,
                "Player": "A",
                "Market": "PTS",
            },
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "BOS",
                "Opponent": "PHI",
                "Home": False,
                "O/U": 120.0,
                "Moneyline": 0.45,
                "Player": "B",
                "Market": "PTS",
            },
        ]
    )
    row = build_game_context(offers, {"NBA": 111.667}).iloc[0]
    assert row["home_team"] == "PHI"  # from the Home flag, not the sorted "BOS/PHI" key order
    no_flag = build_game_context(offers.drop(columns="Home"), {"NBA": 111.667}).iloc[0]
    assert no_flag["home_team"] is None


def test_ctxs_from_frame_keys_by_league_date_and_game_and_attaches_rho():
    offers = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "BOS",
                "Opponent": "PHI",
                "O/U": 120.0,
                "Moneyline": 0.55,
                "Player": "A",
                "Market": "PTS",
            },
            {
                "League": "NBA",
                "Game": "BOS/PHI",
                "Date": "2026-06-13",
                "Team": "PHI",
                "Opponent": "BOS",
                "O/U": 118.0,
                "Moneyline": 0.45,
                "Player": "B",
                "Market": "PTS",
            },
        ]
    )
    ctx_df = build_game_context(offers, {"NBA": 111.667})
    corr = [
        {
            "League": "NBA",
            "Game": "BOS/PHI",
            "leg_a": "A|PTS|Over",
            "leg_b": "B|REB|Over",
            "rho": 0.4,
        }
    ]
    ctxs = ctxs_from_frame(ctx_df, corr)
    key = ("NBA", "2026-06-13", "BOS/PHI")
    assert set(ctxs) == {key}
    assert ctxs[key].rho[frozenset({"A|PTS|Over", "B|REB|Over"})] == 0.4
    row = {
        "League": "NBA",
        "Game": "BOS/PHI",
        "Date": "2026-06-13",
        "shape": "blowout",
        "game_total": 238.0,
        "total_ratio": 1.07,
        "fav_team": "BOS",
        "home_team": "BOS",
        "ml_margin": 0.24,
        "spread": 2.0,
        "pos_edges": '{"BOS": {"F": {"dvpoa": 0.15, "n": 2}}}',
    }
    ctx = ctx_from_row(row)
    assert isinstance(ctx, GameCtx)
    assert ctx.league == "NBA" and ctx.game == "BOS/PHI" and ctx.shape == "blowout"
    assert ctx.fav_team == "BOS" and ctx.home_team == "BOS" and ctx.spread == 2.0
    assert ctx.pos_edges["BOS"]["F"]["dvpoa"] == 0.15
    assert ctx.rho == {}


def test_build_game_context_unquoted_game_reads_even_not_coinflip():
    """A game no book quoted must stay visibly unknown, never a confident coinflip.

    ``cli.py`` re-reads ``O/U`` / ``Moneyline`` through ``archive.get_team_market``
    (NaN on a miss) rather than the defaulting ``get_total`` / ``get_moneyline`` the
    feature path needs, precisely so this row reaches the ``"even"`` cell. A whole
    league once went unfetched for a week behind a defaulted 0.5, which classified
    every one of its games ``"coinflip"`` with an arbitrary favorite.
    """
    offers = pd.DataFrame(
        [
            {
                "League": "MLB",
                "Game": "ATH/CIN",
                "Date": "2026-08-06",
                "Team": team,
                "Player": f"P{team}",
                "Market": "hits",
                "Position": "",
                "O/U": float("nan"),
                "Moneyline": float("nan"),
                "DVPOA": 0.0,
            }
            for team in ("ATH", "CIN")
        ]
    )
    row = build_game_context(offers, {"MLB": 4.671}).iloc[0]
    assert row["shape"] == "even"
    assert row["fav_team"] is None
    assert pd.isna(row["ml_margin"])
    assert pd.isna(row["game_total"]) and pd.isna(row["total_ratio"])


def test_build_game_context_empty_safe():
    out = build_game_context(pd.DataFrame(), {"NBA": 111.667})
    assert list(out.columns) == [
        "League",
        "Game",
        "Date",
        "game_total",
        "spread",
        "fav_team",
        "home_team",
        "ml_margin",
        "total_ratio",
        "baseline_total",
        "shape",
        "pos_edges",
        "n_offers",
    ]
    assert out.empty
