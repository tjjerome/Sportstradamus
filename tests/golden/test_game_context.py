"""Pins for the game-context layer and the leg enrichment a headline reads.

``build_game_context`` aggregates the finished offers frame into one row per
``(League, Game, Date)``: the league-relative game shape, derived spread and favorite.
``classify_shape`` is the league-agnostic ratio-band classifier that replaced v1's
per-league ``_TOTAL_BANDS`` (which mis-fired because the snapshot ``O/U`` is the team
half-total, not the raw game total).
"""

from __future__ import annotations

import io

import pandas as pd

from sportstradamus.prediction.stories.context import (
    GameCtx,
    build_game_context,
    classify_shape,
    ctx_from_row,
    ctxs_from_frame,
)
from sportstradamus.prediction.stories.legs import enrich_legs, offer_index


def test_enrich_legs_joins_offer_context():
    """The joined offer supplies the date, team and fitted chance, the leg's own slug its
    market; a leg no offer matches keeps only its parsed fields. One player's two markets
    at one line are two offers."""
    guarded = {"Player": "Guarded Guy", "Bet": "Under", "Line": 2.5, "Stat": "TOV"}
    offers = pd.DataFrame(
        [
            {"Player": "Jokic", "Bet": "Over", "Line": 9.5, "Stat": "AST", "Fit Prob": 0.55},
            {"Player": "Jokic", "Bet": "Over", "Line": 9.5, "Stat": "REB", "Fit Prob": 0.58},
            {**guarded, "Fit Prob": 0.62},
        ]
    ).assign(League="NBA", Date="2026-06-13", Game="DEN/MIA", Team="DEN")
    index = offer_index(offers)

    def leg(player, bet, line, stat):
        return {"league": "NBA", "player": player, "bet": bet, "line": line, "stat": stat}

    assists, boards = enrich_legs(
        [leg("Jokic", "Over", 9.5, "AST"), leg("Jokic", "Over", 9.5, "REB")], index
    )
    assert (assists.market, assists.fit_prob) == ("AST", 0.55)
    assert (boards.market, boards.fit_prob) == ("REB", 0.58)
    assert (assists.league, assists.date, assists.team) == ("NBA", "2026-06-13", "DEN")
    (ghost,) = enrich_legs([leg("Ghost", "Under", 3.5, "PTS")], index)
    assert ghost.market == "PTS" and ghost.team is None and ghost.fit_prob is None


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
    favorite = higher win prob."""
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
        },
        # Another league's game of the same label, with no context row of its own.
        {
            "League": "NHL",
            "Game": "BOS/PHI",
            "leg_a": "C|goals|Over",
            "leg_b": "D|shots|Over",
            "rho": 0.2,
        },
    ]
    ctxs = ctxs_from_frame(ctx_df, corr)
    key = ("NBA", "2026-06-13", "BOS/PHI")
    assert set(ctxs) == {key, ("NHL", "", "BOS/PHI")}
    assert ctxs[key].rho == {frozenset({"A|PTS|Over", "B|REB|Over"}): 0.4}
    assert ctxs["NHL", "", "BOS/PHI"].rho == {frozenset({"C|goals|Over", "D|shots|Over"}): 0.2}
    row = {
        "League": "NBA",
        "Game": "BOS/PHI",
        "Date": "2026-06-13",
        "shape": "blowout",
        "game_total": 238.0,
        "total_ratio": 1.07,
        "fav_team": "BOS",
        "ml_margin": 0.24,
        "spread": 2.0,
    }
    ctx = ctx_from_row(row)
    assert isinstance(ctx, GameCtx)
    assert ctx.league == "NBA" and ctx.game == "BOS/PHI" and ctx.shape == "blowout"
    assert ctx.fav_team == "BOS" and ctx.spread == 2.0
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
        "ml_margin",
        "total_ratio",
        "baseline_total",
        "shape",
        "n_offers",
    ]
    assert out.empty
