"""Pins for what the board says about a game and an offer.

``dashboard.narrative``: the per-game thesis headline and context strip, pure lookups
keyed on the canonical ``Game`` slash key plus ``Date`` (so a doubleheader's two games stay
distinct); ``dashboard.legs.record_line``: the picks' record line; and
``prediction.stories.details``: the offer-detail panels ``prophecize`` prerenders so the
dashboard reads precomputed rows instead of recomputing comps / volume / SHAP context live.

"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from sportstradamus.dashboard import theme
from sportstradamus.dashboard.legs import record_line
from sportstradamus.dashboard.narrative import (
    SHAPE_CAPTION,
    SHAPE_DISPLAY,
    SHAPE_HELP,
    bet_arrow,
    context_strip,
    game_headline,
    home_away,
    match_label,
    storyless_prophecy,
    top_thesis,
)
from sportstradamus.prediction.stories.details import (
    build_offer_details,
    comps_vs_opponent,
    rank_other_stats,
)


def test_home_away_orders_home_first_from_home_flag_else_canonical():
    # The Game key is alphabetical (TOR/WAS); the Home flag puts the host first.
    group = pd.DataFrame(
        [
            {"Game": "TOR/WAS", "Team": "WAS", "Opponent": "TOR", "Home": True},
            {"Game": "TOR/WAS", "Team": "TOR", "Opponent": "WAS", "Home": False},
        ]
    )
    assert home_away(group) == ("WAS", "TOR")
    group = pd.DataFrame(
        [
            {"Game": "TOR/WAS", "Team": "TOR", "Opponent": "WAS"},
            {"Game": "TOR/WAS", "Team": "WAS", "Opponent": "TOR"},
        ]
    )
    assert home_away(group) == ("TOR", "WAS")  # canonical (alphabetical) order


_STORY_COLUMNS = ("platform", "Game", "Date", "headline", "ev", "model_ev", "lead", "lead_side")
_PARLAY_COLUMNS = ("Game", "Date", "EV", "Model EV", "Thesis")
D1, D2 = "2026-06-13", "2026-06-14"


def _stories(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_STORY_COLUMNS)


def _parlays(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_PARLAY_COLUMNS)


def test_top_thesis_picks_the_highest_fitted_ev():
    """The fit and the claim rank the game's two entries in opposite orders."""
    parlays = _parlays(
        ("NYK/SAS", D1, 0.91, 1.9, "low"),
        ("NYK/SAS", D1, 0.97, 1.2, "high"),
        ("BOS/PHI", D1, 1.5, 5.0, "other"),
    )
    assert top_thesis(parlays, game="NYK/SAS", date=D1) == "high"
    # A snapshot from before the fit reads Model EV.
    parlays = _parlays(
        ("NYK/SAS", D1, float("nan"), 1.2, "low"), ("NYK/SAS", D1, float("nan"), 1.9, "high")
    )
    assert top_thesis(parlays, game="NYK/SAS", date=D1) == "high"


def test_top_thesis_scopes_game_and_date():
    parlays = _parlays(("NYL/WAS", D1, 0.9, 1.5, "game one"), ("NYL/WAS", D2, 1.1, 9.0, "game two"))
    assert top_thesis(parlays, game="NYL/WAS", date=D1) == "game one"
    parlays = _parlays(("NYK/SAS", D1, 0.9, 1.2, "x"))
    assert top_thesis(parlays, game="ZZZ/YYY", date=D1) == ""
    assert top_thesis(pd.DataFrame(), game="NYK/SAS", date=D1) == ""


def test_game_headline_story_wins_over_parlay():
    """The story with the highest fitted ev heads the game, though the other claims more."""
    stories = _stories(
        ("underdog", "NYK/SAS", D1, "low", 0.91, 1.9, False, ""),
        ("underdog", "NYK/SAS", D1, "The Knicks pull away", 0.98, 1.2, False, ""),
    )
    parlays = _parlays(("NYK/SAS", D1, 1.4, 5.0, "parlay says"))
    assert game_headline(stories, parlays, game="NYK/SAS", date=D1) == "The Knicks pull away"


def test_game_headline_falls_back_to_parlay_without_a_story_headline():
    stories = _stories(("underdog", "BOS/PHI", D1, "other game", 1.2, 2.0, False, ""))
    parlays = _parlays(("NYK/SAS", D1, 0.9, 1.2, "parlay thesis"))
    assert game_headline(stories, parlays, game="NYK/SAS", date=D1) == "parlay thesis"
    stories = _stories(("underdog", "NYK/SAS", D1, "", 1.3, 3.0, False, ""))
    parlays = _parlays(("NYK/SAS", D1, 0.9, 1.2, "parlay backup"))
    assert game_headline(stories, parlays, game="NYK/SAS", date=D1) == "parlay backup"
    assert game_headline(pd.DataFrame(), pd.DataFrame(), game="NYK/SAS", date=D1) == ""


def test_game_headline_prefers_the_lead_story_over_higher_ev():
    stories = _stories(
        ("underdog", "NYK/SAS", D1, "The Knicks pull away", 1.05, 1.9, False, ""),
        ("underdog", "NYK/SAS", D1, "SAS steals it late", 0.92, 1.2, True, "Under"),
    )
    assert game_headline(stories, pd.DataFrame(), game="NYK/SAS", date=D1) == "SAS steals it late"


def test_game_headline_scopes_date_and_platform():
    stories = _stories(
        ("underdog", "NYL/WAS", D1, "game one", 1.2, 9.0, True, "Over"),
        ("underdog", "NYL/WAS", D2, "game two", 0.9, 1.0, True, "Over"),
    )
    assert game_headline(stories, pd.DataFrame(), game="NYL/WAS", date=D2) == "game two"
    stories = _stories(
        ("underdog", "NYK/SAS", D1, "underdog's take", 1.1, 5.0, True, "Over"),
        ("sleeper", "NYK/SAS", D1, "sleeper's take", 0.9, 1.0, True, "Under"),
    )
    headline = game_headline(stories, pd.DataFrame(), game="NYK/SAS", date=D1, platform="sleeper")
    assert headline == "sleeper's take"


def test_game_headline_takes_the_higher_ev_lead_when_the_platforms_split():
    """Tonight reads across platforms: a game they lead on different sides shows the lead
    with the higher fitted ev, though the other claims more, and never a higher-ev story
    that is not a lead."""
    stories = _stories(
        ("underdog", "NYK/SAS", D1, "a", 0.9, 2.5, True, "Over"),
        ("sleeper", "NYK/SAS", D1, "b", 0.96, 1.0, True, "Under"),
        ("sleeper", "NYK/SAS", D1, "c", 1.4, 9.0, False, ""),
    )
    assert game_headline(stories, pd.DataFrame(), game="NYK/SAS", date=D1) == "b"


def test_game_headline_on_a_snapshot_from_before_the_fit_takes_the_lead_by_model_ev():
    """No story has an ev: the lead stories still win, the highest Model EV among them."""
    row = {"Game": "NYK/SAS", "Date": "2026-06-13", "platform": "underdog", "lead_side": ""}
    stories = pd.DataFrame(
        [
            {**row, "headline": "a", "model_ev": 1.2, "lead": True},
            {**row, "headline": "b", "model_ev": 1.6, "lead": True},
            {**row, "headline": "c", "model_ev": 9.0, "lead": False},
        ]
    ).assign(ev=float("nan"))
    assert game_headline(stories, pd.DataFrame(), game="NYK/SAS", date="2026-06-13") == "b"


def test_context_strip_reads_the_games_row_by_date():
    ctx = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "NYK/SAS",
                "Date": "2026-06-13",
                "game_total": 216.1,
                "spread": 5.3,
                "fav_team": "SAS",
                "shape": "coinflip",
                "baseline_total": 220.0,
            }
        ]
    )
    assert context_strip(ctx, game="NYK/SAS", date="2026-06-13") == {
        "game_total": 216.1,
        "spread": 5.3,
        "fav_team": "SAS",
        "shape": "coinflip",
        "baseline_total": 220.0,
    }
    ctx = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "NYK/SAS",
                "Date": "2026-06-13",
                "game_total": 216.1,
                "spread": 5.3,
                "fav_team": "SAS",
                "shape": "coinflip",
            }
        ]
    )
    assert context_strip(ctx, game="BOS/PHI", date="2026-06-13") is None
    assert context_strip(pd.DataFrame(), game="NYK/SAS", date="2026-06-13") is None
    ctx = pd.DataFrame(
        [
            {
                "League": "WNBA",
                "Game": "DAL/POR",
                "Date": "2026-06-13",
                "game_total": 163.3,
                "spread": 0.0,
                "fav_team": None,
                "shape": "even",
                "baseline_total": 165.6,
            },
            {
                "League": "WNBA",
                "Game": "DAL/POR",
                "Date": "2026-06-14",
                "game_total": 170.0,
                "spread": 4.0,
                "fav_team": "DAL",
                "shape": "coinflip",
                "baseline_total": 165.6,
            },
        ]
    )
    strip = context_strip(ctx, game="DAL/POR", date="2026-06-14")
    assert strip["fav_team"] == "DAL"
    assert strip["shape"] == "coinflip"
    assert strip["game_total"] == 170.0


def test_bet_arrow_points_the_side_on_its_token():
    arrow = bet_arrow("Over")
    assert arrow == bet_arrow("Over")  # stable constant, not regenerated per call
    assert theme.GREEN in arrow
    assert "M4.5 0 9 10 0 10Z" in arrow
    arrow = bet_arrow("Under")
    assert theme.RED in arrow
    assert "M4.5 10 9 0 0 0Z" in arrow


def test_match_label_marks_home_and_away():
    assert match_label("LVA", "IND", home=False) == "LVA @ IND"
    assert match_label("LVA", "IND", home=True) == "LVA v IND"


def test_shape_display_renames_the_even_sentinel_to_clouded():
    assert SHAPE_DISPLAY["even"] == "Clouded"
    assert SHAPE_CAPTION["even"] == "unquoted"
    # Tonight's legend takes its column count and left-to-right order from these keys.
    assert list(SHAPE_DISPLAY) == ["shootout", "blowout", "coinflip", "even", "grind"]
    assert list(SHAPE_CAPTION) == list(SHAPE_DISPLAY)
    assert "clouded (no moneyline quoted yet)" in SHAPE_HELP


def test_storyless_prophecy_reads_the_pick_count():
    assert storyless_prophecy(20) == "No prophecy yet — 20 picks, no story binds them"
    assert storyless_prophecy(2).startswith("No prophecy yet — 2 picks")
    assert storyless_prophecy(1) == "No prophecy tonight — too few picks"
    assert storyless_prophecy(0) == "No prophecy tonight — too few picks"


def _record(play: str, league: str, kind: str, n: int, roi: float) -> dict:
    return {
        "play": play,
        "league": league,
        "kind": kind,
        "n": n,
        "dates": 30,
        "first_date": "2026-09-01",
        "last_date": "2026-11-25",
        "hit_rate": 0.561,
        "breakeven_rate": 0.546,
        "roi": roi,
        "roi_lo": roi - 0.068,
        "roi_hi": roi + 0.069,
    }


# Every other play's row for the leg's league and kind sits before the ev_pick row, and the
# ev_pick rows of other leagues and kinds around it, so a lookup that skips any of the three
# keys reads a wrong row.
_RECORD = pd.DataFrame(
    [
        _record("model_edge", "NHL", "underdog_even", 900, -0.081),
        _record("ev_rank", "NHL", "underdog_even", 310, 0.012),
        _record("ev_pick", "NBA", "underdog_even", 40, 0.05),
        _record("ev_pick", "NHL", "all", 324, 0.017),
        _record("ev_pick", "NHL", "sleeper", 55, -0.03),
        _record("ev_pick", "NHL", "underdog_even", 269, 0.027),
        _record("model_edge", "NFL", "underdog_even", 120, -0.04),
    ]
)


def test_the_record_line_reads_the_picks_row_of_the_legs_league_and_kind():
    line, hover = record_line(_RECORD, "NHL", "underdog_even")
    assert line == "NHL even picks: 269 legs, +2.7%"
    assert "-4.1% to +9.6%" in hover
    assert record_line(_RECORD, "NHL", "sleeper")[0] == "NHL Sleeper picks: 55 legs, -3.0%"


def test_a_kind_with_no_picks_settled_shows_no_other_plays_record():
    assert record_line(_RECORD, "NFL", "underdog_even") == ("NFL even picks: 0 legs yet", None)
    assert record_line(_RECORD, "NHL", "underdog_cut") == (
        "NHL reduced-payout picks: 0 legs yet",
        None,
    )


_COLS = {"player": "PLAYER", "opponent": "OPP", "date": "DATE"}
_TODAY = dt.date(2026, 6, 15)
# fmt: off
_GAMELOG_COLUMNS = ("PLAYER", "OPP", "DATE", "PTS", "MIN", "FGA", "REB")
_SLATE_GAMELOG = pd.DataFrame(
    [
        ("Star", "PHI", "2026-06-01", 25.0, 30.0, 10.0, 5.0),
        ("Star", "BOS", "2026-05-01", 20.0, 28.0, 14.0, 7.0),
        ("Nova", "BOS", "2026-06-01", 18.0, 25.0, 8.0, 6.0),
        ("Nova", "PHI", "2026-05-01", 22.0, 27.0, 8.0, 4.0),
        # CompA: two recent games vs PHI (avg 25) + one vs BOS (10) ⇒ 300d avg 20.
        ("CompA", "PHI", "2026-06-01", 20.0, 0.0, 0.0, 0.0),
        ("CompA", "PHI", "2026-05-01", 30.0, 0.0, 0.0, 0.0),
        ("CompA", "BOS", "2026-04-01", 10.0, 0.0, 0.0, 0.0),
        # CompB: one recent vs PHI (10) + one vs NYK (30) ⇒ 300d avg 20.
        ("CompB", "PHI", "2026-06-02", 10.0, 0.0, 0.0, 0.0),
        ("CompB", "NYK", "2026-05-02", 30.0, 0.0, 0.0, 0.0),
    ],
    columns=_GAMELOG_COLUMNS,
)
_NFL_GAMELOG = pd.DataFrame(
    [
        ("Passer", "NYG", "2026-06-01", 35.0, 0.0),
        ("Passer", "DAL", "2026-05-01", 31.0, 0.0),
        ("Catcher", "DAL", "2026-06-01", 0.0, 9.0),
        ("Catcher", "NYG", "2026-05-01", 0.0, 7.0),
    ],
    columns=("PLAYER", "OPP", "DATE", "attempts", "targets"),
)
# fmt: on
# Flattened ``_comp_pairs`` shape, closest-first per the BallTree order.
_COMP_PAIRS = pd.DataFrame(
    [
        {"player": "Star", "comp": "CompA", "dist": 0.1},
        {"player": "Star", "comp": "CompB", "dist": 0.2},
        {"player": "Star", "comp": "CompC", "dist": 0.3},
        {"player": "Other", "comp": "CompZ", "dist": 0.1},
    ]
)
_IMPORTANCES = pd.DataFrame(
    {
        "NBA_PTS": {
            "Player comps z": 8.0,
            "Mean10_Ratio": 7.0,
            "MIN": 4.4,
            "Avg5": 3.0,
            "FGA": 2.5,
            "REB": 2.0,
            "DaysIntoSeason": 2.7,
        }
    }
)


def _detail_offer(league, player, market, opponent, position) -> dict:
    return {
        "League": league,
        "Date": "2026-06-15",
        "Player": player,
        "Market": market,
        "Opponent": opponent,
        "Position": position,
        "Stat": market,
    }


def _no_comps(league, gamelog, volume_stat) -> dict:
    return {
        league: {
            "comp_pairs": pd.DataFrame(columns=["player", "comp"]),
            "gamelog": gamelog,
            "cols": _COLS,
            "volume_stat": volume_stat,
        }
    }


def test_comps_vs_opponent_avg_and_pct_diff():
    # An old CompA-vs-PHI game outside the 300-day window is excluded both ways; CompC
    # never faced PHI.
    old = pd.DataFrame([{"PLAYER": "CompA", "OPP": "PHI", "DATE": "2025-01-01", "PTS": 100.0}])
    never = pd.DataFrame([{"PLAYER": "CompC", "OPP": "MIA", "DATE": "2026-06-03", "PTS": 15.0}])
    gamelog = pd.concat([_SLATE_GAMELOG, old, never], ignore_index=True)
    out = comps_vs_opponent("Star", "PHI", "PTS", _COMP_PAIRS, gamelog, _COLS, today=_TODAY)
    # CompC dropped; order follows the closest-first comp list.
    assert [r["comp"] for r in out] == ["CompA", "CompB"]
    a, b = out
    assert a["n_games"] == 2
    assert a["avg_vs_opp"] == 25.0
    assert round(a["pct_diff"], 4) == 0.25  # 25 / 20 - 1
    assert b["n_games"] == 1
    assert b["avg_vs_opp"] == 10.0
    assert round(b["pct_diff"], 4) == -0.5  # 10 / 20 - 1
    for player, opp in (("Star", "DEN"), ("Ghost", "PHI")):
        assert (
            comps_vs_opponent(player, opp, "PTS", _COMP_PAIRS, gamelog, _COLS, today=_TODAY) == []
        )


def test_rank_other_stats_strips_player_feature_decorations():
    # Real SHAP features are engineered ("Player TS_PCT short", "Player MIN growth"); the
    # underlying gamelog stat is recovered by stripping the "Player " prefix + the
    # short/growth/long suffix, so efficiency stats surface as buildable "other stats".
    imp = pd.DataFrame(
        {"WNBA_PTS": {"Player TS_PCT short": 5.0, "Player MIN growth": 4.0, "Mean10": 9.0}}
    )
    out = rank_other_stats("WNBA_PTS", imp, exclude={"MIN"}, available={"TS_PCT", "MIN"})
    # Mean10 (top |SHAP|) is not a gamelog col ⇒ dropped; "Player MIN growth" ⇒ MIN, the
    # excluded volume stat; "Player TS_PCT short" ⇒ TS_PCT, kept.
    assert out == ["TS_PCT"]


def test_build_offer_details_assembles_per_offer_row():
    offers = pd.DataFrame(
        [
            _detail_offer("NBA", "Star", "PTS", "PHI", "G1"),
            _detail_offer("NBA", "Nova", "PTS", "BOS", "G1"),
        ]
    )
    league_data = {
        "NBA": {
            "comp_pairs": _COMP_PAIRS,
            "gamelog": _SLATE_GAMELOG,
            "cols": _COLS,
            "volume_stat": "MIN",
        }
    }
    out = build_offer_details(
        offers,
        league_data,
        _IMPORTANCES,
        exclude={"Avg5", "AvgH2H", "Player comps z"},
        today=_TODAY,
    ).set_index("Player")

    assert sorted(out.index) == ["Nova", "Star"]
    star = out.loc["Star"]

    comps = json.loads(star["comps_vs_opp"])
    assert [c["comp"] for c in comps] == ["CompA", "CompB"]
    assert comps[0]["avg_vs_opp"] == 25.0 and round(comps[0]["pct_diff"], 2) == 0.25

    vol = json.loads(star["volume_trend"])  # a {stat, value, series, percentile} entry
    assert vol["stat"] == "MIN"
    assert vol["series"] == [28.0, 30.0]  # chronological
    assert vol["value"] == 29.0  # last-10 mean of Star's MIN (30, 28)
    assert vol["percentile"] == 1.0  # Star 29 vs Nova 26 in the G1 cohort

    other = json.loads(star["other_stats"])
    assert [o["stat"] for o in other] == ["FGA", "REB"]  # PTS (market) + MIN (volume) excluded
    fga = other[0]
    assert fga["value"] == 12.0 and fga["series"] == [14.0, 10.0]
    assert fga["percentile"] == 1.0  # 12 is top of the G1 FGA cohort {Star 12, Nova 8}

    # Nova has no comps in the pair table ⇒ empty comps panel, no crash.
    assert json.loads(out.loc["Nova"]["comps_vs_opp"]) == []


def test_build_offer_details_nfl_volume_stat_by_position():
    # Position carries the depth rank (QB1 / WR1) — the volume map keys on the base.
    offers = pd.DataFrame(
        [
            _detail_offer("NFL", "Passer", "passing yards", "NYG", "QB1"),
            _detail_offer("NFL", "Catcher", "receiving yards", "DAL", "WR1"),
        ]
    )
    volume = {"QB": "attempts", "RB": "carries", "WR": "targets", "TE": "targets"}
    out = build_offer_details(
        offers, _no_comps("NFL", _NFL_GAMELOG, volume), _IMPORTANCES, exclude=set(), today=_TODAY
    ).set_index("Player")

    qb = json.loads(out.loc["Passer"]["volume_trend"])
    assert qb["stat"] == "attempts"  # QB1 → attempts, not snap pct
    assert qb["series"] == [31.0, 35.0] and qb["value"] == 33.0

    wr = json.loads(out.loc["Catcher"]["volume_trend"])
    assert wr["stat"] == "targets"  # WR1 → targets
    assert wr["series"] == [7.0, 9.0] and wr["value"] == 8.0


def test_build_offer_details_reads_importances_under_the_cells_file_slug():
    """The importance table names a column the way a model file is named: the league's
    own market key, spaces hyphenated. The board's ``Market`` is neither for an NHL
    ``AST`` row, and misses the hyphen on any market of two words."""
    cases = [
        ("NHL", "AST", "assists", "NHL_assists"),
        ("NFL", "receiving yards", "receiving yards", "NFL_receiving-yards"),
    ]
    for league, market, stat, column in cases:
        offer = {**_detail_offer(league, "Star", market, "PHI", "C1"), "Stat": stat}
        gamelog = pd.DataFrame(
            [{"PLAYER": "Star", "OPP": "PHI", "DATE": "2026-06-01", stat: 1.0, "shots": 4.0}]
        )
        importances = pd.DataFrame({column: {stat: 9.0, "shots": 3.0}})

        out = build_offer_details(
            pd.DataFrame([offer]),
            _no_comps(league, gamelog, ""),
            importances,
            exclude=set(),
            today=_TODAY,
        )

        # The market's own stat ranks first and is left out: the panel shows the others.
        other = [entry["stat"] for entry in json.loads(out.loc[0, "other_stats"])]
        assert other == ["shots"], league


def test_build_offer_details_skips_text_columns_the_importances_rank():
    """``Player position`` strips to the gamelog's ``position``, a text column: ranked first for
    NFL fantasy points on 2026-11-14, its mean raised and failed every prophecize run."""
    offer = _detail_offer("NFL", "Catcher", "fantasy points underdog", "DAL", "WR1")
    gamelog = _NFL_GAMELOG.assign(position=["QB", "QB", "WR", "WR"], snaps=[60.0, 58.0, 50.0, 48.0])
    importances = pd.DataFrame(
        {"NFL_fantasy-points-underdog": {"Player position": 9.0, "Player snaps short": 3.0}}
    )

    out = build_offer_details(
        pd.DataFrame([offer]),
        _no_comps("NFL", gamelog, ""),
        importances,
        exclude=set(),
        today=_TODAY,
    )

    assert [entry["stat"] for entry in json.loads(out.loc[0, "other_stats"])] == ["snaps"]


def test_build_offer_details_empty_safe():
    out = build_offer_details(pd.DataFrame(), {}, _IMPORTANCES, exclude=set(), today=_TODAY)
    assert list(out.columns) == [
        "League",
        "Date",
        "Player",
        "Market",
        "Opponent",
        "comps_vs_opp",
        "volume_trend",
        "other_stats",
    ]
    assert out.empty
