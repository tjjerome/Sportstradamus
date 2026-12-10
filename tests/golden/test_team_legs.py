"""Team, matchup and game lines in the entry engine.

A line rides the player engine at correlation 0: its slot is its level's, its place in a
game's pool sits apart from the player caps, two legs of one subject never share an
entry, and a line needs a player of each of its game's teams beside it, as Underdog
refuses it otherwise. The board, its stories and the ledger read it that way.
``fixtures/team_leg_records.json`` holds one line of each level for one game (BOS home,
NYK away) as ``find_correlation`` receives them.
"""

from __future__ import annotations

import datetime
import json
from decimal import Decimal
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction import correlation, pair_correlation, parlay, team_legs
from sportstradamus.prediction.correlation import (
    _leg_pair_corr_boost,
    _resolve_player_positions,
    _select_bet_offers,
    find_correlation,
)
from sportstradamus.prediction.stories.lead import attach_prominence
from sportstradamus.prediction.stories.legs import enrich_legs, offer_index
from sportstradamus.prediction.stories.why import attach_offer_why
from sportstradamus.strategies import _ledger_cross_game, ledger
from sportstradamus.strategies.underdog_pickem import RecommendedEntry
from tests.golden.test_correlation_helpers import _mlb_legs, _mlb_stats, _stats_for
from tests.golden.test_ledger_cross_game import DATE as SLATE
from tests.golden.test_ledger_cross_game import _offer_row

# The game's player legs: (player, team, market, line, listed position, fitted chance).
_PLAYERS = [
    ("Jayson Tatum", "BOS", "PTS", 27.5, 3, 0.50),
    ("Jaylen Brown", "BOS", "REB", 6.5, 4, 0.50),
    ("Jalen Brunson", "NYK", "AST", 6.5, 1, 0.50),
    ("Karl-Anthony Towns", "NYK", "REB", 11.5, 2, 0.50),
]
# Teammates' points and rebounds run together, and one side's points with the other's
# assists; every other pair, and every pair holding a line, reads zero.
_TABLE = {"pairs": {"team|PTS|REB": 0.4, "opp|AST|PTS": 0.3}, "cells": {}}


@pytest.fixture
def lines(fixtures_dir) -> dict[str, dict]:
    """The fixture's three lines, by level."""
    records = json.loads((fixtures_dir / "team_leg_records.json").read_text())
    return {record["Market Level"]: record for record in records}


def _player(player, team, market, line, position, fit_prob) -> dict:
    """A player leg of the game, scored and stamped."""
    return {
        "League": "NBA",
        "Date": "2026-12-04",
        "Team": team,
        "Opponent": "NYK" if team == "BOS" else "BOS",
        "Player": player,
        "Market": market,
        "Line": line,
        "Boost": UNDERDOG_BOOST_BASELINE,
        "Bet": "Over",
        "Win Prob": fit_prob + 0.05,
        "Market Prob": fit_prob,
        "Model EV": (fit_prob + 0.05) * UNDERDOG_BOOST_BASELINE,
        "Market EV": fit_prob * UNDERDOG_BOOST_BASELINE,
        "Kelly": 0.0,
        "Player position": position,
        "Push Prob": 0.0,
        "Fit Prob": fit_prob,
        "EV": fit_prob * UNDERDOG_BOOST_BASELINE,
        "Market Level": "player",
    }


def _board() -> list[dict]:
    return [_player(*row) for row in _PLAYERS]


def _search(monkeypatch, offers: list[dict], **sinks):
    """``find_correlation`` on one NBA board priced from ``_TABLE``, reading no link store."""
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NBA": _TABLE})
    monkeypatch.setattr(pair_correlation, "LINK_MARKETS", {})
    names = [offer["Player"] for offer in offers if offer["Market Level"] == "player"]
    stats = {"NBA": _stats_for("NBA", names, "MIN short", "USG_PCT short")}
    return find_correlation(offers, stats, "Underdog", contest_variant="power", **sinks)


def _leg(offer: dict) -> dict:
    """An offer as the canonical leg a slip or an entry stores."""
    return build_leg({**offer, "Platform": "Underdog", "Game": "BOS/NYK"})


def test_two_lines_are_one_subject_on_one_key_and_a_line_is_never_a_players(lines):
    spread, total, points = lines["matchup"], lines["game"], lines["team"]
    # A game's matchup and total are keyed on its home team, as are that team's own lines.
    assert team_legs.same_subject(spread, total)
    assert team_legs.same_subject(points, _leg(spread))
    # A line matches on its whole key: "LA" sits inside "FLA".
    assert not team_legs.same_subject({**points, "Player": "LA"}, {**points, "Player": "FLA"})
    la_johnson = {"Player": "LA Johnson", "Market Level": "player"}
    assert not team_legs.same_subject({**points, "Player": "LA"}, la_johnson)
    assert not team_legs.same_subject(la_johnson, {**points, "Player": "LA"})
    # Player legs keep the name test: a combo is its players' subject.
    combo = {"Player": "LA Johnson + Bo Nix", "Market Level": "player"}
    assert team_legs.same_subject(la_johnson, combo)
    # A leg stored before legs carried a level is a player's.
    assert not team_legs.is_line({"player": "Jayson Tatum"})


def test_one_subjects_lines_never_combine_and_two_teams_lines_pair_at_zero(lines):
    def keyed(record: dict, token: str) -> dict:
        return {**record, "cMarket": [token]}

    spread = keyed(lines["matchup"], "TEAM.match spread")
    total = keyed(lines["game"], "GAME.match points")
    assert _leg_pair_corr_boost(spread, total, {}, {}, {}) == (0, 0)
    la = keyed({**lines["team"], "Player": "LA"}, "TEAM.team points")
    fla = keyed({**lines["team"], "Player": "FLA"}, "_OPP_TEAM.team points")
    assert _leg_pair_corr_boost(la, fla, {}, {}, {}) == (0, 1)


def test_a_line_takes_its_levels_slot_apart_from_the_players_ranks(lines):
    board = pd.DataFrame(_board())
    stats = _stats_for("NBA", list(board["Player"]), "MIN short", "USG_PCT short")
    alone = _resolve_player_positions(board.copy(), "NBA", stats)

    with_lines = pd.concat([board, pd.DataFrame(list(lines.values()))], ignore_index=True)
    both = _resolve_player_positions(with_lines, "NBA", stats)

    assert both["Player position"].tolist() == [*alone["Player position"], "TEAM", "TEAM", "GAME"]


def test_mlb_slots_a_line_without_asking_get_depth_for_it():
    line = {
        "Player": "CHC",
        "Team": "CHC",
        "Date": "2026-09-04",
        "Market": "match spread",
        "Player position": -1,
        "Market Level": "matchup",
    }
    stat_data = _mlb_stats()

    resolved = _resolve_player_positions(
        pd.concat([_mlb_legs(), pd.DataFrame([line])], ignore_index=True), "MLB", stat_data
    )

    records, _ = stat_data.depth_calls[0]
    assert "CHC" not in {record["Player"] for record in records}
    assert resolved["Player position"].iloc[-1] == "TEAM"


@pytest.mark.parametrize("league", ["NFL", "NBA", "WNBA", "NHL", "MLB"])
def test_a_lines_role_is_its_slot_in_every_league(league):
    shares = pd.DataFrame({"powerPlayShare": [np.nan, np.nan]})

    roles = pair_correlation.roles(league, pd.Series(["TEAM", "GAME"]), shares)

    assert roles.tolist() == ["TEAM", "GAME"]


def test_a_lines_pairs_read_zero_and_its_subjects_other_lines_never_combine(monkeypatch, lines):
    corr_sink: list = []

    _search(monkeypatch, [*_board(), *lines.values()], corr_sink=corr_sink)

    line_keys = {f"BOS|{line['Market']}|{line['Bet']}" for line in lines.values()}
    rows = {frozenset((row["leg_a"], row["leg_b"])): row for row in corr_sink}
    for pair, row in rows.items():
        if pair & line_keys:
            assert row["rho"] == 0.0
            assert row["modifier"] == (0.0 if pair <= line_keys else 1.0)
    teammates = rows[frozenset({"Jayson Tatum|PTS|Over", "Jaylen Brown|REB|Over"})]
    assert teammates["rho"] == pytest.approx(pair_correlation.RHO_MAX * np.tanh(0.4))


def _admissible(entry: list[dict]) -> float | None:
    """``_parlay_admissible`` on one BOS/NYK entry, every pair modifier and boost 1.

    Each leg carries its ``Game``, as ``find_correlation`` keys every row before the search.
    """
    n = len(entry)
    bet_id, bet_df = tuple(range(n)), {i: {**leg, "Game": "BOS/NYK"} for i, leg in enumerate(entry)}
    return parlay._parlay_admissible(
        bet_id, bet_df, "BOS", "NYK", np.ones((n, n)), np.ones(n), n, 10.0
    )


def test_a_line_needs_a_player_of_each_of_its_games_teams_beside_it(lines):
    moneyline = {**lines["matchup"], "Market": "match moneyline", "Line": 0.5, "Bet": "Over"}
    home, away = _player(*_PLAYERS[0]), _player(*_PLAYERS[2])
    away_points = {**lines["team"], "Player": "NYK", "Team": "NYK", "Opponent": "BOS"}

    assert _admissible([moneyline, home]) is None
    assert _admissible([moneyline, home, away]) == 1.0
    # A line names a team, not a player of it: two teams' lines make no entry.
    assert _admissible([moneyline, away_points]) is None
    # One combo of both teams' players covers both sides, yet reads as a player of neither:
    # the safe side of Underdog's rule.
    combo = {**home, "Player": "Jayson Tatum + Jalen Brunson", "Team": "BOS/NYK"}
    assert _admissible([moneyline, combo]) is None


def test_an_entry_holds_a_line_beside_a_player_of_each_team_at_zero_correlation(monkeypatch, lines):
    # Lines the fit likes over every player leg, so the search keeps entries holding one.
    liked = [{**line, "Fit Prob": 0.70, "EV": 0.70 * line["Boost"]} for line in lines.values()]

    _, parlay_df = _search(monkeypatch, [*_board(), *liked])

    holding = parlay_df["legs"].map(lambda legs: any(leg["level"] != "player" for leg in legs))
    assert holding.any()
    for _, entry in parlay_df[holding].iterrows():
        legs = entry["legs"]
        assert sum(leg["level"] != "player" for leg in legs) == 1
        assert {leg["team"] for leg in legs if leg["level"] == "player"} == {"BOS", "NYK"}
        for (one, other), rho in zip(combinations(legs, 2), entry["Corr Pairs"], strict=True):
            if {one["level"], other["level"]} != {"player"}:
                assert rho == 0.0
        # No model scores a line, so the entry's claim reads its line at the fitted chance.
        claimed = [leg["win_prob"] if leg["level"] == "player" else leg["fit_prob"] for leg in legs]
        assert entry["Indep P"] == pytest.approx(np.prod(claimed) * entry["Boost"])
    assert parlay_df[["EV", "Model EV", "Market EV"]].notna().all().all()


def test_a_games_pool_adds_its_best_lines_outside_the_player_caps(monkeypatch, lines):
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_PLAYER", 2)
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_TEAM", 3)
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_GAME", 5)
    players = [
        {"Team": team, "Player": f"{team}{i}", "Market": "PTS", "Line": 10.5, "EV": ev + i / 100}
        for team, ev in (("BOS", 0.90), ("NYK", 0.93))
        for i in range(3)
    ]
    spreads = [{**lines["matchup"], "Line": -3.5 - i, "EV": 0.80 + i / 100} for i in range(6)]
    game_df = pd.DataFrame([*players, *spreads]).fillna({"Market Level": "player"})

    pool = _select_bet_offers(game_df)

    # The player caps fill as they do without the lines, dropping BOS0; the four best
    # spreads join them whatever the caps.
    assert sorted(pool.index) == [1, 2, 3, 4, 5, 8, 9, 10, 11]
    assert team_legs.MAX_GAME_LINES == 4


def test_the_board_lists_a_line_the_fit_priced_though_no_model_scored_it(monkeypatch, lines):
    unpriced = {**lines["game"], "Line": 223.5, "Fit Prob": np.nan, "EV": np.nan}
    unscored = {**_player("Al Horford", "BOS", "REB", 5.5, 5, 0.50), "Model EV": np.nan}

    offer_df, _ = _search(monkeypatch, [*_board(), unscored, *lines.values(), unpriced])

    listed = set(zip(offer_df["Player"], offer_df["Market"], offer_df["Line"], strict=True))
    kept = [*_board(), *lines.values()]
    assert listed == {(leg["Player"], leg["Market"], leg["Line"]) for leg in kept}
    # A line keeps no position on the board: its slot is the engine's.
    assert offer_df.loc[offer_df["Market Level"] != "player", "Position"].eq("").all()


def test_a_story_reads_its_games_player_legs_alone(monkeypatch, lines):
    story_sink: list = []

    _search(monkeypatch, [*_board(), *lines.values()], story_sink=story_sink)

    (ctx,) = story_sink
    assert sorted(ctx.leg_indices) == sorted(ctx.bet_df)
    assert {leg["Market Level"] for leg in ctx.bet_df.values()} == {"player"}


def test_a_line_leg_tells_no_story(lines):
    offers = pd.DataFrame([*_board(), *lines.values()])

    enriched = enrich_legs(
        [_leg(offer) for offer in offers.to_dict("records")], offer_index(offers)
    )

    assert [leg.player for leg in enriched] == [player for player, *_ in _PLAYERS]


def test_a_line_is_no_star_and_moves_no_players_star(lines):
    board = pd.DataFrame(_board()).assign(Position="")
    alone = attach_prominence(board.copy())["Star"].tolist()
    with_lines = pd.concat([board, pd.DataFrame(list(lines.values()))], ignore_index=True)

    stars = attach_prominence(with_lines.assign(Position=""))["Star"].tolist()

    assert stars == [*alone, 0.0, 0.0, 0.0]


def test_a_lines_case_says_nothing(lines):
    # Its form, matchup and model columns are a player's, blank on a line.
    assert attach_offer_why(pd.DataFrame(list(lines.values())))["Why"].tolist() == ["", "", ""]


def test_the_ledger_skips_a_same_game_entry_holding_a_line(monkeypatch, lines):
    players = [_leg(_player(*row)) for row in _PLAYERS[1:3]]

    def entry(name: str, legs: list[dict]) -> RecommendedEntry:
        return RecommendedEntry(
            id=name,
            contest_variant="power",
            entry_size=len(legs),
            legs=tuple(f"{name} {i}" for i in range(len(legs))),
            joint_prob=0.3,
            payout_multiplier=3.0,
            ev=0.1,
            recommended_stake=Decimal("0"),
            canonical_legs=tuple(legs),
        )

    entries = [entry("players", players), entry("with a line", [_leg(lines["matchup"]), *players])]
    monkeypatch.setattr(
        ledger, "construct_entries", lambda config, *, parlay_dfs, platform: entries
    )
    monkeypatch.setattr(_ledger_cross_game, "build_cross_game_candidates", lambda *a, **k: [])

    candidates = ledger._platform_candidates(
        {}, pd.DataFrame(), datetime.date(2026, 12, 4), "morning", "Underdog"
    )

    assert [candidate.id for candidate in candidates] == ["players"]


@pytest.mark.parametrize(
    "build",
    [_ledger_cross_game.build_cross_game_candidates, _ledger_cross_game.build_ev_pick_candidates],
)
def test_the_cross_game_ledger_deals_no_line(lines, build):
    games = ["BOS/MIA", "NYK/PHI", "DAL/PHX"]
    players = [_offer_row(f"Player {game}", game) for game in games]
    slate_lines = [
        {**line, "Date": SLATE.isoformat(), "Game": "BOS/NYK", "Platform": "Underdog", "Pick": True}
        for line in lines.values()
    ]

    candidates = build(pd.DataFrame([*players, *slate_lines]), SLATE, "morning", "Underdog")

    assert candidates
    assert {leg["level"] for c in candidates for leg in c.canonical_legs} == {"player"}
