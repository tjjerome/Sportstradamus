"""Same-game entry validity (``stories.legs.validate_parlay_legs``) and team, matchup and
game lines in the entry engine.

A valid same-game entry has distinct subjects, covers both teams with its player legs,
and holds a line only beside a player of each of its game's teams. The rule lives in the
prediction layer so both sides share one copy: the constellation builder gates lock-in on
it, and the story-menu preset generator enumerates only valid subsets.

A line rides the player engine at correlation 0: its slot is its level's, its place in a
game's pool sits apart from the player caps, two legs of one subject never share an
entry, and a line needs a player of each of its game's teams beside it, as Underdog
refuses it otherwise. The board, its stories and the ledger read it that way.
``fixtures/team_leg_records.json`` holds one line of each level for one game (BOS home,
NYK away) as ``find_correlation`` receives them.
"""

from __future__ import annotations

import json
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from sportstradamus import simulation
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.leg_schema import build_leg
from sportstradamus.prediction import correlation, pair_correlation, team_legs
from sportstradamus.prediction.correlation import find_correlation, select_bet_offers
from sportstradamus.prediction.stories import menu
from sportstradamus.prediction.stories.lead import attach_prominence
from sportstradamus.prediction.stories.legs import (
    enrich_legs,
    offer_index,
    validate_parlay_legs,
)
from sportstradamus.prediction.stories.why import attach_offer_why
from sportstradamus.simulation.draws import GameDraws
from sportstradamus.simulation.run import Simulated
from sportstradamus.strategies.ledger_selection import candidates
from tests.golden.test_correlation_helpers import _mlb_offers, _mlb_stats, _stamped, _stats_for
from tests.golden.test_ledger import DATE as SLATE
from tests.golden.test_ledger import _offer_row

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
        "Offer Fit Prob": fit_prob,
        "Fit Median": line,
        "Market Level": "player",
    }


def _board() -> list[dict]:
    return [_player(*row) for row in _PLAYERS]


def _search(monkeypatch, offers: list[dict], table: dict = _TABLE, **sinks):
    """``find_correlation`` on one NBA board priced from ``table``, reading no link store."""
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NBA": table})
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


def _rho(eta: float) -> float:
    return pair_correlation.RHO_MAX * np.tanh(eta)


def _rho_by_pair(corr_sink: list[dict]) -> dict[frozenset, float]:
    return {frozenset((row["leg_a"], row["leg_b"])): row["rho"] for row in corr_sink}


def test_a_line_takes_its_levels_slot_apart_from_the_players_ranks(monkeypatch, lines):
    # A table that names each line beside Tatum's points by the role its slot gives it: a
    # team's line and a matchup's ride with his team, a game's with the game.
    cells = {
        "team||PTS|TEAM|team points": 0.5,
        "team||PTS|TEAM|match spread": 0.3,
        "game||PTS|GAME|match points": 0.2,
    }
    corr_sink: list = []

    alone, _ = _search(monkeypatch, _board())
    both, _ = _search(
        monkeypatch,
        [*_board(), *lines.values()],
        table={"pairs": {}, "cells": cells},
        corr_sink=corr_sink,
    )

    players = both[both["Market Level"] == "player"].set_index("Player")["Position"]
    assert players.to_dict() == alone.set_index("Player")["Position"].to_dict()
    rho = _rho_by_pair(corr_sink)
    tatum = "Jayson Tatum|PTS|Over"
    # Tatum's Over runs against a line's Under.
    assert rho[frozenset({tatum, "BOS|team points|Under"})] == pytest.approx(-_rho(0.5))
    assert rho[frozenset({tatum, "BOS|match spread|Under"})] == pytest.approx(-_rho(0.3))
    assert rho[frozenset({tatum, "BOS|match points|Over"})] == pytest.approx(_rho(0.2))


def test_mlb_slots_a_line_without_asking_get_depth_for_it(monkeypatch, lines):
    spread = lines["matchup"] | {"League": "MLB", "Date": "2026-09-04", "Player": "CHC"}
    spread |= {"Team": "CHC", "Opponent": "PIT", "Bet": "Over"}
    # Tucker bats third, and the table names his hits beside his team's line.
    table = {"pairs": {}, "cells": {"team|B3|hits|TEAM|match spread": 0.4}}
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"MLB": table})
    stat_data = _mlb_stats()
    corr_sink: list = []

    find_correlation(
        [*_stamped(_mlb_offers()), spread], {"MLB": stat_data}, "Underdog", corr_sink=corr_sink
    )

    records, _ = stat_data.depth_calls[0]
    assert "CHC" not in {record["Player"] for record in records}
    pair = frozenset({"Kyle Tucker|hits|Over", "CHC|match spread|Over"})
    assert _rho_by_pair(corr_sink)[pair] == pytest.approx(_rho(0.4))


def test_a_lines_role_is_its_slot_in_every_league():
    shares = pd.DataFrame({"powerPlayShare": [np.nan, np.nan]})
    for league in ("NFL", "NBA", "WNBA", "NHL", "MLB"):
        roles = pair_correlation.roles(league, pd.Series(["TEAM", "GAME"]), shares)
        assert roles.tolist() == ["TEAM", "GAME"], league


def _simulated(sims=20_000) -> Simulated:
    """The board's game: Tatum's points and Brown's rebounds share half their variance,
    Brunson's assists answer to nothing, and Towns sits in all but a twentieth of the games."""
    rng = np.random.default_rng(11)
    shared = rng.normal(size=sims)
    tatum, brown = (np.sqrt(0.5) * shared + np.sqrt(0.5) * rng.normal(size=sims) for _ in range(2))
    box = np.zeros((sims, 4, 3), np.int16)
    box[:, 0, 0] = np.round(28 + 6 * tatum)
    box[:, 1, 1] = np.round(100 * (7 + 2 * brown))
    box[:, 2, 2] = np.round(100 * (7 + 2 * rng.normal(size=sims)))
    box[:, 3, 1] = np.round(100 * (12 + 3 * shared))
    played = np.ones((sims, 4), bool)
    played[sims // 20 :, 3] = False
    score = rng.poisson(110.0, (sims, 2))
    game = GameDraws(
        league="NBA",
        teams=("NYK", "BOS"),
        players=tuple(row[0] for row in _PLAYERS),
        side=np.array([1, 1, 0, 0]),
        stats=("PTS", "REB", "AST"),
        box=box,
        first_box=box // 2,
        score=score,
        first_score=score // 2,
        played=played,
        tilt=np.zeros((sims, 2)),
        scoring={},
    )
    mean = score.mean(axis=0)
    return Simulated(game, np.zeros(2), mean, mean, np.full(sims, 1 / sims), None)


def test_two_players_correlation_is_the_fitted_mix_of_the_table_and_the_simulation(monkeypatch):
    """A pair the simulation cannot read, and a run that simulated nothing, keep the table's."""
    tatum, brown, brunson, towns = (f"{player}|{market}|Over" for player, _, market, *_ in _PLAYERS)
    mix = {"team": {"table": 0.5, "simulation": 1.0}, "opp": {"table": 2.0, "simulation": 0.0}}
    monkeypatch.setattr(pair_correlation, "mixes", lambda: {"NBA": mix})
    # The box counts rebounds and assists in hundredths, so each line falls between two of them.
    board = [
        {**offer, "Line": offer["Line"] if offer["Market"] == "PTS" else 100 * offer["Line"]}
        for offer in _board()
    ]
    rho = {}
    for run, games in (("alone", {}), ("mixed", {("NBA", "2026-12-04", "BOS/NYK"): _simulated()})):
        monkeypatch.setattr(simulation, "board_draws", lambda _at, games=games: games)
        corr_sink: list = []
        _search(monkeypatch, board, corr_sink=corr_sink, scored_at=pd.Timestamp("2026-12-04"))
        rho[run] = {frozenset((row["leg_a"], row["leg_b"])): row["rho"] for row in corr_sink}

    def rises(eta):
        return pytest.approx(pair_correlation.RHO_MAX * np.tanh(eta), abs=0.03)

    simulated = np.arctanh(0.5 / pair_correlation.RHO_MAX)
    assert rho["alone"][frozenset({tatum, brown})] == rises(0.4)
    assert rho["mixed"][frozenset({tatum, brown})] == rises(0.5 * 0.4 + simulated)
    assert rho["mixed"][frozenset({tatum, brunson})] == rises(2.0 * 0.3)
    # Towns plays in 1,000 of the games, too few to read him in.
    for other in (tatum, brown, brunson):
        pair = frozenset({towns, other})
        assert rho["mixed"][pair] == rho["alone"][pair]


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
    assert teammates["rho"] == pytest.approx(_rho(0.4))


def test_a_line_record_with_no_listed_position_prices_as_one_listed_at_minus_one(
    monkeypatch, lines
):
    """``score_team_offers`` leaves a line's ``Player position`` NaN, which turns the whole
    column to float; the players' slots and every pair holding a line must read the same."""
    liked = [{**line, "Fit Prob": 0.70, "EV": 0.70 * line["Boost"]} for line in lines.values()]
    unlisted = [{**line, "Player position": np.nan} for line in liked]

    listed_sink, unlisted_sink = [], []
    listed_offers, listed_parlays = _search(monkeypatch, [*_board(), *liked], corr_sink=listed_sink)
    offers, parlays = _search(monkeypatch, [*_board(), *unlisted], corr_sink=unlisted_sink)

    assert unlisted_sink == listed_sink
    assert any(row["rho"] == 0.0 and row["modifier"] == 1.0 for row in unlisted_sink)
    assert offers["Position"].tolist() == listed_offers["Position"].tolist()
    assert parlays["legs"].tolist() == listed_parlays["legs"].tolist()
    assert parlays["Corr Pairs"].tolist() == listed_parlays["Corr Pairs"].tolist()


def test_an_entry_holds_a_line_beside_a_player_of_each_team_at_zero_correlation(monkeypatch, lines):
    # Lines the fit likes over every player leg, so the search keeps entries holding one. The
    # visitors' line is no other line's subject, so only the line rule keeps it from pairing up.
    away_points = {**lines["team"], "Player": "NYK", "Team": "NYK", "Opponent": "BOS"}
    liked = [
        {**line, "Fit Prob": 0.70, "EV": 0.70 * line["Boost"]}
        for line in (*lines.values(), away_points)
    ]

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
        assert entry["P"] == pytest.approx(np.prod(claimed) * entry["Boost"])
    assert parlay_df[["EV", "Model EV", "Market EV"]].notna().all().all()


def test_a_games_pool_adds_its_best_lines_outside_the_player_caps(monkeypatch, lines):
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_PLAYER", 2)
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_TEAM", 3)
    monkeypatch.setattr(correlation, "_MAX_OFFERS_PER_GAME", 5)
    players = [
        {"Team": team, "Player": f"{team}{i}", "Market": "PTS", "Line": 10.5, "EV": ev + i / 100}
        | {"Offer Fit Prob": 0.5, "Fit Median": 10.5}
        for team, ev in (("BOS", 0.90), ("NYK", 0.93))
        for i in range(3)
    ]
    spreads = [{**lines["matchup"], "Line": -3.5 - i, "EV": 0.80 + i / 100} for i in range(6)]
    alternate = {**lines["matchup"], "Line": -12.5, "EV": 0.99, "Main Line": False}
    game_df = pd.DataFrame([*players, *spreads, alternate]).fillna(
        {"Market Level": "player", "Main Line": True}
    )

    pool = select_bet_offers(game_df)

    # The player caps fill as they do without the lines, dropping BOS0; the four best
    # spreads join them whatever the caps, and the alternate rung, best of all, never does.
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


def test_a_line_joins_a_storys_entries_and_none_of_its_prose(monkeypatch, lines):
    """A story's entries may hold a line; no headline names one, it is no star and moves no
    player's star, and its case says nothing (its form, matchup and model columns are a
    player's, blank on a line)."""
    story_sink: list = []
    _search(monkeypatch, [*_board(), *lines.values()], story_sink=story_sink)
    (ctx,) = story_sink
    assert sorted(ctx.leg_indices) == sorted(ctx.bet_df)
    assert any(team_legs.is_line(leg) for leg in ctx.bet_df.values())

    offers = pd.DataFrame([*_board(), *lines.values()])
    offers["Stat"] = offers["Market"]
    enriched = enrich_legs(
        [_leg(offer) for offer in offers.to_dict("records")], offer_index(offers)
    )
    assert [leg.player for leg in enriched] == [player for player, *_ in _PLAYERS]

    board = pd.DataFrame(_board()).assign(Position="")
    alone = attach_prominence(board.copy())["Star"].tolist()
    with_lines = pd.concat([board, pd.DataFrame(list(lines.values()))], ignore_index=True)
    stars = attach_prominence(with_lines.assign(Position=""))["Star"].tolist()
    assert stars == [*alone, 0.0, 0.0, 0.0]

    assert attach_offer_why(pd.DataFrame(list(lines.values())))["Why"].tolist() == ["", "", ""]


def test_a_storys_headline_never_reads_a_line_as_a_player(monkeypatch, lines):
    """Hockey's BOS leg shares a player, side and number with this game's BOS spread; a story
    holding the spread takes none of its words from hockey."""
    spread = {**lines["matchup"], "Fit Prob": 0.80, "EV": 1.46, "Game Tie": "loss"}
    board = [_player(*row[:-1], 0.60) for row in _PLAYERS]
    story_sink: list = []
    _search(monkeypatch, [*board, spread], story_sink=story_sink)
    (ctx,) = story_sink
    # The simulation ties the spread to every player, tighter than any two of them.
    (at,) = (i for i, leg in ctx.bet_df.items() if leg["Player"] == "BOS")
    players = [i for i in ctx.bet_df if i != at]
    ctx.g.C[at, players] = ctx.g.C[players, at] = 0.5
    hockey = {**spread, "League": "NHL", "Game": "BOS/MTL", "Avg 5": 9.0, "DVPOA": 0.4}
    offers = pd.DataFrame([hockey, *board]).assign(Star=0.0)
    offers["Stat"] = offers["Market"]
    told = []
    monkeypatch.setattr(
        menu, "thesis_variants", lambda legs, **_: told.append(legs) or (["A story"], 0)
    )

    stories = menu.build_game_stories(story_sink, offers)

    builders = stories.loc[stories["objective"] == "builder", "legs"]
    assert any(leg["player"] == "BOS" for legs in builders for leg in legs)
    assert {leg.player for legs in told for leg in legs} <= {player for player, *_ in _PLAYERS}
    assert not stories["dek"].str.contains("BOS").any()


def test_the_cross_game_ledger_deals_no_line(lines):
    games = ["BOS/MIA", "NYK/PHI", "DAL/PHX"]
    slate_players = [_offer_row(f"Player {game}", game) for game in games]
    slate_lines = [
        {**line, "Date": SLATE.isoformat(), "Game": "BOS/NYK", "Platform": "Underdog", "Pick": True}
        for line in lines.values()
    ]
    slate = pd.DataFrame([*slate_players, *slate_lines])
    dealt = candidates(slate, pd.DataFrame())
    assert dealt
    assert {leg["level"] for c in dealt for leg in c.legs} == {"player"}


def _side(player: str, team: str | None) -> dict:
    return {"Player": player, "Team": team}


def _game_line(market: str, level: str = "matchup", team: str = "BOS") -> dict:
    """A line of the BOS/NYK game, keyed on ``team``: the home side unless a team's own."""
    return {
        "Player": team,
        "Team": team,
        "Game": "BOS/NYK",
        "Market": market,
        "Market Level": level,
    }


def test_an_entry_needs_distinct_players_and_both_teams():
    assert validate_parlay_legs([_side("A", "NYK"), _side("B", "SAS")]) == (True, "")
    ok, reason = validate_parlay_legs([_side("A", "NYK"), _side("A", "SAS")])
    assert not ok and "player" in reason.lower()
    ok, reason = validate_parlay_legs([_side("A", "NYK"), _side("B", "NYK")])
    assert not ok and "team" in reason.lower()
    # A combo leg carrying no Team can't satisfy the both-teams rule on its own.
    assert not validate_parlay_legs([_side("A", "NYK"), _side("B", None)])[0]
    # A combo is its players' subject.
    ok, reason = validate_parlay_legs([_side("A Smith", "NYK"), _side("A Smith + B Jones", "SAS")])
    assert not ok and "player" in reason.lower()


def test_relaxing_both_teams_relaxes_nothing_else():
    """The story menu relaxes the both-teams rule for a game whose model edge is one-sided,
    a single-team preset then a legitimate start; never the distinct-player rule or a
    line's own rule."""
    one_team = [_side("A", "NYK"), _side("B", "NYK")]
    assert validate_parlay_legs(one_team, require_both_teams=False) == (True, "")
    ok, reason = validate_parlay_legs(
        [_side("A", "NYK"), _side("A", "NYK")], require_both_teams=False
    )
    assert not ok and "player" in reason.lower()
    with_line = [_game_line("match moneyline"), _side("A", "BOS"), _side("C", "MIA")]
    assert not validate_parlay_legs(with_line, require_both_teams=False)[0]


def test_a_line_needs_a_player_of_each_of_its_teams_and_never_counts_as_a_side():
    # Underdog refuses a game line unless a player of both teams is selected.
    moneyline = _game_line("match moneyline")
    ok, reason = validate_parlay_legs([moneyline, _side("A", "BOS")])
    assert not ok and reason
    assert validate_parlay_legs([moneyline, _side("A", "BOS"), _side("B", "NYK")]) == (True, "")
    # The NYK team line names NYK, not a player of it.
    away_points = _game_line("team points", "team", "NYK")
    assert not validate_parlay_legs([away_points, _side("A", "BOS")])[0]
    # Two teams' lines make no entry, whoever sits beside them.
    both_sides = [_side("A", "BOS"), _side("B", "NYK")]
    assert not validate_parlay_legs([moneyline, away_points, *both_sides])[0]
    # One combo of both teams' players covers both sides, yet reads as a player of neither:
    # the safe side of Underdog's rule.
    combo = _side("A + B", "BOS/NYK")
    assert not validate_parlay_legs([moneyline, combo, _side("C", "BOS")])[0]


def test_a_games_matchup_and_total_never_share_an_entry():
    legs = [
        _game_line("match spread"),
        _game_line("match points", "game"),
        _side("A", "BOS"),
        _side("B", "NYK"),
    ]
    ok, reason = validate_parlay_legs(legs)
    assert not ok
    assert "line" in reason.lower()


def test_captured_game_option_uses_its_pair_cell_and_prices_its_combo(monkeypatch, lines):
    game = {
        **lines["game"],
        "Game ID": "400",
        "Game Market": "total",
        "Game Window": "1h",
        "Game Outcome": "over",
        "Game Tie": "loss",
        "Game Option ID": "first-half-over",
        "Fit Prob": 0.55,
        "EV": 1.04,
    }
    board = [{**r, "Game ID": "400"} for r in _board()]
    sink = []
    _, entries = _search(monkeypatch, [*board, game], corr_sink=sink)
    mixed = entries.loc[entries["Entry Type"].eq("Combo")]
    assert not mixed.empty
    # The stake held back for the picks still pays when the line alone misses.
    assert (mixed["EV"] > mixed["Joint Prob"] * mixed["Boost"]).all()
    assert np.allclose(mixed["Joint Prob"] * mixed["Break-even Payout"], 1)
    assert all(
        mixed["legs"].map(
            lambda legs: sum(leg["game_option_id"] == "first-half-over" for leg in legs)
        )
        == 1
    )
    assert any("first-half-over" in row["leg_a"] + row["leg_b"] for row in sink)


def test_a_ladders_main_rung_is_the_one_priced_nearest_even_money():
    """One main line per ladder: a player's market by its payout against the even pick, a
    game's market and window by its fair price against a coin flip; a moneyline has no
    ladder, and both sides of the main line are main."""
    base = {"League": "NBA", "Date": "2026-12-24", "Player": "BOS"}
    rows = [
        {**base, "Player": "Jayson Tatum", "Market": "PTS", "Market Level": "player"}
        | {"Line": line, "Boost": boost}
        for line, boost in ((22.5, 1.20), (26.5, 1.75), (30.5, 2.40))
    ]
    game = {**base, "Market Level": "game", "Game Market": "total", "Game Window": "full"}
    rows += [
        {**game, "Market": f"full total {side} push", "Line": line, "Game Fair Prob": prob}
        for line, over in ((218.5, 0.62), (223.5, 0.51), (228.5, 0.40))
        for side, prob in (("over", over), ("under", 1 - over))
    ]
    moneyline = {**base, "Market Level": "matchup", "Game Market": "moneyline", "Line": 0.0}
    rows += [
        {**moneyline, "Game Window": "full", "Market": f"full moneyline {side} push"}
        | {"Game Fair Prob": prob}
        for side, prob in (("home", 0.7), ("away", 0.3))
    ]
    offers = pd.DataFrame(rows)

    main = team_legs.main_line(offers, even_pick=1.78)

    assert offers.loc[main, "Line"].tolist() == [26.5, 223.5, 223.5, 0.0, 0.0]


def test_a_rung_whose_side_the_app_does_not_post_is_never_main_and_warns_nothing():
    """A payout of 0 is a side the app does not post: its rung is infinitely far from even
    money, by a log of 0 that numpy is told to expect."""
    rung = {"League": "NBA", "Date": "2026-12-24", "Player": "Jayson Tatum", "Market": "PTS"}
    offers = pd.DataFrame(
        [
            rung | {"Market Level": "player", "Line": line, "Boost": boost}
            for line, boost in ((22.5, 0.0), (26.5, 2.40))
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        main = team_legs.main_line(offers, even_pick=1.78)

    assert main.tolist() == [False, True]
