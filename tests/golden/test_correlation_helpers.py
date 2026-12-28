"""``find_correlation`` (``prediction/correlation.py``) and the snapshots it feeds.

Each test is a slate that once broke the board: an empty slate, a back-to-back, a combo leg
on parquet, a goalie named like a combo, MLB's batting slots, one league's market names
leaking into the next, partner lists landing on the next game's rows. The parlay engine's
numbers are pinned on identity correlation in ``test_parlay_search.py``; here only the
assembly is. The pair model's tables are hand-made, so no weekly refit moves them.

``persist.write_current_game_corr`` fans the search's ``corr_sink`` out into the rho
snapshot (platform- and line-independent) and the per-platform pair-modifier snapshot.
"""

from __future__ import annotations

import warnings
from itertools import permutations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers.io import PAIR_MODIFIER_COLS
from sportstradamus.prediction import correlation, pair_correlation, persist
from sportstradamus.prediction.correlation import (
    _annotate_correlation_columns,
    _build_cmarket,
    _build_correlation_matrices,
    _resolve_player_positions,
    find_correlation,
)
from sportstradamus.prediction.parlay import GameArrays
from sportstradamus.stats import StatsNBA, StatsNFL, StatsWNBA


class _FakeStats:
    """Minimal stand-in for a league ``Stats`` object.

    ``find_correlation``'s non-MLB branch names each leg's position code from the
    league's ``positions``, calls ``profile_market`` (side-effect only here) and reads
    ``playerProfile`` for the usage + tiebreaker columns that drive position ranking.
    A league's pair model reads its players' trailing shares off ``gamelog``, which
    holds no game unless a test writes one.
    """

    def __init__(self, profile: pd.DataFrame, positions: list[str]) -> None:
        self.playerProfile = profile
        self.positions = positions
        self.log_strings = {"player": "PLAYER_NAME", "date": "GAME_DATE"}
        self.gamelog = pd.DataFrame(columns=list(self.log_strings.values()))

    def profile_market(self, _usage_col: str) -> None:
        pass


def _stats_for(league: str, players: list[str], usage_col: str, tiebreaker_col: str) -> _FakeStats:
    uniq = list(dict.fromkeys(players))
    profile = pd.DataFrame(
        {
            usage_col: np.linspace(36.0, 18.0, len(uniq)),
            tiebreaker_col: np.linspace(0.34, 0.14, len(uniq)),
        },
        index=pd.Index(uniq, name="PLAYER_NAME"),
    )
    stats_class = {"NBA": StatsNBA, "NFL": StatsNFL, "WNBA": StatsWNBA}[league]
    return _FakeStats(profile, stats_class().positions)


def test_find_correlation_empty_slate_returns_column_stable_frames() -> None:
    """Every league skipped ⇒ no offers, and the old unguarded ``df["Player"]`` raised
    KeyError there — which cli.py's bare except swallowed, dropping the whole platform's
    slate. The empty frame must still carry the columns cli.py reads before ``.empty``."""
    offer_df, parlay_df = find_correlation([], {}, "Underdog")

    assert offer_df.empty
    assert parlay_df.empty
    assert "Market" in offer_df.columns
    assert "Boost" in offer_df.columns


def _stamped(offers: list[dict]) -> list[dict]:
    """``offers`` as a scoring run hands them to ``find_correlation``: each with the EV
    stamp's fitted chance (``blend/ev_stamp.py``), here a notch under the model's, and
    the ``EV`` that chance is worth at the leg's own payout."""
    stamped = []
    for offer in offers:
        fit_prob = round(offer["Win Prob"] - 0.05, 4)
        stamped.append(offer | {"Fit Prob": fit_prob, "EV": fit_prob * offer["Boost"]})
    return stamped


def _stub_corr_sources(monkeypatch, c_map: dict[tuple[str, str], float]) -> None:
    """Stand a fixed ``c_map`` in for every game's pair-model map, so a slate scores the same
    on any box. No league reads a link either: on a box holding the NBA's gitignored link store,
    the read would join it on gamelog columns these fakes lack."""
    monkeypatch.setattr(pair_correlation, "LINK_MARKETS", {})
    monkeypatch.setattr(correlation, "_model_corr_map", lambda *a, **k: c_map)


# Three legs a team, each its own player, Boost == UNDERDOG_BOOST_BASELINE
# (post-normalize 1.0): enough for an entry at every size the search builds.
def _wnba_offers() -> list[dict]:
    raw = [
        ("Aja Wilson", "LVA", "NYL", "PTS", 22.5, 3, 0.82),
        ("Jackie Young", "LVA", "NYL", "PRA", 27.5, 1, 0.80),
        ("Kelsey Plum", "LVA", "NYL", "AST", 4.5, 1, 0.81),
        ("Sabrina Ionescu", "NYL", "LVA", "PTS", 19.5, 1, 0.83),
        ("Breanna Stewart", "NYL", "LVA", "REB", 8.5, 2, 0.79),
        ("Jonquel Jones", "NYL", "LVA", "PTS", 14.5, 3, 0.84),
    ]
    return [
        {
            "League": "WNBA",
            "Date": "2026-05-08",
            "Team": team,
            "Opponent": opp,
            "Player": player,
            "Market": market,
            "Line": line,
            "Boost": UNDERDOG_BOOST_BASELINE,  # post-normalization 1.0
            "Bet": "Over",
            "Win Prob": mp,
            "Market Prob": round(mp - 0.10, 4),
            "Model EV": 1.0 + (mp - 0.5),
            "Market EV": 1.0,
            "Kelly": 1.0,
            "Player position": pos,
            "Market Level": "player",
        }
        for player, team, opp, market, line, pos, mp in raw
    ]


# The cMarket tokens the WNBA slate resolves to: LVA is listed first, so NYL is the
# ``_OPP_`` side.
_WNBA_TOKENS = ("C1.PTS", "G1.PRA", "G2.AST", "_OPP_G1.PTS", "_OPP_F1.REB", "_OPP_C1.PTS")


def test_find_correlation_builds_one_game_frame_per_game_date(monkeypatch) -> None:
    """A team with offers on two dates plays two games. Grouped by team alone, a
    back-to-back made one frame of both nights: parlays mixing the two, one story
    context under one date, partner lists naming the other night's lines, and a line
    posted at the same number both nights kept once. The earlier game is walked first,
    because the stored correlation slice keeps the first of two rows for a game and
    leg pair."""
    _stub_corr_sources(monkeypatch, dict.fromkeys(permutations(_WNBA_TOKENS, 2), 0.2))
    first = _stamped(_wnba_offers())
    later = [{**leg, "Date": "2026-05-09", "Line": leg["Line"] + 1.0} for leg in first]
    later[0]["Line"] = first[0]["Line"]
    offers = later + first
    stats = {
        "WNBA": _stats_for("WNBA", [o["Player"] for o in offers], "MIN short", "USG_PCT short")
    }
    story_sink: list = []

    offer_df, parlay_df = find_correlation(
        offers, stats, "Underdog", contest_variant="power", story_sink=story_sink
    )

    assert [(ctx.game, ctx.date) for ctx in story_sink] == [
        ("LVA/NYL", "2026-05-08"),
        ("LVA/NYL", "2026-05-09"),
    ]
    for ctx in story_sink:
        assert {leg["Date"] for leg in ctx.bet_df.values()} == {ctx.date}
        assert len(ctx.bet_df) == len(first)

    assert set(parlay_df["Date"]) == {"2026-05-08", "2026-05-09"}
    for legs, date in zip(parlay_df["legs"], parlay_df["Date"], strict=True):
        assert {leg["date"] for leg in legs} == {date}

    # All but one of the later night's lines are a point higher, so a partner's line
    # tells its date.
    lines_on = {
        date: set(zip(legs["Player"], legs["Line"], strict=True))
        for date, legs in offer_df.groupby("Date")
    }
    for _, leg in offer_df.iterrows():
        partners = leg["Corr Same"] + leg["Corr Opp"]
        assert partners
        assert {(p["player"], p["line"]) for p in partners} <= lines_on[leg["Date"]]


def test_find_correlation_warns_of_nothing_and_leaves_the_callers_warnings_on(
    monkeypatch,
) -> None:
    """The search once switched every warning off for the rest of the process. One it hid:
    a game's entries were appended to an empty frame of untyped columns, which pandas warns
    a later version will answer by turning each number column into objects."""
    _stub_corr_sources(monkeypatch, dict.fromkeys(permutations(_WNBA_TOKENS, 2), 0.2))
    offers = _stamped(_wnba_offers())
    stats = {
        "WNBA": _stats_for("WNBA", [o["Player"] for o in offers], "MIN short", "USG_PCT short")
    }

    with warnings.catch_warnings(), pd.option_context("mode.chained_assignment", "warn"):
        warnings.simplefilter("error")
        filters = list(warnings.filters)
        _, parlay_df = find_correlation(offers, stats, "Underdog", contest_variant="power")
        assert warnings.filters == filters

    assert not parlay_df.empty
    assert pd.api.types.is_integer_dtype(parlay_df["Bet Size"])
    assert pd.api.types.is_float_dtype(parlay_df["EV"])


def test_a_name_holding_vs_is_a_player_and_only_a_plus_makes_a_combo() -> None:
    """A combo leg is "A + B". The test once read any "vs" and a letter as one, so a name
    like Vasilevskiy or Bobrovsky left the search with no slot, partner or entry."""
    players = ["Lane Kravsky", "Ike Moore"]
    legs = pd.DataFrame(
        {
            "Player": [*players, "Ike Moore + Lane Kravsky"],
            "Team": ["BOS", "BOS", "BOS"],
            "Player position": [1, 1, [1, 1]],
            "Market Level": ["player"] * 3,
        }
    )

    resolved = _resolve_player_positions(
        legs, "NBA", _stats_for("NBA", players, "MIN short", "USG_PCT short")
    )

    assert sorted(resolved["Player"]) == sorted(players)
    assert resolved["Player position"].str.match(r"^[A-Z]+\d$").all()


class _FakeMLBStats:
    """Stand-in for ``StatsMLB`` in the MLB branch of ``_resolve_player_positions``.

    ``get_depth`` records the arguments it was handed and writes the batting
    slots onto ``playerProfile`` the way the real method does — a dict pandas
    aligns on the profile index, so a player the profile does not carry stays
    absent from the ``depth`` column. A ``None`` slot puts a player in the
    profile with no entry in that dict, i.e. NaN depth, which is what the real
    method's ``continue`` leaves behind for a hitter it cannot place. Its ``gamelog``
    holds no game: MLB's pair model reads no share off it.
    """

    def __init__(self, slots: dict[str, int | None]) -> None:
        self.playerProfile = pd.DataFrame(index=pd.Index(list(slots), name="playerName"))
        self.log_strings = {"player": "playerName", "date": "gameDate"}
        self.gamelog = pd.DataFrame(columns=list(self.log_strings.values()))
        self._slots = {k: v for k, v in slots.items() if v is not None}
        self.depth_calls: list[tuple[list[dict], object]] = []

    def get_depth(self, offers, date=None):
        self.depth_calls.append((offers, date))
        self.playerProfile["depth"] = self._slots


# "Player position" is 0 on every real MLB leg (playerProfile["position"] is only
# filled by the non-MLB get_depth), so the fixture pins it there: the branch has to
# resolve the batting slot from the stats object, not from the column.
def _mlb_legs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Player": player,
                "Team": team,
                "Date": "2026-09-04",
                "Market": "hits",
                "Player position": 0,
                "Market Level": "player",
            }
            for player, team in [
                ("Kyle Tucker", "CHC"),
                ("Nico Hoerner", "CHC"),
                ("Shota Imanaga", "CHC"),
                ("Kyle Tucker + Shota Imanaga", "CHC"),
                ("Ian Happ", "CHC"),
                ("Oneil Cruz", "PIT"),
            ]
        ]
    )


def _mlb_stats() -> _FakeMLBStats:
    return _FakeMLBStats(
        {"Kyle Tucker": 3, "Nico Hoerner": 9, "Shota Imanaga": 0, "Ian Happ": None}
    )


def test_resolve_player_positions_mlb_labels_batting_slots() -> None:
    """MLB slots come from ``get_depth``, not the always-zero offer column.

    Reading the offer column labeled every MLB leg ``P``, so every batter pair
    looked up a missing correlation row and scored rho 0. Slots 1-9 become
    ``B1``..``B9``; the three ways a leg misses — a pitcher's slot 0, a NaN depth
    (Ian Happ, in the profile but unplaced), and a player the profile never
    carried at all (Oneil Cruz) — all fall through to ``P``. Combo legs keep the
    one-label-per-component list shape ``_build_cmarket`` expects.
    """
    stat_data = _mlb_stats()

    resolved = _resolve_player_positions(_mlb_legs(), "MLB", stat_data)

    assert list(resolved["Player position"]) == ["B3", "B9", "P", ["B3", "P"], "P", "P"]
    assert len(stat_data.depth_calls) == 1  # once for the league, not once per leg
    records, call_date = stat_data.depth_calls[0]
    # Dated: a hitter offered for a later game gets that game's slot, as his features do.
    assert records == [
        {"Player": player, "Team": team, "Date": "2026-09-04"}
        for player, team in [
            ("Kyle Tucker", "CHC"),
            ("Nico Hoerner", "CHC"),
            ("Shota Imanaga", "CHC"),
            ("Kyle Tucker + Shota Imanaga", "CHC"),
            ("Ian Happ", "CHC"),
            ("Oneil Cruz", "PIT"),
        ]
    ]
    assert call_date is None  # the default, today, exactly as serve.py calls it


# An MLB combo leg survives the correlation stage where other leagues' combo legs
# don't, so the slate keeps a cross-team one as a pin against it reaching persist
# unhandled.
def _mlb_offers() -> list[dict]:
    raw = [
        # player, team, opp, market, line
        ("Kyle Tucker", "CHC", "PIT", "hits", 0.5),
        ("Nico Hoerner", "CHC", "PIT", "total bases", 1.5),
        ("Shota Imanaga", "CHC", "PIT", "pitcher strikeouts", 5.5),
        ("Oneil Cruz", "PIT", "CHC", "hits", 0.5),
        ("Bryan Reynolds", "PIT", "CHC", "runs", 0.5),
        ("Kyle Tucker + Oneil Cruz", "CHC/PIT", "PIT/CHC", "hits", 0.5),
    ]
    return [
        {
            "League": "MLB",
            "Date": "2026-09-04",
            "Team": team,
            "Opponent": opp,
            "Player": player,
            "Market": market,
            "Line": line,
            "Boost": UNDERDOG_BOOST_BASELINE,  # post-normalization 1.0
            "Bet": "Over",
            "Win Prob": 0.81,
            "Market Prob": 0.71,
            "Model EV": 1.31,
            "Market EV": 1.0,
            "Kelly": 1.0,
            "Player position": 0,
            "Market Level": "player",
        }
        for player, team, opp, market, line in raw
    ]


def test_find_correlation_mlb_position_stays_a_string_column() -> None:
    """The ``Position`` writeback must not leak a combo leg's list of labels.

    ``persist`` writes the offers frame to parquet, and pyarrow refuses a column
    mixing lists with strings, so a single combo leg would take prophecize down.
    Combo legs get ``""``, the blank every reader of ``Position`` already skips,
    while ``Player position`` keeps the list ``_build_cmarket`` splits on.
    """
    stat_data = _FakeMLBStats(
        {
            "Kyle Tucker": 3,
            "Nico Hoerner": 9,
            "Shota Imanaga": 0,
            "Oneil Cruz": 2,
            "Bryan Reynolds": 5,
        }
    )

    offer_df, _ = find_correlation(_stamped(_mlb_offers()), {"MLB": stat_data}, "Underdog")

    assert all(isinstance(p, str) for p in offer_df["Position"])
    labels = dict(zip(offer_df["Player"], offer_df["Position"], strict=True))
    assert labels["Kyle Tucker"] == "B3"
    assert labels["Shota Imanaga"] == "P"
    assert labels["Kyle Tucker + Oneil Cruz"] == ""
    pa.Table.from_pandas(offer_df[["Position"]])  # the snapshot write, which a mix aborts


def _cmarket_tokens(league: str, platform: str, position: str, *labels: str) -> list[list[str]]:
    legs = pd.DataFrame({"Player position": position, "Market": list(labels)})
    return list(_build_cmarket(legs, league, platform)["cMarket"])


def test_build_cmarket_keeps_one_leagues_names_out_of_the_next() -> None:
    """A platform's leagues are built one after the other and each names a market its own
    way. One map shared by them all once carried NBA's ``fantasy points prizepicks`` into
    every league built after it."""
    assert _cmarket_tokens("NHL", "Underdog", "C1", "Points") == [["C1.points"]]
    assert _cmarket_tokens("NBA", "Underdog", "P1", "Points", "Fantasy Points") == [
        ["P1.PTS"],
        ["P1.fantasy points prizepicks"],
    ]
    assert _cmarket_tokens("NFL", "Underdog", "QB1", "Fantasy Points") == [
        ["QB1.fantasy points underdog"]
    ]


def _matrix_game() -> tuple[pd.DataFrame, dict]:
    game_df = pd.DataFrame(
        {
            "Win Prob": [0.6, 0.5, 0.7],
            "Fit Prob": [0.52, 0.49, 0.55],
            "Market Prob": [0.55, 0.48, 0.66],
            "Boost": [1.0, 1.0, 1.0],
            "Player": ["A", "B", "C"],
            "Bet": ["Over", "Over", "Over"],
            "cMarket": [["G1.PTS"], ["G2.AST"], ["C1.REB"]],
            "Market": ["Test1", "Test2", "Test3"],
            "Market Level": "player",
        }
    )
    return game_df, game_df.to_dict("index")


def _annotated_game() -> tuple[pd.DataFrame, GameArrays]:
    """The matrix game as one night's frame, C correlated with both A and B."""
    game_df, game_dict = _matrix_game()
    game_df = game_df.assign(
        League="NBA", Team=["NYK", "SAS", "NYK"], Line=[24.5, 6.5, 9.5], Date="2026-06-03"
    )
    c_map = {("G1.PTS", "C1.REB"): 0.4, ("G2.AST", "C1.REB"): 0.2}
    g = _build_correlation_matrices(game_df, game_dict, c_map, {}, {}, "Underdog", None, {})
    return game_df, g


def test_annotate_leaves_a_players_row_of_another_date_alone() -> None:
    """A game's partner lists belong to that game's rows. Matched on player and market
    alone, they also landed on the same player's row of the series' next game."""
    game_df, g = _annotated_game()
    next_game = game_df.assign(Date="2026-06-05")
    df = pd.concat([game_df, next_game], ignore_index=True).assign(
        **{"Corr Same": None, "Corr Opp": None}
    )

    _annotate_correlation_columns(df, game_df, game_df, g, {})

    assert df.loc[df["Date"] == "2026-06-03", "Corr Same"].notna().all()
    assert df.loc[df["Date"] == "2026-06-05", ["Corr Same", "Corr Opp"]].isna().all(axis=None)


# A quarterback's yards run with his own receiver's, more for a receiver who sees more of
# the targets; two quarterbacks' yards run together across the line; one receiver's catches
# run with his own yards. Every other pair reads zero.
_PAIR_TABLE = {
    "pairs": {},
    "cells": {
        "team|QB|passing yards|WR|receiving yards": 0.4,
        "opp|QB|passing yards|QB|passing yards": 0.1,
        "player|WR|receiving yards|WR|receptions": 1.5,
    },
    "slopes": {
        "team|QB|passing yards|WR|receiving yards": {
            "share": "target share",
            "center": 0.2,
            "slope": 2.0,
        }
    },
}


def _rho(eta: float) -> float:
    return pair_correlation.RHO_MAX * np.tanh(eta)


def _nfl_offers() -> list[dict]:
    raw = [
        ("Arm One", "SEA", "LV", "Passing Yards", 240.5, 1, 0.56),
        ("Wide One", "SEA", "LV", "Receiving Yards", 70.5, 2, 0.55),
        ("Wide Two", "SEA", "LV", "Receiving Yards", 40.5, 2, 0.54),
        ("Arm Opp", "LV", "SEA", "Passing Yards", 220.5, 1, 0.57),
    ]
    return [
        {
            "League": "NFL",
            "Date": "2026-11-29",
            "Team": team,
            "Opponent": opp,
            "Player": player,
            "Market": market,
            "Line": line,
            "Boost": UNDERDOG_BOOST_BASELINE,
            "Bet": "Over",
            "Win Prob": chance,
            "Market Prob": round(chance - 0.05, 4),
            "Model EV": 1.0 + (chance - 0.5),
            "Market EV": 1.0,
            "Kelly": 1.0,
            "Player position": position,
            "Market Level": "player",
        }
        for player, team, opp, market, line, position, chance in raw
    ]


def test_find_correlation_prices_a_league_with_a_pair_table_from_it(monkeypatch) -> None:
    """NFL has a pair table, so a game's correlations come from the model and each listed
    player's trailing share."""
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NFL": _PAIR_TABLE})
    offers = _stamped(_nfl_offers())
    stat_data = _stats_for(
        "NFL", [o["Player"] for o in offers], "snap pct short", "route participation short"
    )
    weeks = ["2026-11-01", "2026-11-08", "2026-11-15", "2026-11-22", "2026-12-06"]
    # Newest first, as no gamelog promises an order.
    stat_data.gamelog = pd.DataFrame(
        {
            "player display name": ["Wide One"] * 5 + ["Wide Two"] * 4,
            "gameday": weeks + weeks[:4],
            # Wide One's last four games before the board average 0.30; the game after it
            # must not count.
            "target share": [0.2, 0.3, 0.4, 0.3, 0.9, 0.1, 0.1, 0.1, 0.1],
        }
    ).iloc[::-1]
    stat_data.log_strings = {"player": "player display name", "date": "gameday"}
    corr_sink: list = []

    find_correlation(
        offers, {"NFL": stat_data}, "Underdog", contest_variant="power", corr_sink=corr_sink
    )

    rho = {
        frozenset(leg.split("|")[0] for leg in (row["leg_a"], row["leg_b"])): row["rho"]
        for row in corr_sink
    }
    assert rho[frozenset({"Arm One", "Wide One"})] == pytest.approx(_rho(0.4 + 2.0 * 0.10))
    assert rho[frozenset({"Arm One", "Wide Two"})] == pytest.approx(_rho(0.4 - 2.0 * 0.10))
    assert rho[frozenset({"Arm One", "Arm Opp"})] == pytest.approx(_rho(0.1))
    assert rho[frozenset({"Wide One", "Wide Two"})] == 0.0


def _row(platform, league, game, leg_a, leg_b, rho, modifier):
    return {
        "Platform": platform,
        "League": league,
        "Date": "2026-06-12",
        "Game": game,
        "leg_a": leg_a,
        "leg_b": leg_b,
        "rho": rho,
        "modifier": modifier,
    }


@pytest.fixture
def redirected_paths(tmp_path, monkeypatch):
    corr_path = tmp_path / "current_game_corr.parquet"
    mod_path = tmp_path / "current_pair_modifiers.parquet"
    monkeypatch.setattr(persist, "CURRENT_GAME_CORR_PATH", corr_path)
    monkeypatch.setattr(persist, "CURRENT_PAIR_MODIFIERS_PATH", mod_path)
    return corr_path, mod_path


def test_rho_file_dedups_across_platforms_and_lines_and_keeps_each_date(redirected_paths):
    """Same pair, two platforms x two alt lines -> one rho row (line-independent); the same
    matchup a day later is another game and keeps its own row."""
    corr_path, _ = redirected_paths
    rows = [
        _row("Underdog", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.83),
        _row("Underdog", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.83),
        _row("Sleeper", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.0),
        _row("Sleeper", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.0),
        _row("Sleeper", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.1, 0.0)
        | {"Date": "2026-06-13"},
    ]

    persist.write_current_game_corr(rows)

    corr_df = pd.read_parquet(corr_path)
    assert list(corr_df.columns) == ["League", "Date", "Game", "leg_a", "leg_b", "rho"]
    assert dict(zip(corr_df["Date"], corr_df["rho"], strict=True)) == {
        "2026-06-12": pytest.approx(0.3),
        "2026-06-13": pytest.approx(0.1),
    }


def test_modifier_file_drops_neutral_rows_and_keeps_both_platforms(redirected_paths):
    """1.0 (no-op) modifiers are dropped; distinct per-platform modifiers survive."""
    _, mod_path = redirected_paths
    rows = [
        _row("Underdog", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.83),
        _row("Sleeper", "WNBA", "LVA/NYL", "A|PTS|Over", "B|PTS|Over", 0.3, 0.0),
        _row("Underdog", "WNBA", "LVA/NYL", "A|PTS|Over", "C|AST|Over", 0.1, 1.0),
    ]

    persist.write_current_game_corr(rows)

    mod_df = pd.read_parquet(mod_path)
    assert list(mod_df.columns) == PAIR_MODIFIER_COLS
    assert len(mod_df) == 2  # the 1.0 row is dropped
    by_platform = dict(zip(mod_df["Platform"], mod_df["modifier"], strict=True))
    assert by_platform == {"Underdog": pytest.approx(0.83), "Sleeper": pytest.approx(0.0)}
