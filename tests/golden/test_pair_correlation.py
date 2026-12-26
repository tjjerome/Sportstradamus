"""The pair model: two legs' correlation by what each leg's player is.

Serving (``prediction.pair_correlation``): a pair reads its cell, else its market pair, moved
by side b's share or the teammates' link, and the copula's pair chance. The weekly refit
(``training.pair_table`` via ``training/pair_fit.py``): settled real-line props a game at a
time into a league's table, from a hand-made gamelog. The link store (``stats.pair_links``):
each fetch answers a payload in the live response's shape, the store sits in a temporary
leagues dir and the clock moves only by what the module sleeps. Last, the slip's pair note
(``dashboard/components/pair_note.py``) rendered alone in AppTest.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from nba_api.stats.endpoints import playbyplayv3
from scipy.stats import norm
from streamlit.testing.v1 import AppTest

from sportstradamus import nightly
from sportstradamus.helpers.io import market_file_slug
from sportstradamus.leg_schema import leg_label
from sportstradamus.prediction import pair_correlation
from sportstradamus.prediction.joint import pair_joint
from sportstradamus.prediction.pair_correlation import Leg
from sportstradamus.simulation import monitor
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, nba_client, pair_links
from sportstradamus.training import cli as training_cli
from sportstradamus.training import pair_fit, pair_mix, pair_table
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from tests.golden.test_training_cli_normalization import _scaffold_meditate

QB_YARDS = Leg("QB", "passing yards", {})


WR_YARDS = Leg("WR", "receiving yards", {})


FIRST_ASSISTS = Leg("F1", "assists", {})


FIRST_POINTS = Leg("F1", "points", {})


SECOND_ASSISTS = Leg("F2", "assists", {})


BLUE_SHOTS = Leg("D1", "shots", {})


MATTHEWS_GOALS = Leg("F1", "goals", {}, "Auston Matthews")


NYLANDER_POINTS = Leg("F1", "points", {}, "William Nylander")


# Two linemates' link going into the game priced, the goals a game both earned a point on, read
# in both orders as the store gives it.
LINEMATES = {
    ("Auston Matthews", "William Nylander"): 0.3,
    ("William Nylander", "Auston Matthews"): 0.3,
}


# The prices a market's props take: a prop's chance is its tenth of the prices' over rate.
TENTHS = np.linspace(0.3, 0.7, 10)


SUPPORT = ["scope", "role_a", "market_a", "role_b", "market_b", "p_a", "p_b", "over_a", "over_b"]


def _settled(rng, n: int, rho, a=QB_YARDS, b=WR_YARDS, *, scope="team", share_b=np.nan):
    """``n`` settled pairs of one cell, one row a pair, drawn at correlation ``rho``.

    Each leg gets a chance of its own, one of ``TENTHS``, and goes over where its normal
    score falls below that chance's. Side a is the smaller (role, market), as ``fit`` takes
    pairs. ``rho`` and ``share_b`` are one value, or one a pair.
    """
    a, b = sorted((a, b), key=lambda leg: (leg.role, leg.market))
    p_a, p_b = rng.choice(TENTHS, (2, n))
    score_a, apart = rng.standard_normal((2, n))
    score_b = rho * score_a + np.sqrt(1 - rho**2) * apart
    return pd.DataFrame(
        {
            "scope": scope,
            "role_a": a.role,
            "market_a": a.market,
            "role_b": b.role,
            "market_b": b.market,
            "p_a": p_a,
            "p_b": p_b,
            "over_a": score_a < norm.ppf(p_a),
            "over_b": score_b < norm.ppf(p_b),
            "share_b": share_b,
        }
    )


def _counted(*parts: pd.DataFrame) -> pd.DataFrame:
    """Settled pairs as ``fit`` takes them: one row a support point, with its count ``n``."""
    pairs = pd.concat(parts, ignore_index=True)
    return pairs.groupby(SUPPORT, as_index=False).size().rename(columns={"size": "n"})


def _rho(eta: float) -> float:
    return pair_correlation.RHO_MAX * np.tanh(eta)


def _with_shares(rng, n: int, *, scope="team", spread=0.15) -> pd.DataFrame:
    """``n`` quarterback-by-receiver pairs whose correlation climbs with the receiver's share.

    The shares run ``spread`` either side of 0.2. A tenth are blank, and a blank one pairs
    as the middle of the range does.
    """
    share = rng.uniform(0.2 - spread, 0.2 + spread, n)
    share[rng.random(n) < 0.1] = np.nan
    eta = 0.3 + 4.0 * np.nan_to_num(share - 0.2)
    return _settled(rng, n, _rho(eta), scope=scope, share_b=share)


def test_a_leagues_weekly_table_is_read_ahead_of_the_committed_one(tmp_path, monkeypatch):
    weekly = {"pairs": {"team|passing yards|receiving yards": 0.5}, "cells": {}}
    for league in ("nfl", "xfl"):
        (tmp_path / league).mkdir()
        (tmp_path / league / "corr_pairs.json").write_text(
            json.dumps({"fitted": {"through": "2026-11-29"}, "table": weekly})
        )
    # Uncached, so neither read outlives the test.
    monkeypatch.setattr(pair_correlation, "tables", pair_correlation.tables.__wrapped__)
    committed = pair_correlation.tables()
    monkeypatch.setattr(pair_correlation, "LEAGUES_DIR", tmp_path)

    tables = pair_correlation.tables()

    assert committed["NFL"] != weekly
    assert tables["NFL"] == weekly
    # A league the committed file does not name is served from its weekly table alone.
    assert "XFL" not in committed
    assert tables["XFL"] == weekly


def test_a_pair_reads_its_cell_else_its_market_pair_else_zero():
    table = {
        "pairs": {"team|assists|points": 0.2, "opp|points|shots": -0.4},
        "cells": {"team|D1|points|F1|assists": 0.5, "team|F1|assists|F1|points": 0.6},
    }

    def served(scope: str, one: Leg, other: Leg) -> float:
        forward = pair_correlation.correlation(table, scope, one, other, {})
        assert pair_correlation.correlation(table, scope, other, one, {}) == forward
        return forward

    assert served("team", FIRST_ASSISTS, Leg("D1", "points", {})) == pytest.approx(_rho(0.5))
    assert served("team", SECOND_ASSISTS, Leg("D1", "points", {})) == pytest.approx(_rho(0.2))
    # One role on both sides: the market alone orders the legs.
    assert served("team", FIRST_POINTS, FIRST_ASSISTS) == pytest.approx(_rho(0.6))
    # A market pair is keyed by its markets in order, whatever roles carry them.
    assert served("opp", BLUE_SHOTS, FIRST_POINTS) == pytest.approx(_rho(-0.4))
    assert served("team", BLUE_SHOTS, FIRST_POINTS) == 0.0


def test_fit_recovers_each_market_pairs_planted_correlation():
    rng = np.random.default_rng(51)
    planted = [
        (FIRST_ASSISTS, FIRST_POINTS, 0.45),
        (FIRST_POINTS, BLUE_SHOTS, -0.15),
        (FIRST_ASSISTS, BLUE_SHOTS, 0.2),
    ]

    table = pair_table.fit(_counted(*(_settled(rng, 20_000, rho, a, b) for a, b, rho in planted)))

    for a, b, rho in planted:
        assert pair_correlation.correlation(table, "team", a, b, {}) == pytest.approx(rho, abs=0.03)


def test_a_share_slope_recovers_the_slope_its_pairs_were_drawn_at():
    """One slope a role cell the league's role shares name, read from side b's share."""
    pairs = _with_shares(np.random.default_rng(56), 20_000)
    table = pair_table.fit(_counted(pairs))

    slopes = pair_table.fit_share_slopes(table, pairs, "NFL")

    cell = "team|QB|passing yards|WR|receiving yards"
    assert slopes.keys() == {cell}
    assert slopes[cell]["share"] == "target share"
    assert slopes[cell]["center"] == pytest.approx(pairs["share_b"].mean())
    table["slopes"] = slopes

    def with_share(share: float) -> float:
        receiver = Leg("WR", "receiving yards", {"target share": share})
        return pair_correlation.correlation(table, "team", receiver, QB_YARDS, {})

    # What the pairs were drawn at, a tenth of a share either side of the middle.
    assert with_share(0.10) == pytest.approx(_rho(-0.1), abs=0.08)
    assert with_share(0.30) == pytest.approx(_rho(0.7), abs=0.08)


def test_a_linked_pair_moves_off_its_table_constant_by_its_slope_on_the_link():
    """Whichever order the legs come in; a pair with no link going into the game reads the
    table alone."""
    table = {
        "pairs": {"team|goals|points": 0.1},
        "cells": {},
        "slopes": {"team|goals|points": {"center": 0.1, "slope": 0.5}},
    }

    for one, other in ((MATTHEWS_GOALS, NYLANDER_POINTS), (NYLANDER_POINTS, MATTHEWS_GOALS)):
        found = pair_correlation.correlation(table, "team", one, other, LINEMATES)
        assert found == pytest.approx(_rho(0.1 + 0.5 * (0.3 - 0.1)))
    alone = pair_correlation.correlation(table, "team", MATTHEWS_GOALS, NYLANDER_POINTS, {})
    assert alone == pytest.approx(_rho(0.1))


def test_pair_joint_matches_the_closed_form_at_even_chances() -> None:
    """At two even chances the orthant is 1/4 + asin(rho) / 2 pi, exactly."""
    rho = np.array([[0.0, 0.4], [-0.6, 0.9]])

    joint = pair_joint(np.array([0.5, 0.5]), rho)

    assert joint == pytest.approx(0.25 + np.arcsin(rho) / (2 * np.pi), abs=1e-6)


DATES = [f"2026-09-{day:02d}" for day in (6, 13, 20, 27)] + ["2026-10-04"]


def _props(rows: list[tuple]) -> pd.DataFrame:
    """Props of (game, team, player, role, market, p, over, target share)."""
    columns = ["game", "team", "player", "role", "market", "p", "over", "target share"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def one_game() -> pd.DataFrame:
    """A game's props, the catchers listed before their quarterback, beside another game's."""
    return _props(
        [
            ("g1", "SEA", "Wide One", "WR", "receiving yards", 0.4, False, 0.30),
            ("g1", "SEA", "Wide One", "WR", "receptions", 0.6, True, 0.30),
            ("g1", "SEA", "Wide Two", "WR", "receiving yards", 0.5, True, 0.10),
            ("g1", "LV", "Wide Opp", "WR", "receiving yards", 0.45, False, 0.20),
            ("g1", "SEA", "Arm One", "QB", "passing yards", 0.5, True, np.nan),
            ("g2", "DAL", "Arm Two", "QB", "passing yards", 0.5, True, np.nan),
        ]
    )


def test_every_two_props_of_a_game_pair_once_and_no_pair_crosses_games(one_game):
    pairs = pair_fit.settled_pairs(one_game, "NFL")

    # Five props in the first game make ten pairs; the second game's lone prop makes none.
    assert len(pairs) == 10
    assert not pairs.duplicated().any()


def _league_files(
    monkeypatch, log: pd.DataFrame, matrices: dict[str, pd.DataFrame], league: str = "NFL"
) -> None:
    """Stand a gamelog and each market's matrix in for the league's files, with no floor."""
    by_file = {
        f"{market_file_slug(league, market)}.parquet": matrix for market, matrix in matrices.items()
    }
    monkeypatch.setattr(pair_fit, "ALL_MARKETS", {league: list(matrices)})
    monkeypatch.setattr(pair_fit, "_MIN_MARKET_PROPS", 1)
    monkeypatch.setattr(pair_fit, "read_gamelog", lambda _league: {"gamelog": log})
    monkeypatch.setattr(pd, "read_parquet", lambda path, columns: by_file[path.name][columns])


def _receiver_log() -> pd.DataFrame:
    """Five games of one receiver, latest first."""
    return pd.DataFrame(
        {
            "player display name": "Wide One",
            "gameday": DATES[::-1],
            "game id": [f"g{week}" for week in (5, 4, 3, 2, 1)],
            "team": "SEA",
            "target share": [0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )


@pytest.fixture
def one_receiver(monkeypatch):
    """Five games of one receiver, and his receiving-yards matrix over the same dates."""
    matrix = pd.DataFrame(
        {
            "Date": pd.to_datetime([*DATES, DATES[4]]),
            "Player": ["Wide One"] * 5 + ["No Game"],
            "Line": [50.5, 50.5, 50.5, 60.0, 50.5, 50.5],
            "Odds": 0.5,
            "Result": [70.0, 30.0, 80.0, 60.0, 90.0, 90.0],
            "QuoteAuthenticity": [
                "authentic",
                "pickem",
                "synthetic",
                "authentic",
                "authentic",
                "authentic",
            ],
            "Player position": 2.0,
        }
    )
    _league_files(monkeypatch, _receiver_log(), {"receiving yards": matrix})


def test_a_prop_is_kept_when_its_line_was_posted_and_it_settled_off_the_line(one_receiver):
    props = pair_fit.settled_props(StatsNFL())

    # The third game's line is a stand-in, the fourth pushed, and one player has no game.
    assert props["date"].tolist() == [DATES[0], DATES[1], DATES[4]]
    assert props["player"].eq("Wide One").all()
    assert props["over"].tolist() == [True, False, True]
    assert props["game"].tolist() == ["g1", "g2", "g5"]
    assert props[["position", "role", "market", "team"]].iloc[0].tolist() == [
        "WR",
        "WR",
        "receiving yards",
        "SEA",
    ]


def test_a_gamelog_that_dates_its_games_with_a_time_still_finds_their_props(monkeypatch):
    # The NBA's gamelog writes a game's date as 2026-09-06T00:00:00.
    log = _receiver_log().assign(gameday=lambda frame: frame["gameday"] + "T00:00:00")
    matrix = _receiver_matrix([70.0, 30.0], ["authentic", "pickem"])
    _league_files(monkeypatch, log, {"receiving yards": matrix})

    props = pair_fit.settled_props(StatsNFL())

    assert props["date"].tolist() == DATES[:2]
    assert props["game"].tolist() == ["g1", "g2"]


def test_an_mlb_props_role_is_its_players_place_in_that_games_lineup(monkeypatch):
    keys = StatsMLB().log_strings
    players = ["Ace Arm", "Lead Off", "Clean Up", "Bench Bat", "Two Games", "Two Games"]
    log = pd.DataFrame(
        {
            keys["player"]: players,
            keys["date"]: DATES[0],
            # One game but the doubleheader's second.
            keys["game"]: ["g1"] * 5 + ["g2"],
            keys["team"]: "SEA",
            "battingOrder": [0, 1, 4, 9, 2, 2],
            "starting batter": [False, True, True, False, True, True],
            "starting pitcher": [True, False, False, False, False, False],
        }
    )

    def matrix(names: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Date": pd.Timestamp(DATES[0]),
                "Player": names,
                "Line": 0.5,
                "Odds": 0.5,
                "Result": 1.0,
                "QuoteAuthenticity": "authentic",
                # MLB's matrices number no position.
                "Player position": 0.0,
            }
        )

    matrices = {
        "hits": matrix(["Lead Off", "Clean Up", "Bench Bat", "Two Games"]),
        "pitcher strikeouts": matrix(["Ace Arm", "Lead Off"]),
    }
    _league_files(monkeypatch, log, matrices, league="MLB")

    props = pair_fit.settled_props(StatsMLB()).set_index(["player", "market"])

    # A bench bat, a batter's pitcher prop and a doubleheader's props leave.
    assert props["role"].to_dict() == {
        ("Lead Off", "hits"): "B1",
        ("Clean Up", "hits"): "B4",
        ("Ace Arm", "pitcher strikeouts"): "P",
    }


def _receiver_matrix(results: list[float], authenticity: list[str]) -> pd.DataFrame:
    """The receiver's props over his first games, one a game, at one line and one price."""
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(DATES[: len(results)]),
            "Player": "Wide One",
            "Line": 50.5,
            "Odds": 0.5,
            "Result": results,
            "QuoteAuthenticity": authenticity,
            "Player position": 2.0,
        }
    )


@pytest.fixture
def thirty_receivers(monkeypatch) -> list[str]:
    """One game of thirty receivers at thirty prices: the three cheapest stay under, the
    three dearest go over and the rest alternate."""
    players = [f"Wide {number:02d}" for number in range(30)]
    log = pd.DataFrame(
        {
            "player display name": players,
            "gameday": DATES[0],
            "game id": "g1",
            "team": "SEA",
            "target share": 0.1,
        }
    )
    matrix = pd.DataFrame(
        {
            "Date": pd.Timestamp(DATES[0]),
            "Player": players,
            "Line": 50.5,
            "Odds": np.linspace(0.35, 0.64, 30),
            "Result": [10.0] * 3 + [10.0, 90.0] * 12 + [90.0] * 3,
            "QuoteAuthenticity": "authentic",
            "Player position": 2.0,
        }
    )
    _league_files(monkeypatch, log, {"receiving yards": matrix})
    return players


def test_the_refit_writes_the_leagues_table_where_the_model_reads_it(
    thirty_receivers, tmp_path, monkeypatch
):
    monkeypatch.setattr(pair_fit, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_correlation, "LEAGUES_DIR", tmp_path)
    # Uncached, so the scratch table does not outlive the test.
    monkeypatch.setattr(pair_correlation, "tables", pair_correlation.tables.__wrapped__)
    # The game-line fit reads the host's history file, which a dev box has and CI does not.
    monkeypatch.setattr(pair_fit, "read_history", pd.DataFrame)

    pair_fit.refit(StatsNFL())

    written = json.loads((tmp_path / "nfl" / "corr_pairs.json").read_text())
    assert written["fitted"] == {"from": DATES[0], "through": DATES[0], "pairs": 435}
    table = written["table"]
    constant = table["pairs"]["team|receiving yards|receiving yards"]
    assert constant == round(constant, 4)
    assert pair_correlation.tables()["NFL"] == table


def test_the_nfls_table_on_market_pairs_is_refit_with_a_slope_on_each_shared_role_cell(
    tmp_path, monkeypatch
):
    """Forty games of a quarterback and his receiver, the receiver's share climbing game on
    game."""
    props = _forty_games(
        [("SEA", "Sam Darnold", "passing yards"), ("SEA", "Jaxon Smith-Njigba", "receiving yards")],
        "QB",
    )
    receiver = props["player"] == "Jaxon Smith-Njigba"
    props.loc[receiver, "role"] = "WR"
    props["target share"] = np.where(receiver, np.repeat(np.linspace(0.1, 0.4, 40), 2), np.nan)
    monkeypatch.setattr(pair_fit, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_fit, "settled_props", lambda _stat_data: props)
    monkeypatch.setattr(pair_table, "MIN_SLOPE_PAIRS", 30)

    pair_fit.refit(StatsNFL())

    table = json.loads((tmp_path / "nfl" / "corr_pairs.json").read_text())["table"]
    cell = "team|QB|passing yards|WR|receiving yards"
    assert table["slopes"].keys() == {cell}
    assert table["slopes"][cell]["share"] == "target share"
    assert table["slopes"][cell]["center"] == pytest.approx(0.25)


@pytest.fixture
def replayed_nights(tmp_path, monkeypatch) -> pd.DataFrame:
    """Thirty nights of one game, each player's yards settled beside his teammates'.

    Six receivers of a team go over or under together far more than chance, which the simulated
    games said before each night and the league's table, fitted through the tenth, does not.
    Returns the settled history.
    """
    nights = pd.date_range("2026-10-01", periods=30).strftime("%Y-%m-%d")
    players = [f"Wide {number}" for number in range(6)]
    rng = np.random.default_rng(8)
    both = 0.25 + np.arcsin(0.6) / (2 * np.pi)
    for night, day in enumerate(nights):
        file = tmp_path / "pairs" / "NFL" / day / f"g{night}.parquet"
        file.parent.mkdir(parents=True)
        pairs = [(a, b) for at, a in enumerate(players) for b in players[at + 1 :]]
        # The replay names a pair in its own order, not the table's.
        reads = pd.DataFrame(pairs, columns=["player_b", "player_a"])
        stats = {"market_a": "receiving yards", "market_b": "receiving yards"}
        chances = {"sim_a": 0.5, "sim_b": 0.5, "sim_both": both, "effective": 9_000.0}
        reads.assign(**stats, **chances, Date=day, game_id=f"g{night}").to_parquet(file)
    form = np.sqrt(0.6) * rng.normal(size=(30, 1)) + np.sqrt(0.4) * rng.normal(size=(30, 6))
    rows = pd.DataFrame(
        {
            "Date": np.repeat(nights, 6),
            "Player": players * 30,
            "Actual": np.where(form > 0, 80.0, 20.0).ravel(),
        }
    )
    log = pd.DataFrame(
        {
            "player display name": rows["Player"],
            "gameday": rows["Date"],
            "game id": np.repeat([f"g{night}" for night in range(30)], 6),
            "team": "SEA",
            "target share": 0.1,
        }
    )
    monkeypatch.setattr(pair_fit, "read_gamelog", lambda _league: {"gamelog": log})
    monkeypatch.setattr(pair_fit, "_MIN_MARKET_PROPS", 50)
    monkeypatch.setattr(monitor, "SIM_REPLAY_DIR", tmp_path)
    for module in (pair_mix, pair_correlation):
        monkeypatch.setattr(module, "PAIR_MIX_PATH", tmp_path / "pair_mix.parquet")
    table = {"pairs": {"team|receiving yards|receiving yards": 0.05}, "cells": {}}
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NFL": table})
    monkeypatch.setattr(pair_correlation, "fitted_through", lambda _league: nights[9])
    pair_correlation.mixes.cache_clear()
    yield rows.assign(
        League="NFL",
        Team="SEA",
        Market="receiving yards",
        Line=50.5,
        Bet="Over",
        **{"Market Level": "player", "Alt Line": False, "Book Prob": 0.5, "Player position": 2.0},
        **{"Scored At": pd.Timestamp("2026-10-01")},
    )
    pair_correlation.mixes.cache_clear()


def test_the_mix_learns_nightly_which_estimate_the_finished_games_bore_out(replayed_nights):
    before = replayed_nights["Date"] <= "2026-10-15"
    stats = {"NFL": StatsNFL()}
    assert pair_correlation.mixes() == {}

    pair_mix.keep_evidence(stats, replayed_nights[before])
    early = pair_correlation.mixes()["NFL"]["team"]
    pair_mix.keep_evidence(stats, replayed_nights)
    pair_mix.keep_evidence(stats, replayed_nights)

    # A game the table was fitted on says nothing, and a judged game is judged once.
    kept = pd.read_parquet(pair_mix.PAIR_MIX_PATH)
    assert sorted(kept["game_id"], key=lambda game: int(game[1:])) == [
        f"g{night}" for night in range(10, 30)
    ]
    assert kept["pairs"].eq(15).all()
    late = pair_correlation.mixes()["NFL"]["team"]
    # Equal parts to begin with, and each night's games pull toward the simulation.
    assert pair_correlation.MIX_START < early["simulation"] < late["simulation"] < 1.1

    # Games that count against the table hold it at zero, and the simulation is then fitted alone:
    # its weight is .75 on these sums, drawn halfway to the start by as many dates.
    against = {"score_table": -2.0, "score_simulation": 0.0}
    info = {"info_table": 1.0, "info_cross": 0.5, "info_simulation": 1.0}
    kept.assign(**against, **info).to_parquet(pair_mix.PAIR_MIX_PATH)
    pair_correlation.mixes.cache_clear()
    assert pair_correlation.mixes()["NFL"]["team"] == pytest.approx(
        {"table": 0.25, "simulation": 0.625}
    )


SERVED_CELL = {"dist": "DPO", "shipped": "devel", "target_normalization": TARGET_NORM_NONE}


def _meditate_one_cell_league(monkeypatch, tmp_path) -> MagicMock:
    """Meditate with every collaborator stubbed, the NFL cut to one cell and alone on the pair
    model; the refit's stub."""
    _scaffold_meditate(
        monkeypatch, tmp_path, configured_target=TARGET_NORM_NONE, cell_meta=SERVED_CELL
    )
    monkeypatch.setattr(training_cli, "ALL_MARKETS", {"NFL": ["passing tds"]})
    # The real list reads the committed table from the package's data, which the scaffold
    # moves, and adds whatever weekly tables a checkout holds.
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NFL": {"cells": {}}})
    refit = MagicMock()
    monkeypatch.setattr(training_cli.pair_fit, "refit", refit)
    return refit


def test_meditate_refits_pair_tables_once_every_league_has_trained(monkeypatch, tmp_path):
    """A refit that fails then costs no later league its models."""
    refit = _meditate_one_cell_league(monkeypatch, tmp_path)
    monkeypatch.setattr(training_cli.game_line_model, "refit", MagicMock())
    cells = {"NFL": "passing tds", "NBA": "PTS"}
    monkeypatch.setattr(training_cli, "ALL_MARKETS", {lg: [name] for lg, name in cells.items()})
    monkeypatch.setattr(training_cli, "StatsNBA", training_cli.StatsNFL)
    monkeypatch.setattr(training_cli.odds_budget, "league_is_live", lambda lg, _start: lg in cells)
    monkeypatch.setattr(
        training_cli,
        "load_ship_config",
        lambda *, branch: {lg: {name: TARGET_NORM_NONE} for lg, name in cells.items()},
    )
    monkeypatch.setattr(
        training_cli,
        "load_stat_meta",
        lambda _path: {lg: {name: SERVED_CELL} for lg, name in cells.items()},
    )
    steps = MagicMock()
    steps.attach_mock(training_cli.train_market, "train")
    steps.attach_mock(refit, "refit")

    result = CliRunner().invoke(training_cli.meditate, [])

    assert result.exit_code == 0, result.output
    assert [(step[0], step[1][0]) for step in steps.mock_calls] == [
        ("train", "NFL"),
        ("train", "NBA"),
        ("refit", training_cli.StatsNFL()),
    ]


def _game(rows: list[tuple], role: str) -> pd.DataFrame:
    """One game's settled props of (team, player, market, p, over), every player in ``role``,
    on ``DATES[1]``."""
    return pd.DataFrame(rows, columns=["team", "player", "market", "p", "over"]).assign(
        game="g1", role=role, date=DATES[1]
    )


def _forty_games(rows: list[tuple[str, str, str]], role: str) -> pd.DataFrame:
    """Forty days of one game holding a prop of each (team, player, market), settled at random."""
    over = np.random.default_rng(57).random((40, len(rows))) < 0.5
    days = pd.date_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
    return pd.concat(
        [
            _game(
                [(*row, 0.5, won) for row, won in zip(rows, over[day], strict=True)], role
            ).assign(date=date, game=f"g{day}")
            for day, date in enumerate(days)
        ],
        ignore_index=True,
    )


_DAY = "2026-01-15"


_NHL_URL = "https://api-web.nhle.com/v1/gamecenter/{}/play-by-play"


_NYK, _OKC, _DEN, _CHA = 1610612752, 1610612760, 1610612743, 1610612766


_BRUNSON, _TOWNS, _HART, _HARTENSTEIN = 1628973, 1626157, 1628404, 1628392


_JOKIC, _PORTER, _MURRAY, _CANCAR = 203999, 1629008, 1627750, 1628427


_SGA, _JALEN, _JAYLIN, _GRANT, _BALL = 1628983, 1631114, 1631119, 1629684, 1630163


# The gamelog's spelling: no generational suffix, and an older row's accent.
_NBA_NAMES = {
    _BRUNSON: "Jalen Brunson",
    _TOWNS: "Karl-Anthony Towns",
    _HART: "Josh Hart",
    _HARTENSTEIN: "Isaiah Hartenstein",
    _JOKIC: "Nikola Jokic",
    _PORTER: "Michael Porter",
    _MURRAY: "Jamal Murray",
    _CANCAR: "Vlatko Čančar",
    _SGA: "Shai Gilgeous-Alexander",
    _JALEN: "Jalen Williams",
    _JAYLIN: "Jaylin Williams",
    _GRANT: "Grant Williams",
    _BALL: "LaMelo Ball",
}


_TOR, _BOS = 10, 6


_MATTHEWS, _NYLANDER, _RIELLY, _MARNER = 8479318, 8477939, 8476853, 8478483


# A preseason game the day before the first date, the opener on it, then a game a day.
_NHL_DAYS = {
    2025010080: "2025-09-30",
    2025020001: "2025-10-01",
    2025020601: "2026-01-10",
    2025020602: "2026-01-11",
    2025020603: "2026-01-12",
    2025020604: "2026-01-13",
    2025020605: "2026-01-14",
    2025020606: "2026-01-15",
}


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> SimpleNamespace:
    """A clock that moves only by what the module sleeps; nothing here sleeps for real."""
    clock = SimpleNamespace(now=0.0, slept=[])

    def sleep(seconds):
        clock.slept.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(pair_links, "monotonic", lambda: clock.now)
    monkeypatch.setattr(pair_links, "sleep", sleep)
    return clock


@pytest.fixture(autouse=True)
def no_simulation_store(monkeypatch) -> None:
    """The simulation's play-by-play store asks for no game here; its share of the fetch is
    pinned in test_simulation_basketball and test_simulation_hockey."""
    monkeypatch.setattr(pair_links.play_store, "lacking", lambda league, games: set())


@pytest.fixture
def writes(tmp_path, monkeypatch) -> list:
    """The store lands under ``tmp_path``; each ``_atomic_write_parquet`` call lists its path."""
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    paths = []
    write = pair_links._atomic_write_parquet

    def recorded(frame, path):
        paths.append(path)
        write(frame, path)

    monkeypatch.setattr(pair_links, "_atomic_write_parquet", recorded)
    return paths


def test_the_nbas_linked_pairs_are_a_passers_assists_beside_a_teammates_scoring():
    """Read from the passer to the scorer. Two scorers, two passers and a rebounder are no
    linked pair, whatever their link; a passer and a scorer with none on record is dropped."""
    props = _game(
        [
            ("IND", "Tyrese Haliburton", "AST", 0.5, True),
            ("IND", "Pascal Siakam", "PTS", 0.45, True),
            ("IND", "Aaron Nesmith", "FG3M", 0.4, False),
            ("IND", "Andrew Nembhard", "AST", 0.55, False),
            ("IND", "Bennedict Mathurin", "PTS", 0.35, False),
            ("IND", "Myles Turner", "REB", 0.6, True),
        ],
        "",
    )
    feeds = pd.DataFrame(
        [
            ("Tyrese Haliburton", "Pascal Siakam", DATES[0], 1.2),
            ("Pascal Siakam", "Tyrese Haliburton", DATES[0], 0.3),
            ("Tyrese Haliburton", "Aaron Nesmith", DATES[0], 0.8),
            ("Tyrese Haliburton", "Andrew Nembhard", DATES[0], 0.6),
            ("Tyrese Haliburton", "Myles Turner", DATES[0], 0.9),
            ("Pascal Siakam", "Bennedict Mathurin", DATES[0], 0.5),
        ],
        columns=["one", "two", "date", "link"],
    )

    linked = pair_fit.linked_pairs(props, "NBA", feeds)

    landed = sorted(
        zip(linked["player_a"], linked["market_a"], linked["player_b"], linked["link"], strict=True)
    )
    assert landed == [
        ("Tyrese Haliburton", "AST", "Aaron Nesmith", 0.8),
        ("Tyrese Haliburton", "AST", "Pascal Siakam", 1.2),
    ]


def _action(team: int, person: int, action_type: str, description: str) -> dict:
    """A ``PlayByPlayV3`` action, trimmed to the keys the parse reads."""
    return {
        "teamId": team,
        "personId": person,
        "actionType": action_type,
        "description": description,
    }


def _make(team: int, scorer: int, description: str) -> dict:
    return _action(team, scorer, "Made Shot", description)


def _nba_game(game_id: str, *actions: dict) -> dict:
    """``PlayByPlayV3(...).get_dict()`` for one game."""
    return {"meta": {"version": 1}, "game": {"gameId": game_id, "actions": list(actions)}}


def _goal(team: int, situation: str, *earners: int, period: str = "REG") -> dict:
    """An api-web goal, trimmed to the keys the parse reads: its scorer, then any assisters."""
    keys = ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId")
    return {
        "typeDescKey": "goal",
        "periodDescriptor": {"number": 2, "periodType": period},
        "situationCode": situation,
        "details": {"eventOwnerTeamId": team, **dict(zip(keys, earners, strict=False))},
    }


def _nhl_game(game_id: int, *plays: dict) -> dict:
    """api-web's ``gamecenter/{game}/play-by-play``: Toronto at home to Boston."""
    return {"id": game_id, "homeTeam": {"id": _TOR}, "awayTeam": {"id": _BOS}, "plays": list(plays)}


def _links(frame: pd.DataFrame) -> dict[tuple[str, str], float]:
    """The rows' links by ``(one, two)``."""
    return dict(zip(zip(frame["one"], frame["two"], strict=True), frame["links"], strict=True))


def test_nba_passer_resolves_with_an_accent_or_a_suffix_in_one_source_only():
    """The feed writes "Jokić" and "Porter Jr." where the gamelog writes "Nikola Jokic" and
    "Michael Porter"; an older gamelog row keeps the accent of "Vlatko Čančar"."""
    payload = _nba_game(
        "0022500602",
        _make(_DEN, _MURRAY, "Murray 26' 3PT Pullup Jump Shot (3 PTS) (Jokić 1 AST)"),
        _make(_DEN, _JOKIC, "Jokić 2' Hook Shot (2 PTS) (Porter Jr. 1 AST)"),
        _action(_DEN, _CANCAR, "Rebound", "Cancar REBOUND (Off:0 Def:1)"),
        _make(_DEN, _PORTER, "Porter Jr. 24' 3PT Jump Shot (3 PTS) (Cancar 1 AST)"),
    )

    links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {
        (str(_JOKIC), str(_MURRAY)): 1.0,
        (str(_PORTER), str(_JOKIC)): 1.0,
        (str(_CANCAR), str(_PORTER)): 1.0,
    }


def _loaded(cls: type, gamelog: pd.DataFrame) -> dict:
    """Reflect's stats for one league: its ``Stats`` with ``gamelog`` loaded, by league."""
    stats = cls()
    stats.gamelog = gamelog
    return {stats.league: stats}


_NBA_LOG_COLUMNS = ["GAME_ID", "GAME_DATE", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION"]


def _nba_log(*games: tuple[str, str]) -> pd.DataFrame:
    """The NBA gamelog as stored: Brunson and Towns, for New York, in each ``(game, date)``."""
    return pd.DataFrame(
        [
            (game, f"{day}T00:00:00", player, _NBA_NAMES[player], "NYK")
            for game, day in games
            for player in (_BRUNSON, _TOWNS)
        ],
        columns=_NBA_LOG_COLUMNS,
    )


def _nhl_log(*games: int) -> pd.DataFrame:
    """The NHL gamelog as stored: Matthews and Nylander, for Toronto, in each game, on its
    ``_NHL_DAYS`` date."""
    return pd.DataFrame(
        [
            (game, _NHL_DAYS[game], str(player), name, "TOR")
            for game in games
            for player, name in ((_MATTHEWS, "Auston Matthews"), (_NYLANDER, "William Nylander"))
        ],
        columns=["gameId", "gameDate", "playerId", "playerName", "team"],
    )


def _nba_site(monkeypatch, answers: dict[str, dict | None]) -> list[str]:
    """Stand stats.nba.com in: each game's payload, ``None`` where ``fetch`` gives up."""
    asked = []

    def fetch(endpoint_cls, **params):
        assert endpoint_cls is playbyplayv3.PlayByPlayV3
        asked.append(params["game_id"])
        payload = answers[params["game_id"]]
        if payload is None:
            raise nba_client.NBAStatsError("PlayByPlayV3 failed after 5 attempts")
        return SimpleNamespace(get_dict=lambda: payload)

    monkeypatch.setattr(nba_client, "fetch", fetch)
    return asked


def _nhl_site(monkeypatch, answers: dict[int, dict]) -> list[tuple[str, int]]:
    """Stand api-web in: each game's payload, ``{}`` where the request fails."""
    calls = []

    def get(url, max_attempts):
        calls.append((url, max_attempts))
        return answers[int(url.split("/")[-2])]

    monkeypatch.setattr(pair_links, "scraper", SimpleNamespace(get=get))
    return calls


def _one_goal(game_id: int) -> dict:
    return _nhl_game(game_id, _goal(_TOR, "1551", _MATTHEWS, _NYLANDER))


def _one_assist(game_id: str) -> dict:
    return _nba_game(
        game_id,
        _action(_NYK, _BRUNSON, "Rebound", "Brunson REBOUND (Off:0 Def:1)"),
        _make(_NYK, _TOWNS, "Towns 1' Dunk Shot (2 PTS) (Brunson 1 AST)"),
    )


def _stored(tmp_path, league: str) -> pd.DataFrame:
    return pd.read_parquet(tmp_path / league / "pair_links.parquet")


def _store(tmp_path, league: str, *games: pd.DataFrame) -> None:
    """The league's store under ``tmp_path``: each game's rows as ``update`` stores them."""
    path = tmp_path / league / "pair_links.parquet"
    path.parent.mkdir()
    pd.concat(games, ignore_index=True).to_parquet(path)


def _passes(game_id: str, day: str, count: int) -> pd.DataFrame:
    """A stored NBA game in which Brunson found Towns ``count`` times, and no one else scored
    off a pass."""
    return pair_links._store_rows(game_id, day, [(str(_BRUNSON), str(_TOWNS))] * count)


def _read(links: pd.DataFrame, one: str, two: str) -> dict[str, float]:
    """``trailing``'s link from ``one`` to ``two``, by date."""
    rows = links[(links["one"] == one) & (links["two"] == two)]
    return dict(zip(rows["date"], rows["link"], strict=True))


@pytest.mark.parametrize("skip_update", [False, True])
def test_reflect_collects_the_links_last_unless_it_skips_updates(monkeypatch, skip_update):
    """Reflect hands the stats it loaded to ``update`` after every table it writes, so a
    failed fetch costs the night none of them; ``--skip-update`` makes no request."""
    steps = []
    answers = {
        "_load_league_stats": {"NHL": "the league's stats"},
        "_grade_history": ("history", 0),
        "_close_history": "history",
        "_compute_live_metrics": [],
        "fold_overlay": {"pairs": 0, "rakes": 0},
    }
    for step in (
        *answers,
        "_resolve_parlays",
        "_resolve_user_slips",
        "_resolve_ledger",
        "_write_resolve_meta",
        "_atomic_write_parquet",
        "_warn_calibration_divergence",
        "_precompute_realized_by_side",
        "_precompute_live_gap",
        "write_entry_results",
        "_precompute_profit_sim",
        "_precompute_calibration",
        "_precompute_play_record",
        "_precompute_live_fit",
        "_refit_book_consensus",
        "_precompute_game_app_replay",
    ):
        monkeypatch.setattr(
            nightly, step, lambda *args, step=step: steps.append(step) or answers.get(step)
        )
    monkeypatch.setattr(pair_links, "update", lambda stats: steps.append(("links", stats)))
    # The simulation's steps around it are pinned in test_simulation_jobs.
    monkeypatch.setattr(nightly, "Archive", lambda: None)
    monkeypatch.setattr(nightly.simulation, "update", lambda stats: None)
    monkeypatch.setattr(nightly.simulation, "refit_due", lambda stats, now: None)
    monkeypatch.setattr(nightly.simulation, "prewarm", lambda stats, archive, now: None)
    monkeypatch.setattr(
        nightly.monitor, "replay_finished", lambda stats, history, archive, now: None
    )
    monkeypatch.setattr(nightly.health, "check", lambda stats, now: "Simulation health: NFL ok")
    monkeypatch.setattr(nightly, "_precompute_pillar_scores", lambda recent: None)
    monkeypatch.setattr(nightly, "run_upkeep", lambda stages, today: None)

    nightly.run.callback(league=None, skip_update=skip_update, history_only=False, log_level="INFO")

    links = [] if skip_update else [("links", {"NHL": "the league's stats"})]
    assert steps[steps.index("_refit_book_consensus") + 1 :] == links


def test_update_fetches_only_the_games_the_store_lacks_newest_first(
    tmp_path, writes, clock, monkeypatch
):
    """The gamelog holds a row a player; each game is asked for once, with one attempt, the
    gap slept before each request."""
    games = (2025020601, 2025020602, 2025020603)
    calls = _nhl_site(monkeypatch, {game: _one_goal(game) for game in games})
    assert pair_links.update(_loaded(StatsNHL, _nhl_log(2025020602))) == 1

    assert pair_links.update(_loaded(StatsNHL, _nhl_log(*games))) == 2

    assert calls == [(_NHL_URL.format(game), 1) for game in (2025020602, 2025020603, 2025020601)]
    assert clock.slept == [pair_links._NHL_REQUEST_GAP_S] * 3
    stored = _stored(tmp_path, "nhl")
    assert sorted(zip(stored["game_id"], stored["date"], strict=True)) == [
        (str(game), _NHL_DAYS[game]) for game in games
    ]
    assert writes == [tmp_path / "nhl" / "pair_links.parquet"] * 2


def test_a_failed_fetch_is_not_stored_and_is_tried_again_next_run(
    tmp_path, writes, monkeypatch, caplog
):
    """The newer game's fetch gives up once; the older game is stored on the same run."""
    answers = {"0022500601": _one_assist("0022500601"), "0022500602": None}
    asked = _nba_site(monkeypatch, answers)
    stats = _loaded(StatsNBA, _nba_log(("0022500601", "2026-01-14"), ("0022500602", "2026-01-15")))

    with caplog.at_level(logging.WARNING, logger="log"):
        assert pair_links.update(stats) == 1
    assert "0022500602" in caplog.text
    assert set(_stored(tmp_path, "nba")["game_id"]) == {"0022500601"}

    answers["0022500602"] = _nba_game(
        "0022500602",
        _action(_NYK, _TOWNS, "Rebound", "Towns REBOUND (Off:0 Def:1)"),
        _make(_NYK, _BRUNSON, "Brunson 18' Pullup Jump Shot (2 PTS) (Towns 1 AST)"),
    )
    assert pair_links.update(stats) == 1

    assert asked == ["0022500602", "0022500601", "0022500602"]
    assert _links(_stored(tmp_path, "nba")) == {
        (str(_BRUNSON), str(_TOWNS)): 1.0,
        (str(_TOWNS), str(_BRUNSON)): 1.0,
    }


def test_a_link_is_the_passes_a_game_over_the_pairs_last_fifteen_games_together(tmp_path, writes):
    """Brunson finds Towns 0, 1, 2, 3, 0, 1, ... times over twenty straight games: the link
    is read from the fifth on, over the last fifteen through each, and Towns finds him none."""
    games = [(f"00225007{index:02d}", f"2026-01-{index + 1:02d}") for index in range(20)]
    passes = [index % 4 for index in range(20)]
    _store(
        tmp_path,
        "nba",
        *(_passes(game, day, count) for (game, day), count in zip(games, passes, strict=True)),
    )

    links = pair_links.trailing("NBA", _nba_log(*games), StatsNBA().log_strings)

    days = [day for _, day in games]
    expected = {days[last]: np.mean(passes[max(0, last - 14) : last + 1]) for last in range(4, 20)}
    assert _read(links, "Jalen Brunson", "Karl-Anthony Towns") == pytest.approx(expected)
    assert _read(links, "Karl-Anthony Towns", "Jalen Brunson") == dict.fromkeys(days[4:], 0.0)
    assert list(links.columns) == ["one", "two", "date", "link"]


_SCRIPT = """
from decimal import Decimal

import streamlit as st

from sportstradamus.dashboard.components.pair_note import render_pair_note
from sportstradamus.dashboard.slip_engine import SlipScore

score = SlipScore(
    ev=0.8,
    indep_p=0.2,
    joint_p=0.2,
    payout=3.0,
    model_ev=0.9,
    bet_size=3,
    play_type="Power",
    stake=Decimal("0"),
    payout_approximate=False,
    pair_mods=st.session_state["pair_mods"],
)
render_pair_note(score, st.session_state["legs"], "Underdog")
"""


def _leg(player: str, market: str) -> dict:
    return {"player": player, "market": market, "bet": "Over", "line": 20.5, "league": "NBA"}


_LEGS = [_leg("Jalen Brunson", "PTS"), _leg("Jalen Brunson", "AST"), _leg("Jayson Tatum", "REB")]


_BRUNSON_PTS, _BRUNSON_AST, _TATUM_REB = (leg_label(leg) for leg in _LEGS)


def _note(pair_mods: tuple) -> AppTest:
    at = AppTest.from_string(_SCRIPT, default_timeout=15)
    at.session_state["legs"] = _LEGS
    at.session_state["pair_mods"] = pair_mods
    at.run()
    assert not at.exception
    return at


def test_refused_pair_warning_names_both_legs():
    at = _note(((0, 2, 0.0),))
    assert [w.value for w in at.warning] == [
        f"Underdog won't pair {_BRUNSON_PTS} with {_TATUM_REB}. Remove one to lock it in."
    ]
