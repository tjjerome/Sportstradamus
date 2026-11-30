"""The pair model's weekly refit: a league's settled real-line props, and the pairs they make.

A hand-made gamelog and each market's matrix; no league file is read.
"""

import json
from unittest.mock import MagicMock, call

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.helpers.io import market_file_slug
from sportstradamus.prediction import pair_correlation
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, pair_links
from sportstradamus.training import cli as training_cli
from sportstradamus.training import pair_fit
from sportstradamus.training.ship_config import TARGET_NORM_NONE
from tests.golden.test_training_cli_normalization import _scaffold_meditate

DATES = [f"2026-09-{day:02d}" for day in (6, 13, 20, 27)] + ["2026-10-04"]
# All a pair's outcome chance depends on: what the fit counts pairs by.
SUPPORT = ["scope", "role_a", "market_a", "role_b", "market_b", "p_a", "p_b", "over_a", "over_b"]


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


def _pair(pairs: pd.DataFrame, market_a: str, p_b: float) -> pd.Series:
    """The one pair whose side a is ``market_a`` and whose side b carries the chance ``p_b``."""
    rows = pairs[(pairs["market_a"] == market_a) & (pairs["p_b"] == p_b)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_every_two_props_of_a_game_pair_once_and_no_pair_crosses_games(one_game):
    pairs = pair_fit.settled_pairs(one_game, "NFL")

    # Five props in the first game make ten pairs; the second game's lone prop makes none.
    assert len(pairs) == 10
    assert not pairs.duplicated().any()


def test_side_a_is_the_smaller_role_and_market_whatever_order_the_props_arrive_in(one_game):
    pairs = pair_fit.settled_pairs(one_game, "NFL")

    keys_a = list(zip(pairs["role_a"], pairs["market_a"], strict=True))
    keys_b = list(zip(pairs["role_b"], pairs["market_b"], strict=True))
    assert all(key_a <= key_b for key_a, key_b in zip(keys_a, keys_b, strict=True))
    throw = _pair(pairs, "passing yards", 0.4)
    assert (throw["role_a"], throw["role_b"]) == ("QB", "WR")
    assert (throw["p_a"], throw["over_a"], throw["over_b"]) == (0.5, True, False)


def test_a_pair_is_scoped_by_whose_props_they_are(one_game):
    pairs = pair_fit.settled_pairs(one_game, "NFL")

    # One receiver's catches beside his own yards, his teammate's and the opposing receiver's.
    yards = pairs[(pairs["market_a"] == "receiving yards") & (pairs["market_b"] == "receptions")]
    assert yards.set_index("p_a")["scope"].to_dict() == {0.4: "player", 0.5: "team", 0.45: "opp"}
    assert _pair(pairs, "passing yards", 0.4)["scope"] == "team"
    assert _pair(pairs, "passing yards", 0.45)["scope"] == "opp"
    assert pairs["scope"].value_counts().to_dict() == {"team": 5, "opp": 4, "player": 1}


def test_the_role_share_is_the_catchers_and_only_where_the_model_names_one(one_game):
    pairs = pair_fit.settled_pairs(one_game, "NFL")

    throws = pairs[(pairs["role_a"] == "QB") & (pairs["scope"] == "team")]
    assert sorted(throws["share_b"]) == [0.10, 0.30, 0.30]
    # The opposing receiver has a share too; a passer's pair with him carries none.
    assert pairs.loc[~pairs.index.isin(throws.index), "share_b"].isna().all()


def test_pairs_counted_a_date_at_a_time_are_every_games_pairs_counted():
    first = [
        ("g1", "SEA", "Arm One", "QB", "passing yards", 0.5, True, np.nan),
        ("g1", "SEA", "Wide One", "WR", "receiving yards", 0.4, False, 0.30),
        ("g1", "LV", "Wide Opp", "WR", "receiving yards", 0.45, False, 0.20),
    ]
    # The same matchup a week on, the passer's receiver over this time, beside a third game's
    # lone prop.
    second = [
        ("g2", "SEA", "Arm One", "QB", "passing yards", 0.5, True, np.nan),
        ("g2", "SEA", "Wide One", "WR", "receiving yards", 0.4, True, 0.30),
        ("g2", "LV", "Wide Opp", "WR", "receiving yards", 0.45, False, 0.20),
        ("g3", "DAL", "Arm Two", "QB", "passing yards", 0.5, True, np.nan),
    ]
    props = pd.concat(
        [_props(first).assign(date=DATES[0]), _props(second).assign(date=DATES[1])],
        ignore_index=True,
    )

    counts = pair_fit.pair_counts(props, "NFL")

    every_pair = pair_fit.settled_pairs(props, "NFL")
    expected = every_pair.groupby(SUPPORT, as_index=False).size().rename(columns={"size": "n"})
    pd.testing.assert_frame_equal(counts, expected)
    # Three pairs a game; the passer beside the opposing receiver landed alike both weeks.
    assert sorted(counts["n"]) == [1, 1, 1, 1, 2]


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


def test_a_market_of_one_price_gives_every_prop_its_over_rate(one_receiver):
    props = pair_fit.settled_props(StatsNFL())

    # Three of the four settled posted props went over, the one without a game among them.
    assert props["p"].tolist() == [0.75] * 3


def test_a_role_share_is_the_players_mean_over_his_games_before_the_one_priced(one_receiver):
    props = pair_fit.settled_props(StatsNFL())

    # Blank until three earlier games; the fifth game reads the mean of the first four.
    assert props["target share"].isna().tolist() == [True, True, False]
    assert props["target share"].iloc[2] == pytest.approx(0.25)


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


def test_a_market_with_fewer_posted_settled_props_than_the_floor_is_left_out(monkeypatch):
    matrices = {
        "receiving yards": _receiver_matrix(
            [70.0, 30.0, 80.0], ["authentic", "pickem", "authentic"]
        ),
        # Four props, but one pushed and one was a stand-in: two count.
        "yards": _receiver_matrix(
            [70.0, 30.0, 50.5, 80.0], ["authentic", "pickem", "authentic", "synthetic"]
        ),
    }
    _league_files(monkeypatch, _receiver_log(), matrices)
    monkeypatch.setattr(pair_fit, "_MIN_MARKET_PROPS", 3)

    props = pair_fit.settled_props(StatsNFL())

    # Three is the floor, and a market at it is kept.
    assert props["market"].tolist() == ["receiving yards"] * 3


def test_an_nhl_props_role_is_cut_from_his_power_play_share_before_the_game(monkeypatch):
    keys = StatsNHL().log_strings
    players = ["Center One"] * 4 + ["Blue One"] * 4 + ["Wing New"] * 3
    dates = DATES[:4] * 2 + DATES[1:4]
    # Each skater's last game would move him to another unit: the prop is priced before it.
    log = pd.DataFrame(
        {
            keys["player"]: players,
            keys["date"]: dates,
            # One game a date.
            keys["game"]: dates,
            keys["team"]: "BOS",
            "powerPlayShare": [0.5, 0.5, 0.5, 0.0, 0.1, 0.1, 0.1, 0.9, 0.6, 0.6, 0.6],
        }
    )
    matrix = pd.DataFrame(
        {
            "Date": pd.Timestamp(DATES[3]),
            "Player": ["Center One", "Blue One", "Wing New"],
            "Line": 0.5,
            "Odds": 0.5,
            "Result": [1.0, 0.0, 1.0],
            "QuoteAuthenticity": "authentic",
            # A center, a defenseman and a winger, by place in the league's list.
            "Player position": [1.0, 3.0, 2.0],
        }
    )
    _league_files(monkeypatch, log, {"points": matrix}, league="NHL")

    props = pair_fit.settled_props(StatsNHL()).set_index("player")

    # A first-unit forward, a defenseman off the power play, and a winger two games in.
    assert props["role"].to_dict() == {"Center One": "F1", "Blue One": "D0", "Wing New": "F0"}
    assert props["position"].to_dict() == {"Center One": "C", "Blue One": "D", "Wing New": "W"}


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


def test_a_props_chance_is_the_over_rate_of_its_tenth_of_the_prices(thirty_receivers):
    props = pair_fit.settled_props(StatsNFL()).set_index("player")

    # A tenth where nobody or everybody went over stops short of 0 and of 1.
    assert props.loc[thirty_receivers[:3], "p"].tolist() == pytest.approx([0.02] * 3)
    assert props.loc[thirty_receivers[-3:], "p"].tolist() == pytest.approx([0.98] * 3)
    assert props.loc[thirty_receivers[3:-3], "p"].between(0.3, 0.7).all()


def test_the_refit_writes_the_leagues_table_where_the_model_reads_it(
    thirty_receivers, tmp_path, monkeypatch
):
    monkeypatch.setattr(pair_fit, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_correlation, "LEAGUES_DIR", tmp_path)
    # Uncached, so the scratch table does not outlive the test.
    monkeypatch.setattr(pair_correlation, "tables", pair_correlation.tables.__wrapped__)

    pair_fit.refit(StatsNFL())

    written = json.loads((tmp_path / "nfl" / "corr_pairs.json").read_text())
    assert written["fitted"] == {"from": DATES[0], "through": DATES[0], "pairs": 435}
    table = written["table"]
    # The NFL's committed table is in the kind-group form, and its refit keeps the form.
    assert set(table["cells"]) == {"team|WR|receiving yards|WR|receiving yards"}
    assert set(table["groups"]) == {"team|WR|WR|rec|rec"}
    assert table["slopes"] == {}
    constant = table["cells"]["team|WR|receiving yards|WR|receiving yards"]
    assert constant == round(constant, 4)
    assert pair_correlation.tables()["NFL"] == table


def test_a_league_whose_table_is_on_market_pairs_is_refit_on_them(
    thirty_receivers, tmp_path, monkeypatch
):
    monkeypatch.setattr(pair_fit, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NFL": {"pairs": {}, "cells": {}}})

    pair_fit.refit(StatsNFL())

    written = json.loads((tmp_path / "nfl" / "corr_pairs.json").read_text())
    assert written["fitted"] == {"from": DATES[0], "through": DATES[0], "pairs": 435}
    # Thirty teammates in one market make one market pair, and a cell alone in it is that pair.
    # No quarterback: no role cell the NFL's shares slope.
    assert written["table"].keys() == {"pairs", "cells", "slopes"}
    assert written["table"]["pairs"].keys() == {"team|receiving yards|receiving yards"}
    assert written["table"]["cells"] == {}
    assert written["table"]["slopes"] == {}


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
    monkeypatch.setattr(pair_correlation, "tables", lambda: {"NFL": {"pairs": {}, "cells": {}}})
    monkeypatch.setattr(pair_correlation, "MIN_SLOPE_PAIRS", 30)

    pair_fit.refit(StatsNFL())

    table = json.loads((tmp_path / "nfl" / "corr_pairs.json").read_text())["table"]
    cell = "team|QB|passing yards|WR|receiving yards"
    assert table["slopes"].keys() == {cell}
    assert table["slopes"][cell]["share"] == "target share"
    assert table["slopes"][cell]["center"] == pytest.approx(0.25)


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


@pytest.mark.parametrize(
    ("flags", "refits"),
    [
        ([], 1),
        (["--rebuild-correlations"], 1),
        # One market's pass refreshed one matrix; a sandbox run writes no production file.
        (["--market", "passing tds"], 0),
        (["--market", "passing tds", "--deterministic"], 0),
    ],
    ids=["whole-league", "rebuild-correlations", "one-market", "deterministic"],
)
def test_meditate_refits_a_leagues_pair_table_once_its_whole_pass_is_done(
    flags, refits, monkeypatch, tmp_path
):
    refit = _meditate_one_cell_league(monkeypatch, tmp_path)

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL", *flags])

    assert result.exit_code == 0, result.output
    assert [call.args for call in refit.call_args_list] == [(training_cli.StatsNFL(),)] * refits


def test_meditate_refits_pair_tables_once_every_league_has_trained(monkeypatch, tmp_path):
    """A refit that fails then costs no later league its models."""
    refit = _meditate_one_cell_league(monkeypatch, tmp_path)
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


def test_meditate_leaves_a_league_without_a_pair_model_alone(monkeypatch, tmp_path):
    refit = _meditate_one_cell_league(monkeypatch, tmp_path)
    monkeypatch.setattr(pair_correlation, "tables", dict)

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL"])

    assert result.exit_code == 0, result.output
    refit.assert_not_called()


@pytest.mark.parametrize(("flags", "updated"), [([], True), (["--deterministic"], False)])
def test_meditate_brings_the_link_store_up_to_date_once_its_gamelog_is(
    flags, updated, monkeypatch, tmp_path
):
    """Nothing else keeps the dev box's store, which the refit reads; the gamelog goes first,
    since its games are what the store fetches."""
    _meditate_one_cell_league(monkeypatch, tmp_path)
    stats = training_cli.StatsNFL()
    steps = MagicMock()
    steps.attach_mock(stats.update, "gamelog")
    steps.attach_mock(pair_links.update, "links")

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL", *flags])

    assert result.exit_code == 0, result.output
    assert steps.mock_calls == ([call.gamelog(), call.links({"NFL": stats})] if updated else [])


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


def _links(rows: list[tuple]) -> pd.DataFrame:
    """Teammates' links of (one, two, through their game on a date, link), in both orders as
    the store gives them."""
    both = [*rows, *((two, one, date, link) for one, two, date, link in rows)]
    return pd.DataFrame(both, columns=["one", "two", "date", "link"])


def test_a_linked_pair_is_two_teammates_legs_of_linked_markets_with_their_link_going_in():
    props = _game(
        [
            ("TOR", "Auston Matthews", "goals", 0.5, True),
            ("TOR", "Auston Matthews", "points", 0.55, True),
            ("TOR", "William Nylander", "points", 0.4, False),
            ("TOR", "John Tavares", "shots", 0.45, False),
            ("TOR", "Morgan Rielly", "points", 0.6, True),
            ("BOS", "David Pastrnak", "points", 0.35, True),
        ],
        "F1",
    )
    links = _links(
        [
            ("Auston Matthews", "William Nylander", DATES[0], 0.2),
            # Through the game being priced: not known going into it.
            ("Auston Matthews", "William Nylander", DATES[1], 0.9),
            ("Auston Matthews", "John Tavares", DATES[0], 0.4),
            ("Auston Matthews", "David Pastrnak", DATES[0], 0.5),
        ]
    )

    linked = pair_fit.linked_pairs(props, "NHL", links)

    # Matthews' goals and his points, each beside Nylander's points. Rielly has no link,
    # Tavares' shots are no linked market, and one player's own markets and an opponent are
    # not linked.
    landed = sorted(
        zip(linked["market_a"], linked["p_a"], linked["p_b"], linked["link"], strict=True)
    )
    assert landed == [("goals", 0.5, 0.4, 0.2), ("points", 0.55, 0.4, 0.2)]
    assert set(linked["scope"]) == {"team"}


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


@pytest.mark.parametrize(
    ("stats", "rows", "role", "key"),
    [
        pytest.param(
            StatsNHL,
            [("TOR", "Auston Matthews", "goals"), ("TOR", "William Nylander", "points")],
            "F1",
            "team|goals|points",
            id="NHL",
        ),
        pytest.param(
            StatsNBA,
            [("NYK", "Jalen Brunson", "AST"), ("NYK", "Josh Hart", "PTS")],
            "",
            "team|AST|PTS",
            id="NBA",
        ),
    ],
)
def test_a_league_with_a_link_is_refit_with_a_slope_on_each_linked_market_pair(
    stats, rows, role, key, tmp_path, monkeypatch
):
    """Forty games of two teammates, their link climbing game on game."""
    props = _forty_games(rows, role)
    days = props["date"].unique()
    (_, one, _), (_, two, _) = rows
    links = _links([(one, two, date, day / 10) for day, date in enumerate(days)])
    league = stats.__name__.removeprefix("Stats")
    monkeypatch.setattr(pair_fit, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_fit, "settled_props", lambda _stat_data: props)
    monkeypatch.setattr(pair_fit, "read_gamelog", lambda _league: {"gamelog": "the gamelog"})
    read = []
    monkeypatch.setattr(
        pair_fit.pair_links, "trailing", lambda *args: read.append(args[:2]) or links
    )
    monkeypatch.setattr(pair_correlation, "tables", lambda: {league: {"pairs": {}, "cells": {}}})
    monkeypatch.setattr(pair_correlation, "MIN_SLOPE_PAIRS", 30)

    pair_fit.refit(stats())

    table = json.loads((tmp_path / league.lower() / "corr_pairs.json").read_text())["table"]
    # The first game has no link going into it: 39 pairs carry one.
    assert table["slopes"].keys() == {key}
    assert table["slopes"][key]["center"] == pytest.approx(np.mean(np.arange(39) / 10))
    assert read == [(league, "the gamelog")]
