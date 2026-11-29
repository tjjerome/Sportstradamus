"""The pair model's fit command: a league's settled real-line props, and the pairs they make.

A hand-made gamelog and one market's matrix; no league file is read.
"""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.prediction import pair_correlation
from sportstradamus.scripts import fit_pair_correlation

DATES = [f"2026-09-{day:02d}" for day in (6, 13, 20, 27)] + ["2026-10-04"]


def _props(rows: list[tuple]) -> pd.DataFrame:
    """Props of (game, team, player, position, market, p, over, target share)."""
    columns = ["game", "team", "player", "position", "market", "p", "over", "target share"]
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
    pairs = fit_pair_correlation.settled_pairs(one_game, "NFL")

    # Five props in the first game make ten pairs; the second game's lone prop makes none.
    assert len(pairs) == 10
    assert not pairs.duplicated().any()


def test_side_a_is_the_smaller_position_and_market_whatever_order_the_props_arrive_in(one_game):
    pairs = fit_pair_correlation.settled_pairs(one_game, "NFL")

    keys_a = list(zip(pairs["position_a"], pairs["market_a"], strict=True))
    keys_b = list(zip(pairs["position_b"], pairs["market_b"], strict=True))
    assert all(key_a <= key_b for key_a, key_b in zip(keys_a, keys_b, strict=True))
    throw = _pair(pairs, "passing yards", 0.4)
    assert (throw["position_a"], throw["position_b"]) == ("QB", "WR")
    assert (throw["p_a"], throw["over_a"], throw["over_b"]) == (0.5, True, False)


def test_a_pair_is_scoped_by_whose_props_they_are(one_game):
    pairs = fit_pair_correlation.settled_pairs(one_game, "NFL")

    # One receiver's catches beside his own yards, his teammate's and the opposing receiver's.
    yards = pairs[(pairs["market_a"] == "receiving yards") & (pairs["market_b"] == "receptions")]
    assert yards.set_index("p_a")["scope"].to_dict() == {0.4: "player", 0.5: "team", 0.45: "opp"}
    assert _pair(pairs, "passing yards", 0.4)["scope"] == "team"
    assert _pair(pairs, "passing yards", 0.45)["scope"] == "opp"
    assert pairs["scope"].value_counts().to_dict() == {"team": 5, "opp": 4, "player": 1}


def test_the_role_share_is_the_catchers_and_only_where_the_model_names_one(one_game):
    pairs = fit_pair_correlation.settled_pairs(one_game, "NFL")

    throws = pairs[(pairs["position_a"] == "QB") & (pairs["scope"] == "team")]
    assert sorted(throws["share_b"]) == [0.10, 0.30, 0.30]
    # The opposing receiver has a share too; a passer's pair with him carries none.
    assert pairs.loc[~pairs.index.isin(throws.index), "share_b"].isna().all()


def _league_files(monkeypatch, log: pd.DataFrame, matrix: pd.DataFrame) -> None:
    """Stand a gamelog and a receiving-yards matrix in for the league's files."""
    monkeypatch.setitem(pair_correlation.MARKET_TYPES, "NFL", {"receiving yards": "rec"})
    monkeypatch.setattr(fit_pair_correlation, "read_gamelog", lambda league: {"gamelog": log})
    monkeypatch.setattr(pd, "read_parquet", lambda path, columns: matrix[columns])


@pytest.fixture
def one_receiver(monkeypatch):
    """Five games of one receiver, and his receiving-yards matrix over the same dates."""
    log = pd.DataFrame(
        {
            "player display name": "Wide One",
            "gameday": DATES[::-1],
            "game id": [f"g{week}" for week in (5, 4, 3, 2, 1)],
            "team": "SEA",
            "target share": [0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )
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
    _league_files(monkeypatch, log, matrix)


def test_a_prop_is_kept_when_its_line_was_posted_and_it_settled_off_the_line(one_receiver):
    props = fit_pair_correlation.settled_props("NFL")

    # The third game's line is a stand-in, the fourth pushed, and one player has no game.
    assert props["date"].tolist() == [DATES[0], DATES[1], DATES[4]]
    assert props["player"].eq("Wide One").all()
    assert props["over"].tolist() == [True, False, True]
    assert props["game"].tolist() == ["g1", "g2", "g5"]
    assert props[["position", "market", "team"]].iloc[0].tolist() == [
        "WR",
        "receiving yards",
        "SEA",
    ]


def test_a_market_of_one_price_gives_every_prop_its_over_rate(one_receiver):
    props = fit_pair_correlation.settled_props("NFL")

    # Three of the four settled posted props went over, the one without a game among them.
    assert props["p"].tolist() == [0.75] * 3


def test_a_role_share_is_the_players_mean_over_his_games_before_the_one_priced(one_receiver):
    props = fit_pair_correlation.settled_props("NFL")

    # Blank until three earlier games; the fifth game reads the mean of the first four.
    assert props["target share"].isna().tolist() == [True, True, False]
    assert props["target share"].iloc[2] == pytest.approx(0.25)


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
    _league_files(monkeypatch, log, matrix)
    return players


def test_a_props_chance_is_the_over_rate_of_its_tenth_of_the_prices(thirty_receivers):
    props = fit_pair_correlation.settled_props("NFL").set_index("player")

    # A tenth where nobody or everybody went over stops short of 0 and of 1.
    assert props.loc[thirty_receivers[:3], "p"].tolist() == pytest.approx([0.02] * 3)
    assert props.loc[thirty_receivers[-3:], "p"].tolist() == pytest.approx([0.98] * 3)
    assert props.loc[thirty_receivers[3:-3], "p"].between(0.3, 0.7).all()


def test_the_command_writes_the_table_the_model_reads(thirty_receivers, tmp_path):
    out = tmp_path / "pair_correlation.json"

    result = CliRunner().invoke(fit_pair_correlation.main, ["--league", "NFL", "--out", str(out)])

    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text())
    assert written["fitted"] == {"NFL": {"from": DATES[0], "through": DATES[0], "pairs": 435}}
    table = written["leagues"]["NFL"]
    assert set(table["cells"]) == {"team|WR|receiving yards|WR|receiving yards"}
    assert set(table["groups"]) == {"team|WR|WR|rec|rec"}
    assert table["slopes"] == {}
    constant = table["cells"]["team|WR|receiving yards|WR|receiving yards"]
    assert constant == round(constant, 4)


def test_one_league_alone_needs_its_own_file():
    result = CliRunner().invoke(fit_pair_correlation.main, ["--league", "NFL"])

    assert result.exit_code != 0
    assert "--league needs --out" in result.output
