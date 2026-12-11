"""AppTest pins for the Games page's game lines (``dashboard/components/game_lines.py``).

A focus game the simulation has played shows its simulated lines, full game and first segment,
from its row of the ``current_sim_games`` snapshot. Its team, matchup and game lines on the
page's platform and date show as offer cards whose Add puts the line on the Games slip. A game
with neither shows the "coming" scar, with the book's Total, Spread and favorite from the
hero's context strip when the game has a context row. The page renders pin the wiring and the
constellation's "Team stars" scar under its legs panel, which shows only while the game holds
no line.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from sportstradamus.helpers.io import SIM_GAME_KEYS
from tests.golden.sim_game_rows import sim_games

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()
_LINES = [
    row | {"Platform": "Underdog", "Game": "BOS/NYK", "Fit Median": np.nan}
    for row in json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
]
_STRIP = {
    "game_total": 221.5,
    "spread": 4.5,
    "fav_team": "BOS",
    "shape": "even",
    "baseline_total": 220.0,
}
_LINES_SCAR = '<div class="celestial-kicker">◈ Game lines — coming</div>'
_LINES_LANE = "Team, matchup and game lines land with the three-pillars lane."
_STARS_SCAR = '<div class="celestial-kicker">◈ Team stars — coming</div>'
_STARS_LANE = "Team, matchup and game stars join the constellation with the three-pillars lane."
_NO_SIM = pd.DataFrame(columns=SIM_GAME_KEYS)
_SIM_KICKER = '<div class="celestial-kicker">◈ Simulated lines</div>'
_SIM_GAME = (
    "**Game** · NYK `19.5` @ BOS `23.0` (book `19.0` @ `23.5`) · BOS win `90%` · "
    "Total `43.0` · Spread `BOS -3.5`"
)
_SIM_FIRST = (
    "**First half** · NYK `9.6` @ BOS `11.1` · BOS win `40%` · Tie `30%` · "
    "Total `19.9` · Spread `BOS -1.5`"
)


def _player(name: str, team: str) -> dict:
    return {
        "League": "NBA",
        "Date": "2026-12-04",
        "Team": team,
        "Opponent": "NYK" if team == "BOS" else "BOS",
        "Home": team == "BOS",
        "Game": "BOS/NYK",
        "Player": name,
        "Market": "PTS",
        "Platform": "Underdog",
        "Bet": "Over",
        "Line": 25.5,
        "Boost": 1.0,
        "Win Prob": 0.58,
        "Projection": 27.1,
        "Fit Median": 26.4,
        "Model EV": 1.07,
        "Market EV": 1.02,
        "Fit Prob": 0.52,
        "EV": 0.95,
        "Pick": False,
        "Kelly": 0.0,
        "Market Level": "player",
    }


_PLAYERS = [_player("Jayson Tatum", "BOS"), _player("Jalen Brunson", "NYK")]


def _game_lines(offers, sim, strip, league):
    # An AppTest script body: it runs without this module's imports.
    from sportstradamus.dashboard.components.deep_dive import init_detail_state
    from sportstradamus.dashboard.components.game_lines import render_game_lines
    from sportstradamus.dashboard.components.slip_state import init_slip_state

    init_slip_state()
    init_detail_state()
    render_game_lines(
        offers, sim, strip, platform="Underdog", league=league, game="BOS/NYK", date="2026-12-04"
    )


def _render(
    rows: list[dict], strip: dict | None, sim: pd.DataFrame = _NO_SIM, league: str = "NBA"
) -> AppTest:
    at = AppTest.from_function(
        _game_lines, args=(pd.DataFrame(rows), sim, strip, league), default_timeout=15
    )
    at.run()
    assert not at.exception
    return at


def _html(at: AppTest) -> str:
    return " ".join(block.body for block in at.get("html"))


def test_a_game_with_lines_shows_them_as_cards_that_add_to_the_games_slip():
    at = _render([*_PLAYERS, *_LINES], _STRIP)
    assert [m.value.split("  \n")[0] for m in at.markdown] == [
        "**BOS Under 114.5 Points**",
        "**NYK +4.5 Spread**",
        "**NYK @ BOS Over 221.5 Points**",
    ]
    assert _LINES_SCAR not in _html(at)
    at.button(key="offer_card_add_3").click().run()
    assert not at.exception
    assert [leg["level"] for leg in at.session_state["slip_legs"]] == ["matchup"]
    assert at.session_state["slip_builder"] == "constellation"


def test_a_game_without_lines_shows_the_scar_with_the_books_numbers():
    """A line on the other app or another night is not this game's."""
    elsewhere = [row | {"Platform": "Sleeper"} for row in _LINES] + [
        row | {"Date": "2026-12-05"} for row in _LINES
    ]
    at = _render([*_PLAYERS, *elsewhere], _STRIP)
    assert _LINES_SCAR in _html(at)
    assert [m.value for m in at.markdown] == ["Total `221.5` · Spread `4.5` · Favorite `BOS`"]
    assert [c.value for c in at.caption] == [_LINES_LANE]
    assert not at.button


def test_a_game_with_no_context_row_shows_the_scar_without_numbers():
    at = _render(_PLAYERS, None)
    assert _LINES_SCAR in _html(at)
    assert not at.markdown
    assert [c.value for c in at.caption] == [_LINES_LANE]


def test_a_simulated_game_shows_its_simulated_lines_in_place_of_the_scar():
    """Full game, then first half: mean scores beside the book's team totals, the home side's
    chance, the tie chance where a tie can happen, the even total and the home side's spread."""
    at = _render(_PLAYERS, _STRIP, sim_games())
    assert _SIM_KICKER in _html(at) and _LINES_SCAR not in _html(at)
    assert [m.value for m in at.markdown] == [_SIM_GAME, _SIM_FIRST]
    assert [c.value for c in at.caption] == [
        "Over the game's simulated box scores: mean scores, the even-money total and the home "
        "team's spread at the mean margin."
    ]
    assert not at.button


def test_a_simulated_game_no_book_quotes_shows_no_book_totals():
    at = _render(_PLAYERS, _STRIP, sim_games(book=(np.nan, np.nan)))
    assert [m.value for m in at.markdown] == [
        _SIM_GAME.replace(" (book `19.0` @ `23.5`)", ""),
        _SIM_FIRST,
    ]


def test_a_leagues_first_segment_goes_by_its_own_name():
    at = _render(_PLAYERS, _STRIP, sim_games("NHL"), league="NHL")
    assert at.markdown[1].value == _SIM_FIRST.replace("First half", "First period")


def test_a_simulated_game_with_lines_shows_both():
    at = _render([*_PLAYERS, *_LINES], _STRIP, sim_games())
    assert _SIM_KICKER in _html(at) and _LINES_SCAR not in _html(at)
    assert [m.value.split("  \n")[0] for m in at.markdown] == [
        _SIM_GAME,
        _SIM_FIRST,
        "**BOS Under 114.5 Points**",
        "**NYK +4.5 Spread**",
        "**NYK @ BOS Over 221.5 Points**",
    ]


def test_another_league_or_nights_simulated_game_leaves_the_scar():
    """Two leagues can share a game key on one night, and a series its key across nights."""
    elsewhere = pd.concat([sim_games("NFL"), sim_games().assign(Date="2026-12-05")])
    at = _render(_PLAYERS, _STRIP, elsewhere)
    assert _LINES_SCAR in _html(at) and _SIM_KICKER not in _html(at)
    assert [m.value for m in at.markdown] == ["Total `221.5` · Spread `4.5` · Favorite `BOS`"]


def _games_page(
    monkeypatch, tmp_path, rows: list[dict], sim: pd.DataFrame | None = None
) -> AppTest:
    offers = tmp_path / "current_offers.parquet"
    pd.DataFrame(rows).to_parquet(offers)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers)
    games = tmp_path / "current_sim_games.parquet"
    if sim is not None:
        sim.to_parquet(games)
    monkeypatch.setattr(data_module, "CURRENT_SIM_GAMES_PATH", games)
    st.cache_data.clear()
    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/games.py")
    at.run()
    assert not at.exception
    return at


def test_a_game_with_no_line_wears_both_scars(monkeypatch, tmp_path):
    at = _games_page(monkeypatch, tmp_path, _PLAYERS)
    assert _LINES_SCAR in _html(at) and _STARS_SCAR in _html(at)
    captions = [c.value for c in at.caption]
    assert _LINES_LANE in captions and _STARS_LANE in captions


def test_a_game_with_lines_shows_their_cards_and_no_scar(monkeypatch, tmp_path):
    at = _games_page(monkeypatch, tmp_path, [*_PLAYERS, *_LINES])
    assert _LINES_SCAR not in _html(at) and _STARS_SCAR not in _html(at)
    assert "**NYK +4.5 Spread**  \n" in " ".join(m.value for m in at.markdown)


def test_a_simulated_games_page_shows_its_simulated_lines(monkeypatch, tmp_path):
    at = _games_page(monkeypatch, tmp_path, _PLAYERS, sim_games())
    assert _SIM_KICKER in _html(at) and _LINES_SCAR not in _html(at)
    assert _SIM_GAME in [m.value for m in at.markdown]


def test_a_game_the_books_have_not_priced_reads_dashes_in_the_hero(monkeypatch, tmp_path):
    """With no book total or spread yet, the hero's Total and Spread read "—", as the lines
    scar under it does: never "nan", and never an even game."""
    context = tmp_path / "current_game_context.parquet"
    blank = float("nan")
    pd.DataFrame(
        [
            {
                "League": "NBA",
                "Game": "BOS/NYK",
                "Date": "2026-12-04",
                "game_total": blank,
                "spread": blank,
                "fav_team": None,
                "shape": "even",
                "baseline_total": blank,
            }
        ]
    ).to_parquet(context)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_GAME_CONTEXT_PATH", context)
    at = _games_page(monkeypatch, tmp_path, _PLAYERS)
    hero = next(m.value for m in at.markdown if ">Total</div>" in m.value)
    assert hero.count(">—</div>") == 2
    assert ">nan</div>" not in hero and ">Even</div>" not in hero
