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

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from sportstradamus.helpers.io import SIM_GAME_KEYS
from tests.golden.sim_game_rows import sim_games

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
