"""Pure helpers behind the deep-dive dialog shell (detail-row lookup, EV badge, the
context-strip text helpers) and the page-change dialog reset.

Render paths (``show_detail`` and the tab renderers in ``deep_dive_tabs``) call ``st.*``
directly and are Streamlit-runtime — verified manually, per the dashboard-wide precedent
(see ``test_satellite_picker.py``, ``test_constellation.py``); these pin the unit logic
the shell depends on — the detail-row joins (the sidecar's five keys, the movement
snapshot's Platform-split keys), the cross-page detail-stack reset, and the
context-strip formatting. The tab-body unit logic lives in ``test_deep_dive_tabs.py``.
AppTests pin the dialog on a team, matchup or game line, which no model prices: it opens on
the Movement tab alone, under the line's simulated distribution where the
``current_sim_games`` snapshot holds its game and the simulated scores hold the line, and
under the game simulation's "coming" scar where not.
"""

from __future__ import annotations

import importlib.resources as pkg_resources
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from sportstradamus import data as data_pkg
from sportstradamus.dashboard.components.deep_dive import (
    _detail_row,
    _ev_badge,
    _team_total_text,
    _win_prob_text,
    drop_detail_on_page_change,
)
from sportstradamus.helpers.io import LINE_MOVEMENT_KEYS
from tests.golden.sim_game_rows import sim_games

_SIM_SCAR = '<div class="celestial-kicker">◈ Game simulation — coming</div>'
_SIM_LANE = "The simulation's distribution for this line lands with the three-pillars lane."
# The fixture's lines of New York at Boston: Boston's team total, the spread (the home team's
# handicap, its Under backing New York at +4.5) and the game total.
_TEAM_TOTAL, _SPREAD, _TOTAL = (
    record | {"Platform": "Underdog", "Game": "BOS/NYK"}
    for record in json.loads(Path("tests/golden/fixtures/team_leg_records.json").read_text())
)


def test_stat_tooltips_config_well_formed():
    # League-keyed {stat: gloss}; the deep-dive Other-stats tab looks tooltips up by
    # (League, stat), so the NFL per-position volume stats must each have a gloss.
    with open(pkg_resources.files(data_pkg) / "config" / "stat_tooltips.json") as f:
        tips = json.load(f)
    assert {"NBA", "WNBA", "NFL", "MLB", "NHL"} <= set(tips)
    assert {"attempts", "carries", "targets"} <= set(tips["NFL"])
    assert "MIN" in tips["NBA"]
    assert all(isinstance(v, str) and v for league in tips.values() for v in league.values())


def test_drop_detail_on_page_change():
    # Same page across reruns → the open dialog + its corr-nav history survive.
    s = {"_active_page": "board", "detail_stack": [5], "last_grid_key": "k"}
    drop_detail_on_page_change(s, "board")
    assert s["detail_stack"] == [5]

    # Navigating to another surface drops the stale dialog so it can't re-open.
    drop_detail_on_page_change(s, "receipts")
    assert s["detail_stack"] == [] and s["last_grid_key"] is None
    assert s["_active_page"] == "receipts"

    # Fresh session (no marker yet) initializes the marker and leaves nothing open.
    s2: dict = {}
    drop_detail_on_page_change(s2, "games")
    assert s2["detail_stack"] == [] and s2["_active_page"] == "games"


def test_detail_row_five_key_join():
    details = pd.DataFrame(
        [
            {
                "League": "NBA",
                "Date": "2026-06-15",
                "Player": "A. One",
                "Market": "PTS",
                "Opponent": "BOS",
                "volume_trend": "[1]",
            },
            {
                "League": "NBA",
                "Date": "2026-06-15",
                "Player": "A. One",
                "Market": "AST",
                "Opponent": "BOS",
                "volume_trend": "[2]",
            },
        ]
    )
    row = pd.Series(
        {
            "League": "NBA",
            "Date": "2026-06-15",
            "Player": "A. One",
            "Market": "AST",
            "Opponent": "BOS",
        }
    )
    hit = _detail_row(row, details)
    assert hit is not None and hit["volume_trend"] == "[2]"

    miss = pd.Series(
        {
            "League": "NBA",
            "Date": "2026-06-15",
            "Player": "A. One",
            "Market": "REB",
            "Opponent": "BOS",
        }
    )
    assert _detail_row(miss, details) is None
    assert _detail_row(row, pd.DataFrame()) is None


def test_detail_row_movement_keys_split_platforms():
    # Underdog and Sleeper post and move their own lines for the same prop, so the
    # Movement tab's lookup keys on Platform: each offer gets its own app's history, and
    # the Sleeper row sits second so a Platform-blind join would hand it Underdog's.
    prop = {
        "League": "NFL",
        "Market": "rushing yards",
        "Player": "B. Robinson",
        "Date": "2026-09-13",
    }
    movement = pd.DataFrame(
        [
            {**prop, "Platform": "Underdog", "changes": "[underdog]"},
            {**prop, "Platform": "Sleeper", "changes": "[sleeper]"},
        ]
    )
    for platform, changes in (("Sleeper", "[sleeper]"), ("Underdog", "[underdog]")):
        offer = pd.Series({**prop, "Platform": platform, "Opponent": "TB"})
        hit = _detail_row(offer, movement, LINE_MOVEMENT_KEYS)
        assert hit is not None and hit["changes"] == changes


def _offer(**fit) -> pd.Series:
    """An Underdog even pick (its 1.0 multiplier pays 1.83) as the dialog receives it: one row
    of the offers frame, so its numbers ride in an object Series."""
    row = {"Boost": 1.0, "Platform": "Underdog", "Win Prob": 0.60, "Model EV": 1.10, **fit}
    return pd.DataFrame([row]).iloc[0]


def test_badge_leads_with_the_fitted_ev_and_shows_the_models_claim():
    badge = _ev_badge(_offer(**{"Fit Prob": 0.52, "Fit Prob Low": 0.47, "EV": 0.95}))
    assert badge == "**EV 0.95** · Win 52%  \n:gray[Model EV 1.10 · Model win 60%]"


def test_badge_wears_no_mark_when_the_lower_bound_clears_the_payout():
    """The lower bound (0.56 at a 1.83 payout) once earned a "+EV" mark; the badge is the
    fitted number alone."""
    badge = _ev_badge(_offer(**{"Fit Prob": 0.60, "Fit Prob Low": 0.56, "EV": 1.098}))
    assert badge == "**EV 1.10** · Win 60%  \n:gray[Model EV 1.10 · Model win 60%]"


def test_badge_on_a_leg_the_fit_did_not_price_shows_only_the_models_claim():
    badge = _ev_badge(_offer(**{"Fit Prob": None, "Fit Prob Low": None, "EV": None}))
    assert badge == "**No EV**  \n:gray[Model EV 1.10 · Model win 60%]"


def test_team_total_text_with_delta():
    # Delta vs season avg is ou - baseline_total / 2 (88.2 - 170.2/2 = +3.1).
    strip = {"baseline_total": 170.2}
    assert _team_total_text(88.2, strip) == "88.2 team total (+3.1)"
    # No baseline → total alone, no delta.
    assert _team_total_text(88.2, {"baseline_total": float("nan")}) == "88.2 team total"
    assert _team_total_text(88.2, None) == "88.2 team total"
    # Missing O/U → the N/A form, never a crash.
    assert _team_total_text(float("nan"), strip) == "team total N/A"
    assert _team_total_text(None, strip) == "team total N/A"


def test_win_prob_text_names_the_players_own_team_and_its_moneyline_chance():
    """The strip once printed the game favourite's chance unlabelled, so a Miami player's
    dialog read "90% win prob" off Denver's moneyline. It reads the row's own team now,
    escaped, since the strip is raw HTML."""
    assert _win_prob_text(_offer(Team="MIA", Moneyline=0.1)) == "MIA 10% win prob"
    assert _win_prob_text(_offer(Team="A&M", Moneyline=0.55)) == "A&amp;M 55% win prob"
    # No book quoted the moneyline.
    assert _win_prob_text(_offer(Team="MIA", Moneyline=float("nan"))) == "win prob N/A"


def _detail(row, filtered):  # an AppTest script body: it runs without this module's imports
    from sportstradamus.dashboard.components.deep_dive import init_detail_state, show_detail

    init_detail_state()
    show_detail(row, filtered)


def _line_detail(monkeypatch, line: dict, sim: pd.DataFrame) -> AppTest:
    """The dialog on a line, beside ``sim`` as the ``current_sim_games`` snapshot."""
    row = pd.Series(line, name=0)
    dive = "sportstradamus.dashboard.components.deep_dive"
    for snapshot in ("game_context", "line_movement", "offer_details"):
        monkeypatch.setattr(f"{dive}.load_current_{snapshot}", pd.DataFrame)
    monkeypatch.setattr(f"{dive}.load_current_sim_games", lambda: sim)
    at = AppTest.from_function(_detail, args=(row, pd.DataFrame([row])), default_timeout=15)
    at.run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == [":material/timeline: Movement"]
    return at


def _html(at: AppTest) -> str:
    return " ".join(block.body for block in at.get("html"))


def _drawn(at: AppTest) -> tuple[pd.DataFrame, float, str]:
    """The dialog's one chart: its bars that hold any chance, its dashed line and its x title."""
    [chart] = at.get("vega_lite_chart")
    frames = [
        pa.ipc.open_stream(data.data.data).read_all().to_pandas() for data in chart.proto.datasets
    ]
    [bars] = [frame for frame in frames if "Side" in frame]
    [rule] = [frame for frame in frames if "Line" in frame]
    bars = bars.loc[bars["Chance"] > 0, ["Value", "Chance", "Side"]]
    return (
        bars,
        rule["Line"].item(),
        json.loads(chart.proto.spec)["layer"][0]["encoding"]["x"]["title"],
    )


def test_a_lines_detail_opens_on_its_movement_under_the_simulation_scar(monkeypatch):
    """The matchup's Under backs the Knicks at +4.5: the header names that side by its label
    and wears no arrow, and no model number reads as anything but a dash. The snapshot holds
    another night's game alone, which is not this line's."""
    at = _line_detail(monkeypatch, _SPREAD, sim_games().assign(Date="2026-12-05"))

    assert _SIM_SCAR in _html(at)
    assert _SIM_LANE in [c.value for c in at.caption]
    assert not at.get("vega_lite_chart")
    header = next(m.value for m in at.markdown if "celestial-kicker" in m.value)
    assert "NYK +4.5 Spread" in header and "<svg" not in header
    assert any(m.value.endswith(":gray[Model EV — · Model win —]") for m in at.markdown)


def test_a_spread_backing_the_away_team_draws_that_teams_margin(monkeypatch):
    """The snapshot's spread is Boston's score less New York's: New York at +4.5 covers
    wherever its own margin beats -4.5, which is every simulated game but Boston's win by 7."""
    at = _line_detail(monkeypatch, _SPREAD, sim_games())

    bars, line, title = _drawn(at)
    assert bars["Value"].tolist() == [-7, -4, -3, 3]
    assert bars["Chance"].tolist() == pytest.approx([0.2, 0.3, 0.4, 0.1])
    assert bars["Side"].tolist() == ["Under", "Over", "Over", "Over"]
    assert (line, title) == (-4.5, "NYK margin")
    assert {m.label: m.value for m in at.metric} == {"Sim win %": "80.0%", "Sim mean": "-3.50"}
    assert _SIM_SCAR not in _html(at)


def test_a_spread_backing_the_home_team_draws_the_margin_as_stored(monkeypatch):
    at = _line_detail(monkeypatch, _SPREAD | {"Bet": "Over"}, sim_games())

    bars, line, title = _drawn(at)
    assert bars["Value"].tolist() == [-3, 3, 4, 7]
    assert (line, title) == (4.5, "BOS margin")
    assert {m.label: m.value for m in at.metric} == {"Sim win %": "20.0%", "Sim mean": "3.50"}


def test_a_game_total_on_a_whole_line_reads_its_push(monkeypatch):
    at = _line_detail(monkeypatch, _TOTAL | {"Line": 43.0}, sim_games())

    bars, line, title = _drawn(at)
    assert bars["Value"].tolist() == [38, 43, 45, 47]
    assert bars["Side"].tolist() == ["Under", "Push", "Over", "Over"]
    assert (line, title) == (43.0, "Points")
    assert {m.label: m.value for m in at.metric} == {
        "Sim win %": "50.0%",
        "Sim mean": "42.50",
        "Push": "40.0%",
    }


@pytest.mark.parametrize(
    ("team", "home", "line", "win", "mean"),
    [("NYK", False, 19.5, "70.0%", "19.50"), ("BOS", True, 22.5, "60.0%", "23.00")],
)
def test_a_team_total_draws_its_own_teams_score(monkeypatch, team, home, line, win, mean):
    opponent = "BOS" if team == "NYK" else "NYK"
    total = _TEAM_TOTAL | {
        "Market": "team team_total_points",
        "Team": team,
        "Player": team,
        "Opponent": opponent,
        "Home": home,
        "Line": line,
        "Bet": "Over",
    }
    at = _line_detail(monkeypatch, total, sim_games())

    assert _drawn(at)[1] == line
    assert {m.label: m.value for m in at.metric} == {"Sim win %": win, "Sim mean": mean}


def test_a_first_half_line_draws_the_first_segments_scores(monkeypatch):
    """The NFL's first half is Underdog's periods 1 and 2. Three in ten first halves stay
    under 19.5; no full game does."""
    half = _TOTAL | {
        "League": "NFL",
        "Market": "match period_1_2_points",
        "Line": 19.5,
        "Bet": "Under",
    }
    at = _line_detail(monkeypatch, half, sim_games("NFL"))

    assert _drawn(at)[0]["Value"].tolist() == [17, 20, 28]
    assert {m.label: m.value for m in at.metric} == {"Sim win %": "30.0%", "Sim mean": "20.70"}


@pytest.mark.parametrize(
    "line",
    [
        # A moneyline is no count of the score, and the fixture's team total is in no table.
        _SPREAD | {"Market": "match moneyline", "Line": 0.5},
        _TEAM_TOTAL,
        # Periods 1 and 2 are the first segment in the leagues listed for it alone.
        _TOTAL | {"Market": "match period_1_2_points"},
    ],
    ids=["moneyline", "unlisted", "another-leagues-half"],
)
def test_a_line_the_simulated_scores_do_not_hold_keeps_the_scar(monkeypatch, line):
    at = _line_detail(monkeypatch, line, sim_games())

    assert _SIM_SCAR in _html(at)
    assert not at.get("vega_lite_chart") and not at.metric
