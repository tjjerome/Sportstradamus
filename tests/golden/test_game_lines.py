"""AppTest pins for the Games page's game lines (``dashboard/components/game_lines.py``).

A focus game the simulation has played shows its simulated lines, full game and first segment,
from its row of the ``current_sim_games`` snapshot. Its team, matchup and game lines are stars
on the constellation and list no cards here. A game with neither shows the "coming" scar, with the book's Total, Spread and favorite from the
hero's context strip when the game has a context row. The page renders pin the wiring and the
constellation's "Team stars" scar under its legs panel, which shows only while the game holds
no line.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from sportstradamus import analysis, realized
from sportstradamus.blend.game_app_replay import (
    app_price_scorecard,
    captured_slate_starts,
    replay_legs,
)
from sportstradamus.books.game_quotes import game_offer
from sportstradamus.collectors.underdog_capture import GameAlternateSnapshot, write_poll_capture
from sportstradamus.dashboard.theme import GRAY_SECONDARY, TEXT, team_colors
from sportstradamus.game_lines import contract_ev
from sportstradamus.helpers.io import SIM_GAME_KEYS
from sportstradamus.prediction.cli import upserted_history
from sportstradamus.prediction.game_replay_capture import capture_app_board
from sportstradamus.stats import game_inputs, game_scores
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


def test_nhl_official_fixture_uses_app_team_codes():
    # The league schedule and Underdog use different codes for these clubs.
    day, start = "2026-12-14", "2026-12-15T03:00:00Z"
    stats = SimpleNamespace(
        league="NHL",
        upcoming_games_by_date={
            ("SJS", day): {
                "Home": True,
                "Opponent": "LAK",
                "Game ID": "2026020535",
                "Commence": start,
            }
        },
    )
    assert game_scores.lineup_games(stats) == {(day, "SJ", "LA"): [("2026020535", start)]}


_SIM_KICKER = '<div class="celestial-kicker">◈ Simulated lines</div>'


# What each window's card reads, in order: its label, both scores, the books' team totals, the
# tie chance, the home side's chance, the even total and the home side's spread.
_SIM_GAME = ["Game", "19.5", "23.0", "Books: NYK 19.0 · BOS 23.5", "BOS 90%", "43.0", "BOS -3.5"]
_SIM_FIRST = ["First half", "9.6", "11.1", "Tie 30%", "BOS 40%", "19.9", "BOS -1.5"]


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


def _game_lines(offers, sim, strip, league, platform="Underdog"):
    # An AppTest script body: it runs without this module's imports.
    from sportstradamus.dashboard.components.deep_dive import init_detail_state
    from sportstradamus.dashboard.components.game_lines import render_game_lines
    from sportstradamus.dashboard.components.slip_state import init_slip_state

    init_slip_state()
    init_detail_state()
    render_game_lines(
        offers, sim, strip, platform=platform, league=league, game="BOS/NYK", date="2026-12-04"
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


def test_a_game_with_lines_lists_no_cards_and_no_scar():
    """Its lines are stars on the constellation, so the panel lists none of them, and the
    "coming" scar, which says the lines have not landed, stays away."""
    at = _render([*_PLAYERS, *_LINES], _STRIP)
    assert not at.markdown and not at.button
    assert _LINES_SCAR not in _html(at)


def test_a_simulated_game_shows_its_simulated_lines_in_place_of_the_scar():
    """Full game, then first half: mean scores beside the book's team totals, the home side's
    chance, the tie chance where a tie can happen, the even total and the home side's spread."""
    at = _render(_PLAYERS, _STRIP, sim_games())
    assert _SIM_KICKER in _html(at) and _LINES_SCAR not in _html(at)
    game, first = at.markdown
    assert game.allow_html and first.allow_html
    for card, reads in ((game.value, _SIM_GAME), (first.value, _SIM_FIRST)):
        text, at_ = re.sub(r"<[^>]+>", " ", card), 0
        for read in reads:
            at_ = text.index(read, at_)
    assert "Books:" not in first.value
    assert not at.caption
    assert not at.button
    # The panel's key is the class the theme paints an opaque ground on.
    assert [b.proto.id.rsplit("-", 1)[1] for b in at.get("flex_container")] == ["game_forecast_sim"]


def _win_bar(card: str) -> list[tuple[str, str]]:
    """A card's win bar as each side's share and colour, left to right."""
    return re.findall(r'<div style="flex:([\d.]+);background:(#\w+)"></div>', card)


def test_the_win_bar_parts_its_sides_and_tells_two_like_coloured_teams_apart():
    """New York's blue and Boston's green each fill their own side, a gap between them and
    the tie's gray where a tie can happen. Chicago's and Atlanta's reds would read as one
    bar, so the away side takes the text token's neutral."""
    game, first = _render(_PLAYERS, _STRIP, sim_games()).markdown
    knicks, celtics = team_colors("NBA", "NYK")[0], team_colors("NBA", "BOS")[0]
    assert _win_bar(game.value) == [("0.100", knicks), ("0.900", celtics)]
    assert _win_bar(first.value) == [
        ("0.300", knicks),
        ("0.300", GRAY_SECONDARY),
        ("0.400", celtics),
    ]
    assert "display:flex;gap:4px;height:6px" in game.value
    reds = sim_games().assign(Away="CHI", Home="ATL")
    game, _ = _render(_PLAYERS, _STRIP, reds).markdown
    assert _win_bar(game.value) == [("0.100", TEXT), ("0.900", team_colors("NBA", "ATL")[0])]


def test_settlement_keeps_doubleheader_games_and_tie_rules_distinct(monkeypatch):
    day = "2026-06-12"
    finals = pd.DataFrame(
        [
            ("day", day, "NYY", "BOS", 4, 5),
            ("night", day, "NYY", "BOS", 6, 3),
            ("tied", day, "NYG", "DAL", 21, 21),
        ],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    finals["date"] = pd.to_datetime(finals["date"])
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)

    def selection(league, home, away, game, market, side, threshold, equality):
        return {
            "League": league,
            "Date": day,
            "Team": home,
            "Player": home,
            "Opponent": away,
            "Market": f"full {market} {side} {equality}",
            "Line": threshold,
            "Game ID": game,
            "Game Market": market,
            "Game Window": "full",
            "Game Outcome": side,
            "Game Tie": equality,
            "Bet": "Over",
        }

    rows = pd.DataFrame(
        [
            selection("MLB", "NYY", "BOS", "day", "spread", "away", -1, "push"),
            selection("MLB", "NYY", "BOS", "night", "spread", "away", -1, "push"),
            selection("MLB", "NYY", "BOS", "night", "total", "under", 9, "push"),
            selection("NFL", "NYG", "DAL", "tied", "moneyline", "home", 0, "half"),
            selection("NFL", "NYG", "DAL", "tied", "moneyline", "draw", 0, "loss"),
            selection("NFL", "NYG", "DAL", "tied", "moneyline", "not_home", 0, "win"),
        ]
    )
    results = analysis.annotate_offer_outcomes(
        analysis.resolve_history(rows, {"MLB": None, "NFL": None})
    )

    assert results["Game Result"].tolist() == ["win", "loss", "push", "half", "win", "win"]
    assert results["Result"].tolist() == ["Over", "Under", "Push", "Push", "Over", "Over"]
    assert contract_ev(0.6, 0.1, Decimal("0.40"), Decimal("1"), "half") == Decimal("1.475")


def test_settlement_reads_nhl_first_periods_and_mlb_innings_from_play_by_play(
    monkeypatch, tmp_path
):
    day = "2026-06-12"
    finals = pd.DataFrame(
        [("puck", day, "BOS", "TOR", 3, 2), ("ball", day, "NYY", "BOS", 6, 4)],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    finals["date"] = pd.to_datetime(finals["date"])
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)
    monkeypatch.setattr(game_scores, "LEAGUES_DIR", tmp_path)
    (tmp_path / "nhl").mkdir()
    (tmp_path / "mlb").mkdir()
    # The first period ends 1-1; the third-period goals decide the game.
    pd.DataFrame(
        [("puck", 1, 1, 0, 1), ("puck", 2, 1, 1, 1), ("puck", 3, 2, 1, 2), ("puck", 4, 3, 2, 3)],
        columns=["game_id", "order", "period", "away_score", "home_score"],
    ).to_parquet(tmp_path / "nhl" / "pbp_events.parquet")
    pd.DataFrame([("ball", "BOS", "NYY")], columns=["game_id", "away", "home"]).to_parquet(
        tmp_path / "mlb" / "pbp_games.parquet"
    )
    # BOS scores 1 in the first, NYY 2 in the fifth and 4 in the eighth.
    pd.DataFrame(
        [
            ("ball", "BOS", 1, 1),
            ("ball", "NYY", 1, 0),
            ("ball", "NYY", 5, 2),
            ("ball", "BOS", 7, 3),
            ("ball", "NYY", 8, 4),
        ],
        columns=["game_id", "team", "inning", "runs"],
    ).to_parquet(tmp_path / "mlb" / "pbp_box.parquet")

    def selection(league, home, away, game, window, market, side, line):
        return {
            "League": league,
            "Date": day,
            "Team": home,
            "Player": home,
            "Opponent": away,
            "Market": f"{window} {market} {side}",
            "Line": line,
            "Game ID": game,
            "Game Market": market,
            "Game Window": window,
            "Game Outcome": side,
            "Game Tie": "push",
            "Bet": "Over",
        }

    rows = pd.DataFrame(
        [
            selection("NHL", "BOS", "TOR", "puck", "1p", "total", "over", 1.5),
            selection("NHL", "BOS", "TOR", "puck", "1p", "moneyline", "home", 0),
            selection("MLB", "NYY", "BOS", "ball", "1i", "total", "over", 0.5),
            selection("MLB", "NYY", "BOS", "ball", "f5", "moneyline", "home", 0),
        ]
    )
    results = analysis.annotate_offer_outcomes(
        analysis.resolve_history(rows, {"NHL": None, "MLB": None})
    )

    assert results["Game Result"].tolist() == ["win", "push", "win", "win"]


def test_game_validation_grades_each_line_at_its_pregame_posted_price():
    selection = game_offer(
        {
            "League": "NBA",
            "Team": "BOS",
            "Opponent": "NYK",
            "Date": "2026-12-04",
            "Commence": "2026-12-05T00:30:00Z",
            "Game Market": "total",
            "Game Window": "full",
            "Game Outcome": "over",
            "Game Tie": "push",
            "Line": 221.5,
            "Platform Game ID": "app-game",
            "Game Option ID": "posted-line",
            "Game Fair Prob": 0.5,
        }
    )
    row = selection | {
        "Game ID": "0022600008",
        "Game Result": "win",
        "Platform": "Underdog",
        "Bet": "Over",
        "Win Prob": 0.6,
        "Actual": 228,
        "Boost": 1 / 0.48,
        "Payout Over": 1 / 0.48,
        "Payout Under": 0.0,
        "Game Cost": "0.48",
        "Game Return": "1",
        "Market Projection": np.nan,
        "Model Version": "v1",
        "Scored At": pd.Timestamp("2026-12-04 21:30"),
        "First Scored At": pd.Timestamp("2026-12-04 21:30"),
        "Close Market Prob": np.nan,
        "Game Published At": pd.Timestamp("2026-12-04 21:40"),
        "Result": "Over",
    }
    pending = row | {
        "Team": "LAL",
        "Opponent": "SAC",
        "Platform Game ID": "app-pending",
        "Game Option ID": "pending-line",
        "Game ID": "0022600009",
        "Game Result": None,
        "Actual": np.nan,
        "Result": None,
        "Boost": 2.5,
        "Payout Over": 2.5,
        "Game Cost": "0.40",
    }
    history = pd.DataFrame([row, pending]).drop(columns=["Boost_Over", "Boost_Under"])

    replay = realized.settled_offers(history, for_game_validation=True)
    priced = replay.set_index("Game Option ID")

    assert np.isclose(priced.loc["posted-line", "Unit"], 1.0 / 0.48 - 1)
    assert priced.loc["pending-line", "Payout"] == 2.5
    assert pd.isna(priced.loc["pending-line", "Unit"])
    assert "pending-line" not in realized.settled_offers(history)["Game Option ID"].values

    # A run after the slate began reprices the line; the pregame price is the one kept.
    later = row | {"Game Cost": "0.62", "Game Published At": pd.Timestamp("2026-12-04 23:41")}
    slate = pd.MultiIndex.from_tuples([("NBA", "2026-12-04")], names=["League", "Date"])
    starts = pd.Series(pd.Timestamp("2026-12-04T22:30Z"), index=slate)
    saved = upserted_history(history, pd.DataFrame([later]), slate_starts=starts)
    assert saved.loc[saved["Game Option ID"].eq("posted-line"), "Game Cost"].tolist() == ["0.48"]


def _replay_total(league, day, option, line, probability):
    home, away = ("KC", "BUF") if league == "NFL" else ("BOS", "NYK")
    return {
        "League": league,
        "Date": day,
        "Platform": "Underdog",
        "Platform Game ID": "101",
        "Game ID": option,
        "Game Option ID": option,
        "Team": home,
        "Opponent": away,
        "Commence": f"{day}T22:30:00Z",
        "Game Market": "total",
        "Game Window": "full",
        "Game Outcome": "over",
        "Game Tie": "push",
        "Line": line,
        "Win Prob": probability,
        "Game Model Push Prob": 0.2,
        "Push Prob": 0.2,
        "Sim Prob": probability,
        "Game Sim Push Prob": 0.2,
        "Fit Prob": probability,
        "Book Prob": probability,
    }


def _capture_public_totals(capture_dir, poll, option, line, *, alternate=False):
    main = {
        "id": option,
        "choice": "higher",
        "status": "active",
        "raw_probability": "0.51",
        "decimal_price": "1.90",
    }
    lobby = {
        "games": [{"id": 101, "sport_id": "NBA", "scheduled_at": "2026-12-04T22:30:00Z"}],
        "appearances": [{"id": "match-appearance", "type": "Match", "match_id": 101}],
        "over_under_lines": [
            {
                "id": f"line-{option}",
                "over_under_id": "nba-total",
                "status": "active",
                "live_event": False,
                "stat_value": str(line),
                "provider_id": "udx",
                "over_under": {
                    "category": "core",
                    "has_alternates": alternate,
                    "appearance_stat": {
                        "appearance_id": "match-appearance",
                        "stat": "points",
                        "display_stat": "Points",
                    },
                },
                "options": [main],
            }
        ],
    }
    rungs = (
        (
            GameAlternateSnapshot(
                "nba-total",
                poll + pd.Timedelta(minutes=2),
                [
                    {
                        "id": "alt-line",
                        "stat_value": "224.5",
                        "options": [
                            main
                            | {"id": "alt", "raw_probability": "0.43", "decimal_price": "2.14"},
                            main | {"id": "suspended", "choice": "lower", "status": "suspended"},
                        ],
                    }
                ],
            ),
        )
        if alternate
        else ()
    )
    write_poll_capture(
        {},
        {"NBA": lobby},
        capture_dir,
        poll,
        observed_at={"lobby:NBA": poll + pd.Timedelta(seconds=20)},
        game_alternates=rungs,
    )


def test_public_replay_keeps_the_whole_last_preslate_board_at_its_own_app_prices(tmp_path):
    capture, replay = tmp_path / "capture", tmp_path / "replay"
    day = "2026-12-04"
    key = pd.MultiIndex.from_tuples([("NBA", day)], names=["League", "Date"])
    slate = pd.Series(pd.Timestamp(f"{day}T22:30:00Z"), index=key)
    initial = pd.Timestamp(f"{day} 21:50:00")
    final = pd.Timestamp(f"{day} 22:05:00")
    old = pd.DataFrame([_replay_total("NBA", day, "retired", 220.5, 0.6)])
    latest = pd.DataFrame(
        [
            _replay_total("NBA", day, "main", 222.5, 0.6),
            _replay_total("NBA", day, "alt", 224.5, 0.55),
            _replay_total("NBA", day, "suspended", 224.5, 0.4) | {"Game Outcome": "under"},
        ]
    )
    _capture_public_totals(capture, initial, "retired", 220.5)
    _capture_public_totals(capture, final, "main", 222.5, alternate=True)

    capture_app_board(old, initial, initial + pd.Timedelta(minutes=3), slate, capture, replay)
    capture_app_board(latest, final, final + pd.Timedelta(minutes=3), slate, capture, replay)
    capture_app_board(old, initial, initial + pd.Timedelta(minutes=3), slate, capture, replay)

    wrong_poll = pd.Timestamp(f"{day} 22:11:01.123456")
    _capture_public_totals(capture, wrong_poll, "retired", 220.5)
    capture_app_board(
        old,
        wrong_poll + pd.Timedelta(microseconds=1),
        wrong_poll + pd.Timedelta(minutes=3),
        slate,
        capture,
        replay,
    )

    late = pd.Timestamp(f"{day} 22:35:00")
    _capture_public_totals(capture, late, "retired", 220.5)
    capture_app_board(
        old.assign(Commence=f"{day}T23:30:00Z"),
        late,
        late + pd.Timedelta(minutes=3),
        slate + pd.Timedelta(hours=1),
        capture,
        replay,
    )

    frozen = pd.read_parquet(replay / "NBA" / f"{day}.parquet").set_index("Game Option ID")
    assert set(frozen.index) == {"main", "alt", "suspended"}
    assert frozen.loc["alt", ["Line", "Game Raw Price", "Game Display Payout"]].tolist() == [
        224.5,
        "0.43",
        "2.14",
    ]
    assert pd.to_datetime(frozen.loc["alt", "Game Price Observed At"], utc=True) == pd.Timestamp(
        f"{day}T22:07:00Z"
    )
    assert pd.isna(frozen.loc["suspended", "Game Display Payout"])


def test_replay_legs_seed_the_fit_with_each_settled_selection_of_the_captured_board(
    monkeypatch, tmp_path
):
    league, day = "NFL", "2026-12-04"
    (tmp_path / league).mkdir()
    common = {
        "Slate Start": pd.Timestamp(f"{day}T22:30:00Z"),
        "Game Published At": pd.Timestamp(f"{day}T22:18:00Z"),
        "Scored At": pd.Timestamp(f"{day}T22:14:00Z"),
        "Game Price Observed At": pd.Timestamp(f"{day}T22:15:00Z"),
        "Game Display Payout": "2.00",
        "Game Raw Price": "0.50",
    }
    offers = [
        _replay_total(league, day, "quoted", 40.5, 0.6),
        _replay_total(league, day, "quoted", 40.5, 0.6)
        | {"Game Option ID": "under", "Game Outcome": "under", "Game Raw Price": "0.55"},
        _replay_total(league, day, "lost", 45.5, 0.6) | {"Book Prob": None},
        _replay_total(league, day, "push", 45.0, 0.6) | {"Book Prob": None},
        _replay_total(league, day, "spread", -1.5, 0.6)
        | {"Book Prob": None, "Game Market": "spread", "Game Outcome": "home"},
        _replay_total(league, day, "unrecorded", 40.5, 0.6) | {"Book Prob": None},
    ]
    pd.DataFrame([common | offer for offer in offers]).to_parquet(
        tmp_path / league / f"{day}.parquet"
    )
    finals = pd.DataFrame(
        [
            (game, pd.Timestamp(day), "KC", "BUF", 24, 21)
            for game in ("quoted", "lost", "push", "spread", "unrecorded")
        ],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)
    history = pd.DataFrame(
        {
            "League": league,
            "Date": day,
            "Game ID": ["quoted", "lost", "push", "spread"],
            "Game Window": "full",
            "Game Market": ["total", "total", "total", "spread"],
            "Book Class": ["A", "B", "C", "B"],
        }
    )

    legs = replay_legs(
        tmp_path,
        {league: object()},
        (pd.Timestamp("2026-11-20"), pd.Timestamp("2026-12-10")),
        history,
    ).set_index("Game Option ID")

    assert legs.index.tolist() == ["quoted", "under", "lost", "push", "spread"]
    assert legs["Result"].tolist() == ["Over", "Under", "Under", "Push", "Over"]
    assert legs["Book Class"].tolist() == ["A", "A", "B", "C", "B"]
    assert legs["Market Level"].tolist() == ["game", "game", "game", "game", "matchup"]
    assert legs["Bet"].eq("Over").all()
    # An Underdog side's fair price is its share of its line's raw prices; a lone side has none.
    assert np.isclose(legs.loc["quoted", "Game Fair Prob"], 0.50 / 1.05)
    assert pd.isna(legs.loc["lost", "Game Fair Prob"])
    assert legs.loc["quoted", ["Game Cost", "Game Return"]].tolist() == [
        Decimal(1),
        Decimal("2.00"),
    ]


def test_public_replay_ranks_before_settlement_and_uses_the_displayed_payout(monkeypatch, tmp_path):
    league = "NFL"
    directory = tmp_path / league
    directory.mkdir()
    tie, push, pending, late = [f"2026-12-0{day}" for day in (1, 2, 3, 4)]
    older = "2026-11-21"
    boards = {
        older: [
            _replay_total(league, older, "older-win", 40.5, 0.7) | {"Game Display Payout": "3.00"}
        ],
        tie: [
            _replay_total(league, tie, "tie", 0.0, 0.6)
            | {
                "Game Market": "moneyline",
                "Game Outcome": "home",
                "Game Tie": "half",
                "Game Display Payout": "4.00",
            }
        ],
        push: [_replay_total(league, push, "push", 44.0, 0.7)],
        pending: [
            _replay_total(league, pending, "pending", 40.5, 0.85)
            | {"Game Raw Price": "0.90", "Team": "SEA", "Opponent": "ARI"},
            _replay_total(league, pending, "alternative", 41.5, 0.8)
            | {
                "Game ID": "pending",
                "Game Display Payout": "2.50",
                "Team": "SEA",
                "Opponent": "ARI",
            },
            _replay_total(league, pending, "winner", 40.5, 0.7) | {"Game Raw Price": "0.20"},
            _replay_total(league, pending, "tied-fourth", 50.5, 0.65),
            _replay_total(league, pending, "third-win", 42.5, 0.65),
            _replay_total(league, pending, "unknown-price", 50.5, 0.8)
            | {"Game Display Payout": None, "Team": "MIA", "Opponent": "ATL"},
            *[_replay_total(league, pending, f"other-{i}", 52.5 + i, 0.2) for i in range(5)],
        ],
        late: [_replay_total(league, late, "late", 40.5, 0.9)],
    }
    for date, offers in boards.items():
        seen = pd.Timestamp(f"{date}T22:24:00Z" if date == late else f"{date}T22:15:00Z")
        published = seen + pd.Timedelta(minutes=11 if date == late else 3)
        common = {
            "Slate Start": pd.Timestamp(f"{date}T22:30:00Z"),
            "Game Published At": published,
            "Scored At": seen - pd.Timedelta(minutes=1),
            "Game Price Observed At": seen,
            "Game Display Payout": "2.00",
            "Game Raw Price": "0.50",
        }
        pd.DataFrame([common | offer for offer in offers]).to_parquet(directory / f"{date}.parquet")

    sleeper = (
        pd.read_parquet(directory / f"{pending}.parquet")
        .iloc[:1]
        .assign(Platform="Sleeper", **{"Game Public Cost": "0.48"})
    )
    (directory / "Sleeper").mkdir()
    sleeper.to_parquet(directory / "Sleeper" / f"{pending}.parquet")

    finals = pd.DataFrame(
        [
            ("older-win", older, "KC", "BUF", 22, 21),
            ("tie", tie, "KC", "BUF", 21, 21),
            ("push", push, "KC", "BUF", 23, 21),
            ("winner", pending, "KC", "BUF", 22, 21),
            ("tied-fourth", pending, "KC", "BUF", 22, 21),
            ("third-win", pending, "KC", "BUF", 22, 21),
            ("unknown-price", pending, "MIA", "ATL", 22, 21),
            ("late", late, "KC", "BUF", 22, 21),
            *[(f"other-{i}", pending, "KC", "BUF", 22, 21) for i in range(5)],
        ],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    finals["date"] = pd.to_datetime(finals["date"])
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)

    score = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    model = score.loc[score["Pillar"].eq("Model")].set_index(
        ["Price Source", "Horizon", "Game Market"]
    )
    recent = model.loc["Pooled prices", "14d", "all"]
    # The three highest edges are different offers for one Thursday total.
    assert (recent["Priced Lines"], recent["Priced Markets"]) == (13, 11)
    assert (recent["Wagers"], recent["Pending"]) == (0, 2)
    assert pd.isna(recent["ROI"]) and pd.isna(recent["Brier"])
    assert model.loc[("Pooled prices", "14d", "moneyline"), "ROI"] == 1.0
    totals = model.loc["Pooled prices", "14d", "total"]
    assert (totals["Priced Lines"], totals["Priced Markets"], totals["Pending"]) == (12, 10, 1)
    accuracy = model.loc["Published forecast", "14d", "all"]
    assert accuracy["Lines"] == 11
    assert np.isclose(
        accuracy["Brier"],
        (0.3**2 + 0.35**2 + 0.65**2 + 0.8**2 + 0.48**2 + 0.56**2 + 5 * 0.2**2) / 11,
    )
    assert accuracy["Brier Low"] < accuracy["Brier"] < accuracy["Brier High"]
    assert model.loc[("Pooled prices", "3mo", "all"), "Wagers"] == 1
    assert model.loc[("Pooled prices", "3mo", "all"), "ROI"] == 2.0
    assert model.loc[("Pooled prices", "3mo", "all"), "ROI Target"] == 0.90
    assert pd.isna(model.loc[("Pooled prices", "3mo", "all"), "ROI Confidence"])

    result = ("pending", pd.Timestamp(pending), "SEA", "ARI", 20, 21)
    finals.loc[len(finals)] = result
    settled = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    recent = settled.loc[
        settled["Pillar"].eq("Model")
        & settled["Horizon"].eq("14d")
        & settled["Price Source"].eq("Pooled prices")
        & settled["Game Market"].eq("all")
    ].iloc[0]
    assert (recent["Wagers"], recent["Pending"], recent["Wager Dates"], recent["Wager Weeks"]) == (
        2,
        0,
        2,
        1,
    )
    # The 41.5 alternate lost and the moneyline won a half payout on the tie.
    assert recent["ROI"] == 0.0
    assert recent["ROI Confidence"] == 0.50
    assert recent["ROI Target"] == 0.60
    assert recent["ROI Low"] < recent["ROI"] < recent["ROI High"]


def test_sleeper_public_asks_reach_the_scorecard_without_an_order_preview(monkeypatch, tmp_path):
    league, day = "NFL", "2026-12-04"
    observed = pd.Timestamp(f"{day}T22:10:00.123Z")
    published = observed + pd.Timedelta(minutes=2)
    start = pd.Timestamp(f"{day}T22:30Z")
    slate = pd.Series({(league, day): start})
    offer = _replay_total(league, day, "fresh", 40.5, 0.6) | {
        "Platform": "Sleeper",
        "Game Raw Price": "0.41",
        "Game Tie": "loss",
        "Game Public Cost": "0.41",
        "Game Public Fair Prob": 0.4,
        "Game Fair Prob": 0.68,
        "Game Price Observed At": observed.isoformat(),
    }
    stale = offer | {
        "Game ID": "stale",
        "Game Option ID": "stale",
        "Game Price Observed At": (observed.floor("s") - pd.Timedelta(minutes=20)).isoformat(),
    }
    capture_app_board(pd.DataFrame([offer, stale]), observed, published, slate, tmp_path, tmp_path)
    underdog = offer | {
        "Platform": "Underdog",
        "Game Tie": "push",
        "Game Option ID": "different-option-id",
        "Game Display Payout": "2.00",
        "Win Prob": 0.8,
        "Sim Prob": 0.9,
        "Game Price Observed At": observed - pd.Timedelta(minutes=1),
        "Game Published At": published - pd.Timedelta(minutes=1),
        "Slate Start": start,
    }
    pd.DataFrame([underdog]).to_parquet(tmp_path / league / f"{day}.parquet")
    finals = pd.DataFrame(
        [(option, pd.Timestamp(day), "KC", "BUF", 22, 21) for option in ("fresh", "stale")],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)

    score = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    score = score.loc[score["League"].eq(league)]

    keys = ["Horizon", "Pillar", "Price Source", "Game Market"]
    assert set(score["Pillar"]) == {"Model", "Simulation"}
    assert set(score["Platform"]) == {"All apps"}
    original = score.set_index(keys)
    model = original.loc["14d", "Model", "Pooled prices", "total"]
    assert (model["Priced Lines"], model["Wagers"]) == (2, 1)
    assert np.isclose(model["ROI"], 0.59 / 0.41)
    assert pd.isna(model["ROI Low"])
    accuracy = original.loc["14d", "Model", "Published forecast", "total"]
    assert accuracy["Lines"] == 2
    assert np.isclose(accuracy["Brier"], (0.2**2 + 0.4**2) / 2)
    simulation = original.loc["14d", "Simulation", "Published forecast", "total"]
    # Sleeper's run started before the older Underdog board's only available stamp.
    assert np.isclose(simulation["Brier"], 0.4**2)
    assert original.loc[("14d", "Simulation", "Pooled prices", "total"), "Priced Lines"] == 1

    sleeper_board = tmp_path / league / "Sleeper" / f"{day}.parquet"
    pd.read_parquet(sleeper_board).assign(**{"Game Public Cost": "0.85"}).to_parquet(sleeper_board)
    repriced = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    revised = repriced.loc[repriced["League"].eq(league)].set_index(keys)
    pd.testing.assert_series_equal(original["Brier"], revised["Brier"])
    assert revised.loc[("14d", "Model", "Pooled prices", "total"), "ROI"] == 1.0


def test_game_replay_grades_an_outright_win_once_when_apps_pay_ties_differently(
    monkeypatch, tmp_path
):
    league, day = "NFL", "2026-12-04"
    board = tmp_path / league
    (board / "Sleeper").mkdir(parents=True)
    published = pd.Timestamp(f"{day}T22:12Z")
    home = _replay_total(league, day, "tied-game", 0.0, 0.75) | {
        "Game Market": "moneyline",
        "Game Outcome": "home",
        "Game Tie": "half",
        "Game Display Payout": "3.00",
        "Game Published At": published,
        "Game Price Observed At": published,
        "Slate Start": pd.Timestamp(f"{day}T22:30Z"),
    }
    pd.DataFrame([home]).to_parquet(board / f"{day}.parquet")
    sleeper = home | {
        "Platform": "Sleeper",
        "Game Tie": "loss",
        "Game Option ID": "different-price-and-payout",
        "Game Public Cost": "0.50",
        "Game Published At": published + pd.Timedelta(minutes=1),
        "Win Prob": 0.65,
        "Game Model Push Prob": 0.0,
    }
    complement = sleeper | {
        "Game Outcome": "not_home",
        "Game Tie": "win",
        "Game Option ID": "home-no",
        "Game Public Cost": "0.25",
        "Win Prob": 0.40,
        "Sim Prob": 0.40,
    }
    sleeper_file = board / "Sleeper" / f"{day}.parquet"
    pd.DataFrame([sleeper, complement]).to_parquet(sleeper_file)
    results = pd.DataFrame(
        [("tied-game", pd.Timestamp(day), "KC", "BUF", 21, 21)],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: results)

    report = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    model = report.loc[
        report["Pillar"].eq("Model")
        & report["Horizon"].eq("14d")
        & report["Game Market"].eq("moneyline")
    ].set_index("Price Source")
    assert model.loc["Published forecast", "Lines"] == 1
    assert np.isclose(model.loc["Published forecast", "Brier"], 0.60**2)
    assert model.loc["Pooled prices", "Priced Lines"] == 3
    assert model.loc["Pooled prices", "Wagers"] == 1
    assert model.loc["Pooled prices", "ROI"] == 0.5

    (board / f"{day}.parquet").unlink()
    pd.DataFrame([complement]).to_parquet(sleeper_file)
    complement_only = app_price_scorecard(tmp_path, {league: object()}, pd.Timestamp("2026-12-10"))
    accuracy = complement_only.loc[
        complement_only["Price Source"].eq("Published forecast")
        & complement_only["Horizon"].eq("14d")
    ]
    assert accuracy["Lines"].eq(1).all()
    np.testing.assert_allclose(accuracy["Brier"], 0.60**2)


def test_public_replay_ranks_weekly_edges_across_leagues_on_one_clock(monkeypatch, tmp_path):
    day = "2026-12-04"
    entries = [
        ("NFL", "stale", 0.99, 40.5, 5),
        ("NFL", "football-win", 0.80, 40.5, 12),
        ("NBA", "hoops-loss", 0.95, 230.5, 22),
        ("NBA", "hoops-win", 0.70, 210.5, 22),
        ("NBA", "hoops-fourth", 0.65, 230.5, 22),
        ("NHL", "published-late", 0.99, 1.5, 29),
    ]
    midnight = pd.Timestamp(day, tz="UTC")
    clock = midnight + pd.Timedelta(hours=22)
    schedules = {"NFL": (15, 30), "NBA": (25, 50), "NHL": (31, 45)}
    boards, finals = [], []
    for league, option, probability, line, observed in entries:
        published, start = schedules[league]
        row = _replay_total(league, day, option, line, probability)
        boards.append(
            row
            | {
                "Game Published At": clock + pd.Timedelta(minutes=published),
                "Slate Start": clock + pd.Timedelta(minutes=start),
                "Game Price Observed At": clock + pd.Timedelta(minutes=observed),
                "Game Display Payout": "2.00",
            }
        )
        score = {"NFL": (22, 21), "NBA": (113, 108), "NHL": (3, 1)}[league]
        finals.append((option, pd.Timestamp(day), row["Team"], row["Opponent"], *score))
    for league, board in pd.DataFrame(boards).groupby("League"):
        folder = tmp_path / league
        folder.mkdir()
        board.to_parquet(folder / f"{day}.parquet", index=False)
    final = pd.DataFrame(
        finals, columns=["game_id", "date", "home", "away", "home_score", "away_score"]
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: final)

    report = app_price_scorecard(
        tmp_path, dict.fromkeys(schedules, object()), pd.Timestamp("2026-12-10")
    )

    rows = report.loc[
        report["Horizon"].eq("14d")
        & report["Pillar"].eq("Model")
        & report["Price Source"].eq("Pooled prices")
        & report["Game Market"].eq("all")
    ].set_index("League")
    shared = rows.loc["All leagues"]
    assert (shared["Priced Lines"], shared["Wagers"]) == (4, 1)
    assert shared["ROI"] == -1
    assert rows.loc["NFL", "Priced Lines"] == 2
    assert rows.loc["NHL", "Priced Lines"] == 1

    path = tmp_path / "NHL" / f"{day}.parquet"
    after_start = pd.read_parquet(path).assign(
        **{"Game Published At": clock + pd.Timedelta(minutes=46)}
    )
    after_start.to_parquet(path, index=False)
    late = app_price_scorecard(tmp_path, {"NHL": object()}, pd.Timestamp("2026-12-10"))
    assert late.empty


def test_shared_public_poll_stays_available_after_a_later_league_board_refresh(
    monkeypatch, tmp_path
):
    day = "2026-12-04"
    clock = pd.Timestamp(f"{day}T22:00:00Z")
    starts = pd.Series(
        {
            ("NFL", day): clock + pd.Timedelta(minutes=30),
            ("NBA", day): clock + pd.Timedelta(minutes=50),
        }
    )
    original = [
        _replay_total("NFL", day, "early", 40.5, 0.75),
        _replay_total("NBA", day, "late", 210.5, 0.80),
    ]
    for offers, minute in ((original, 20), ([original[1] | {"Line": 250.5}], 41)):
        seen = clock + pd.Timedelta(minutes=minute)
        rows = [
            row
            | {
                "Platform": "Sleeper",
                "Game Price Observed At": seen.isoformat(),
                "Game Public Cost": "0.50",
            }
            for row in offers
        ]
        capture_app_board(
            pd.DataFrame(rows), seen, seen + pd.Timedelta(minutes=1), starts, tmp_path, tmp_path
        )
    finals = pd.DataFrame(
        [
            ("early", pd.Timestamp(day), "KC", "BUF", 22, 21),
            ("late", pd.Timestamp(day), "BOS", "NYK", 113, 108),
        ],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)

    report = app_price_scorecard(
        tmp_path, {"NFL": object(), "NBA": object()}, pd.Timestamp("2026-12-10")
    )

    model = report.loc[
        report["Horizon"].eq("14d")
        & report["Pillar"].eq("Model")
        & report["Price Source"].eq("Pooled prices")
        & report["Game Market"].eq("all")
    ].set_index("League")
    assert model.loc["NBA", "ROI"] == -1
    assert model.loc["All leagues", "Wagers"] == 1
    assert model.loc["All leagues", "ROI"] == 1


def test_game_replay_pools_posted_and_display_prices(monkeypatch, tmp_path):
    league, first, second = "NFL", "2026-12-04", "2026-12-05"
    directory = tmp_path / league
    directory.mkdir()
    public = _replay_total(league, first, "display", 40.5, 0.8) | {
        "Game Price Observed At": pd.Timestamp(f"{first}T22:10Z"),
        "Game Published At": pd.Timestamp(f"{first}T22:20Z"),
        "Slate Start": pd.Timestamp(f"{first}T22:30Z"),
        "Game Display Payout": "2.00",
    }
    pd.DataFrame([public]).to_parquet(directory / f"{first}.parquet")
    as_of = pd.Timestamp("2026-12-10")
    assert captured_slate_starts(tmp_path, [league], as_of).to_dict() == {
        (league, first): public["Slate Start"]
    }
    finals = pd.DataFrame(
        [("display", pd.Timestamp(first), "KC", "BUF", 22, 21)],
        columns=["game_id", "date", "home", "away", "home_score", "away_score"],
    )
    monkeypatch.setattr(game_scores, "completed_games", lambda _stats: finals)

    posted = [
        ("Underdog", first, "display", "22:20", "0.20", "1.00", "win"),
        ("Underdog", first, "available", "22:20", "0.72", "1.62", "win"),
        ("Underdog", first, "break-even", "22:20", "0.44", "1.00", "loss"),
        ("Underdog", first, "superseded", "22:15", "0.40", "1.62", "win"),
        ("Underdog", first, "after-official-start", "22:31", "0.40", "1.00", "loss"),
        ("Underdog", first, "half-top", "22:20", "0.30", "1.00", "win"),
        ("Underdog", first, "half-second", "22:20", "0.35", "1.00", "loss"),
        ("Underdog", first, "half-third", "22:20", "0.40", "1.00", "win"),
        ("Sleeper", first, "other-app-clock", "22:00", "0.51", "1.02", "loss"),
        ("Sleeper", first, "stale", "21:40", "0.40", "1.00", "win"),
        ("Sleeper", second, "pending", "22:00", "0.51", "1.02", None),
        ("Sleeper", second, "after-known-start", "22:20", "0.40", "1.00", "loss"),
        ("Sleeper", second, "earliest-unquoted", None, None, None, None),
    ]
    history = pd.DataFrame(
        [
            _replay_total(league, day, option, 40.5, 0.44 if option == "break-even" else 0.8)
            | {
                "Platform": platform,
                "Game ID": "available" if option in {"superseded", "half-top"} else option,
                "Game Window": "1h" if option.startswith("half-") or option == "stale" else "full",
                "Commence": f"{day}T{('22:15' if posted_at is None else '23:30')}:00Z",
                # One run scored every line; its boards posted each price at its own time.
                "Scored At": pd.Timestamp(f"{day}T21:30Z"),
                "Game Published At": f"{day}T{posted_at or '21:30'}:00Z",
                "Game Cost": cost,
                "Game Return": payout,
                "Game Fair Prob": 0.5,
                "Game Result": outcome,
            }
            for platform, day, option, posted_at, cost, payout, outcome in posted
        ]
    )
    scores = app_price_scorecard(tmp_path, {league: object()}, as_of, history=history)
    recent = scores.loc[scores["Horizon"].eq("14d") & scores["Game Market"].eq("all")].set_index(
        ["Pillar", "Game Window", "Price Source"]
    )
    full = recent.loc["Model", "full", "Pooled prices"]
    assert (full["Priced Lines"], full["Wagers"], full["Pending"]) == (5, 1, 0)
    assert full["ROI"] == 4.0
    assert pd.isna(full["Brier"])
    accuracy = recent.loc["Model", "full", "Published forecast"]
    # The two lines published after their start were never a pregame forecast.
    assert accuracy["Lines"] == 4
    assert np.isclose(accuracy["Brier"], (2 * 0.2**2 + 0.44**2 + 0.8**2) / 4)
    combined = recent.loc["Simulation", "all", "Pooled prices"]
    assert (combined["Priced Lines"], combined["Priced Markets"]) == (8, 8)
    assert (combined["Wagers"], combined["Pending"]) == (1, 0)
    assert combined["ROI"] == 4.0
    assert np.isclose(recent.loc[("Simulation", "1h", "Pooled prices"), "ROI"], 1 / 0.30 - 1)


def test_replay_uses_one_simulation_run_across_apps_windows_and_markets(tmp_path):
    day = "2026-12-04"
    clock = pd.Timestamp(f"{day}T21:00Z")

    def offer(option, run, published, window, line, probability, result, cost):
        return _replay_total("NFL", day, option, line, probability) | {
            "Game ID": "KC-BUF",
            "Game Window": window,
            "Scored At": clock + pd.Timedelta(minutes=run),
            "Game Published At": clock + pd.Timedelta(minutes=published),
            "Game Cost": cost,
            "Game Return": "1.00",
            "Game Result": result,
        }

    history = pd.DataFrame(
        [
            offer("initial", 0, 15, "full", 40.5, 0.8, None, None),
            offer("first-half", 0, 20, "1h", 20.5, 0.7, "win", "0.50") | {"Platform": "Sleeper"},
            offer("new-price", 10, 25, "full", 40.5, 0.1, "win", "0.40"),
            offer("new-line", 10, 26, "1h", 21.5, 0.9, "loss", "0.10"),
            offer("new-market", 10, 26, "full", -1.5, 0.9, "loss", "0.10")
            | {"Game Market": "spread", "Game Outcome": "home"},
        ]
    )
    report = app_price_scorecard(
        tmp_path, {"NFL": object()}, pd.Timestamp("2026-12-10"), history=history
    )
    pooled = report.loc[
        report["Horizon"].eq("14d")
        & report["Game Window"].eq("all")
        & report["Game Market"].eq("all")
    ].set_index(["Pillar", "Price Source"])
    accuracy = pooled.loc["Simulation", "Published forecast"]
    assert accuracy["Lines"] == 2
    assert np.isclose(accuracy["Brier"], (0.2**2 + 0.3**2) / 2)
    returns = pooled.loc["Simulation", "Pooled prices"]
    assert (returns["Priced Lines"], returns["Wagers"], returns["ROI"]) == (2, 1, 1.5)
    assert pooled.loc[("Model", "Published forecast"), "Lines"] == 4
    assert pooled.loc[("Model", "Pooled prices"), "ROI"] == -1


def test_references_pair_same_book_polls_before_the_decision_or_tip(monkeypatch, tmp_path):
    monkeypatch.setattr(game_inputs, "LEAGUES_DIR", tmp_path)
    day = pd.Timestamp("2026-11-01")
    tip = day + pd.Timedelta(hours=19)
    now = tip - pd.Timedelta(hours=1)
    games = pd.DataFrame(
        {
            "date": day,
            "game_id": ["a", "b"],
            "home": "LAR",
            "away": "BUF",
            "Commence": [tip, now - pd.Timedelta(minutes=2)],
        },
        index=[9, 5],
    )
    quotes = []
    for book, minutes, home, away in (
        ("fanduel", -4, 25, 19),
        ("draftkings", -3, 24, 20),
        ("betmgm", -1, 28, 18),
        ("fanduel", 0, 30, 30),
        ("draftkings", 1, 30, 30),
        ("betmgm", 60, 30, 30),
    ):
        for entity, value in (("LA", home), ("BUF", away)):
            quotes.append((day, entity, book, value, now + pd.Timedelta(minutes=minutes)))
    frame = pd.DataFrame(quotes, columns=["game_date", "entity", "book", "ev", "observed_at"])
    monkeypatch.setattr(game_inputs, "archive", SimpleNamespace(get_team_quotes=lambda *_: frame))
    paired = game_inputs.game_references("NFL", games, now)
    assert tuple(paired.loc[9, ["total", "margin", "books"]]) == (44, 6, 3)
    assert paired.loc[5].isna().all()
    assert game_inputs.game_references("NFL", games).at[9, "total"] == 60
