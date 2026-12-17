"""Dashboard rank audit includes only actionable contracts and the original side."""

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.scripts.entry_audit import legacy_flex, main, user_days
from sportstradamus.scripts.entry_ranking import captured_top_five, top_five
from sportstradamus.strategies import _ledger_bankroll, entry_boards
from tests.golden.test_ledger import DATE, _offer_row


def test_a_pending_player_and_two_game_lines_consume_two_slots():
    day = "2026-12-10"
    record = {
        "League": "NBA",
        "Player": "A",
        "Market": "PTS",
        "Date": day,
        "Game ID": "",
        "Team": "BOS",
        "Opponent": "MIA",
        "Boost": 1.0,
        "Line": 2.5,
        "Market Level": "player",
        "Bet": "Over",
        "Platform": "Underdog",
        "Fit Prob": 0.6,
        "Win Prob": 0.6,
        "Model Version": "test",
        "Book Prob": 0.55,
        "Book Class": "A",
        "Sim Prob": 0.61,
        "Payout Over": 1.83,
        "Payout Under": 1.83,
        "Scored At": pd.Timestamp(day),
    }
    game = record | {
        "Player": "BOS",
        "Market Level": "matchup",
        "Game Market": "total",
        "Game Outcome": "over",
        "Game ID": "123",
        "Game Tie": "push",
        "Push Prob": 0,
        "Game Window": "full",
        "Game Quote At": "2026-12-10T18:02:00Z",
        "Game Published At": "2026-12-10T18:01:00Z",
        "Commence": "2026-12-10T19:00:00Z",
        "Game Fair Prob": 0.52,
        "Game Cost": ".40",
        "Game Return": "1",
        "Game Result": "win",
    }
    offers = pd.DataFrame(
        [
            record,
            record | {"Line": 3.5, "Actual": 4, "Fit Prob": 0.56},
            game,
            game | {"Line": 5.5, "Fit Prob": 0.5},
            game | {"Game ID": "late", "Game Quote At": "2026-12-10T19:01:00Z"},
        ]
    )
    picks = top_five(offers, 2)
    assert picks.subject.tolist() == ["game/123", "player/A"]
    assert picks.unit.iloc[0] == 1.5
    assert pd.isna(picks.unit.iloc[1])
    by_gap = top_five(offers, 2, by_gap=True)
    assert by_gap.subject.tolist() == ["player/A", "game/123"]
    assert by_gap.gap.tolist() == pytest.approx([0.1, 0.08])


def test_user_day_score_includes_idle_dates_and_excludes_the_optimizer():
    results = pd.DataFrame(
        [
            (day, strategy, entries, settled, profit)
            for day, paths in [
                ("2026-12-01", [(3, 2, 1), (2, 1, -1), (1, 1, 1.5), (3, 3, 9)]),
                ("2026-12-02", [(0, 0, 0)] * 4),
            ]
            for strategy, (entries, settled, profit) in zip(
                ("exploratory", "probability", "value", "strongest"), paths, strict=True
            )
        ],
        columns=["day", "strategy", "entries", "graded", "profit"],
    )
    score = user_days(results.assign(estimated=0, expected=results.graded * 0.15))
    assert score["settled net/day"] == pytest.approx(0.25)
    assert score["predicted/day"] == pytest.approx(0.1)
    assert score["net minus forecast/day"] == pytest.approx(0.15)
    assert (score["gap low"], score["gap high"]) == pytest.approx((0, 0.3))
    assert score["net/day if pending lose"] == pytest.approx(-1 / 12)
    assert (score["stress low"], score["stress high"]) == pytest.approx((-1 / 6, 0))
    assert score["2+"] == pytest.approx(1 / 3)
    assert score["3"] == pytest.approx(1 / 6)
    assert (score["2+ low"], score["2+ high"]) == pytest.approx((0, 2 / 3))
    assert (score["3 low"], score["3 high"]) == pytest.approx((0, 1 / 3))
    assert score["2+ graded"] == pytest.approx(1 / 6)
    assert score["3 graded"] == 0
    assert score.pending == pytest.approx(2 / 3)
    assert (score.low, score.high) == pytest.approx((0, 0.5))


def test_legacy_flex_requires_both_sides_before_commitment(tmp_path):
    day = "2026-12-10"
    record = {
        "platform": "Sleeper",
        "policy_version": "policy_v5",
        "persona": "safe",
        "replicate_id": 0,
        "id": "id",
        "contest_variant": "flex",
        "pair_modifier": 1.0,
        "committed_at": day + "T18:00Z",
        "date": day,
    }
    legs = [
        {
            "date": day,
            "league": "NBA",
            "player": name,
            "stat": "PTS",
            "line": 10.5,
            "bet": "Over",
            "boost": 1.9,
            "fit_prob": 0.58,
        }
        for name in "ABCDE"
    ]
    folder = tmp_path / "entries"
    folder.mkdir()
    (folder / f"{day}.jsonl").write_text(json.dumps(record | {"canonical_legs": legs}) + "\n")
    pd.DataFrame([record | {"misses": 1, "pushes": 0, "realized_multiplier": 0}]).to_parquet(
        tmp_path / "settled_entries.parquet"
    )
    rows = (
        pd.DataFrame(legs)
        .rename(columns=lambda key: key.title().replace("_", " "))
        .rename(columns={"Stat": "Market"})
    )
    rows["Platform"] = "Sleeper"
    rows["Scored At"] = day + "T17:00Z"
    rows["Payout Under"] = rows["Payout Over"] = 1.9
    assert legacy_flex(rows, tmp_path).estimate.iloc[0] > 0
    rows.loc[0, "Scored At"] = day + "T19:00Z"
    assert pd.isna(legacy_flex(rows, tmp_path).estimate.iloc[0])


def test_audit_reports_unevaluated_board_without_retained_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    monkeypatch.setattr(_ledger_bankroll, "SETTLED_ENTRIES_PATH", tmp_path / "empty.parquet")
    history = tmp_path / "history.parquet"
    frame = pd.DataFrame([_published_player("A", 0.5)])
    stamp = pd.Timestamp(DATE) + pd.Timedelta(hours=14)
    entry_boards.capture_board(frame, [], stamp, stamp)
    frame.iloc[:0].to_parquet(history)
    result = CliRunner().invoke(main, [str(history), "--since", str(DATE), "--until", str(DATE)])
    assert result.exit_code == 0, result.exception
    assert "Paper passes on 0 of 1 eligible Boards" in result.output
    assert "Captured Board gaps to fair app prices over 1 active" in result.output
    assert "First five in time order" in result.output
    assert "forecast/active day" in result.output
    assert "Forward paper" not in result.output


def _published_player(name, prob):
    return _offer_row(name, "BOS/MIA", fit_prob=prob) | {
        "Stat": "Rebounds",
        "Commence": "2026-07-12T21:00:00Z",
        "Boost_Over": 1.82,
        "Boost_Under": 1.82,
        "Book Prob": 0.55,
        "Model Version": "test",
        "Book Class": "A",
        "Sim Prob": 0.61,
    }


def test_captured_gap_order_locks_pending_slots_and_uses_only_published_prices(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(entry_boards, "ENTRY_BOARDS_DIR", tmp_path)
    stamp = pd.Timestamp(DATE) + pd.Timedelta(hours=14)
    first = [_published_player(c, 0.60 + i / 100) for i, c in enumerate("ABCDE")]
    game = _published_player("BOS", 0.70) | {
        "Market Level": "matchup",
        "Game Market": "total",
        "Game Outcome": "over",
        "Game Window": "full",
        "Game ID": "123",
        "Game Tie": "push",
        "Game Quote At": "2026-07-12T13:59:00Z",
        "Game Fair Prob": 0.53,
        "Game Cost": "0.40",
        "Game Return": "1",
        "Market": "total",
        "Line": 211.5,
    }
    offers = [
        *first,
        game,
        game | {"Line": 212.5, "Fit Prob": 0.69},
        game | {"Game ID": "stale", "Game Quote At": "2026-07-12T13:00:00Z", "Fit Prob": 0.99},
        game | {"Game ID": "future", "Game Quote At": "2026-07-12T14:01:00Z", "Fit Prob": 0.98},
        _published_player("No gap", 0.65) | {"Boost_Over": 1.3, "Boost_Under": 3.0},
    ]
    entry_boards.capture_board(pd.DataFrame(offers), [], stamp, stamp)
    later = stamp + pd.Timedelta(hours=1)
    entry_boards.capture_board(
        pd.DataFrame(
            [
                _published_player("C", 0.83) | {"Platform": "Sleeper", "Boost": 1.9, "Line": 6.5},
                _published_player("F", 0.78),
                _published_player("G", 0.76),
            ]
        ),
        [],
        later,
        later,
    )
    history = pd.DataFrame(
        [
            first[2] | {"Actual": 6, "Fit Prob": 0.1},
            game | {"Game Result": "win", "Game Cost": "0.75"},
            game | {"Line": 212.5, "Game Result": "loss"},
        ]
    )
    peak, locked = captured_top_five(history, [str(DATE)])
    assert locked.subject.tolist() == ["game/123", "player/E", "player/D", "player/C", "player/B"]
    assert peak.subject.tolist() == ["player/C", "player/F", "player/G", "game/123", "player/E"]
    assert locked.unit.isna().sum() == 3
    assert locked.unit.iloc[0] == 1.5
    assert locked.unit.iloc[3] > 0
    assert peak.unit.iloc[0] == -1
    assert peak.gap.iloc[0] == pytest.approx(0.33)
