"""Dashboard rank audit includes only actionable contracts and the original side."""

import json

import pandas as pd

from sportstradamus.scripts.entry_audit import legacy_flex, top_five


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
