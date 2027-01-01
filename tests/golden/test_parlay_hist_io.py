"""Parlay history and user slips on disk, their legs, and how they settle.

``parlay_hist`` is one parquet per game date (the single file it replaced was rewritten
whole every slot): the partition round trip, upsert dedup, the legacy file kept out of a
``days`` read, and the narrowed write-back. The user-slips store upserts by ``slip_id``;
nightly grades it and moves each settled slip to an archive that replaces by ``slip_id``.
``analysis.check_bet`` grades a parlay row (a push skips the leg). The structured-leg schema is
what both stores hold.
Combo specs weigh the DFS platforms' published scoring tables, never the stored gamelog
columns: MLB's ``hitByPitch`` never populates, so those would pin a biased truth.
"""

from __future__ import annotations

import warnings
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from sportstradamus import nightly
from sportstradamus.analysis import check_bet
from sportstradamus.helpers import combo_props, io
from sportstradamus.leg_schema import LEG_FIELDS, build_leg, is_priced
from sportstradamus.stats.mlb import (
    FANTASY_HBP_WEIGHTS,
    FANTASY_HIT_TYPE_WEIGHTS,
    LEAGUE_HIT_SHARES,
    StatsMLB,
)
from sportstradamus.stats.nba import NBA_FANTASY_WEIGHTS, StatsNBA
from sportstradamus.stats.nfl import (
    StatsNFL,
)
from sportstradamus.stats.nhl import StatsNHL
from sportstradamus.stats.wnba import StatsWNBA


def _patch_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "PARLAY_HIST_PATH", tmp_path / "parlay_hist.parquet")
    monkeypatch.setattr(io, "PARLAY_HIST_DIR", tmp_path / "parlay_hist")


def _parlays(rows):
    return pd.DataFrame(
        [
            {
                "Game": game,
                "Date": day,
                "League": "MLB",
                "Platform": "Underdog",
                "Model EV": model_ev,
                "Market EV": market_ev,
                "legs": [{"Player": "Player A", "Market": "PTS"}],
                "Leg Probs": (0.55, 0.60),
                "Legs Resolved": resolved,
                "Misses": None,
            }
            for game, day, model_ev, market_ev, resolved in rows
        ]
    )


def test_full_write_partitions_by_date_and_round_trips(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    df = _parlays(
        [
            ("BOS/NYY", "2026-08-01", 1.10, 1.00, 3.0),
            ("LAD/SD", "2026-08-02", 1.20, 1.05, None),
        ]
    )
    io.write_parlay_hist(df)

    assert (tmp_path / "parlay_hist" / "2026-08-01.parquet").is_file()
    assert (tmp_path / "parlay_hist" / "2026-08-02.parquet").is_file()
    back = io.read_parlay_hist()
    assert len(back) == 2
    assert tuple(back["Leg Probs"].iloc[0]) == (0.55, 0.60)
    assert back.loc[back["Date"] == "2026-08-01", "Game"].iloc[0] == "BOS/NYY"


def test_a_projected_read_is_blank_where_a_day_file_predates_the_column(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    old = _parlays([("BOS/NYY", "2026-08-01", 1.10, 1.00, 3.0)])
    new = _parlays([("LAD/SD", "2026-08-02", 1.20, 1.05, 2.0)]).assign(EV=0.95)
    io.upsert_parlay_hist(old, dedup_subset=["Model EV"])
    io.upsert_parlay_hist(new, dedup_subset=["Model EV"])

    back = io.read_parlay_hist(columns=["Date", "EV"]).set_index("Date")["EV"]
    assert back["2026-08-02"] == 0.95
    assert pd.isna(back["2026-08-01"])


def test_upsert_merges_day_and_new_row_wins_dedup_collision(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    io.write_parlay_hist(
        _parlays(
            [
                ("BOS/NYY", "2026-08-01", 1.10, 1.00, 3.0),
                ("LAD/SD", "2026-08-01", 1.20, 1.05, 2.0),
            ]
        )
    )
    io.upsert_parlay_hist(
        _parlays(
            [
                ("CHC/STL", "2026-08-01", 1.10, 1.00, None),
                ("MIN/DET", "2026-08-02", 1.30, 1.15, None),
            ]
        ),
        dedup_subset=["Model EV", "Market EV"],
    )

    back = io.read_parlay_hist()
    day1 = back.loc[back["Date"] == "2026-08-01"]
    assert len(day1) == 2
    # (1.10, 1.00) collided: the fresh CHC/STL row replaced the resolved BOS/NYY one.
    assert set(day1["Game"]) == {"CHC/STL", "LAD/SD"}
    assert back.loc[back["Date"] == "2026-08-02", "Game"].tolist() == ["MIN/DET"]


def test_full_write_drops_days_absent_from_frame(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    io.write_parlay_hist(_parlays([("BOS/NYY", "2026-08-01", 1.10, 1.00, None)]))
    io.write_parlay_hist(_parlays([("LAD/SD", "2026-08-02", 1.20, 1.05, None)]))
    assert not (tmp_path / "parlay_hist" / "2026-08-01.parquet").exists()
    assert io.read_parlay_hist()["Date"].tolist() == ["2026-08-02"]


def test_upsert_retention_prunes_old_day_files(tmp_path, monkeypatch):
    _patch_paths(tmp_path, monkeypatch)
    today = pd.Timestamp.today().date()
    old_day = str(today - pd.Timedelta(days=400))
    recent_day = str(today)
    io.write_parlay_hist(
        _parlays(
            [
                ("BOS/NYY", old_day, 1.10, 1.00, 3.0),
                ("LAD/SD", recent_day, 1.20, 1.05, None),
            ]
        )
    )
    io.upsert_parlay_hist(
        _parlays([("CHC/STL", recent_day, 1.30, 1.15, None)]),
        dedup_subset=["Model EV", "Market EV"],
    )
    assert io.trim_parlay_hist(365) == 1
    assert not (tmp_path / "parlay_hist" / f"{old_day}.parquet").exists()
    assert set(io.read_parlay_hist()["Date"]) == {recent_day}


def test_blank_rows_never_change_a_settled_column_s_type(tmp_path, monkeypatch):
    """Fresh parlays carry ``None`` where a settled day holds numbers. Stacked either way,
    on the day file or across days on a read, the column keeps the numbers' type, and pandas
    has nothing to warn about."""
    _patch_paths(tmp_path, monkeypatch)
    settled = _parlays([("BOS/NYY", "2026-08-01", 1.10, 1.00, 3.0)]).assign(Misses=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        io.write_parlay_hist(settled)
        io.upsert_parlay_hist(
            _parlays([("LAD/SD", "2026-08-01", 1.20, 1.05, None)]), dedup_subset=["Model EV"]
        )
        io.upsert_parlay_hist(
            _parlays([("CHC/STL", "2026-08-02", 1.30, 1.15, None)]), dedup_subset=["Model EV"]
        )
        back = io.read_parlay_hist()

    stored = {
        day: pq.read_schema(tmp_path / "parlay_hist" / f"{day}.parquet")
        for day in ("2026-08-01", "2026-08-02")
    }
    for column in ("Legs Resolved", "Misses"):
        assert str(stored["2026-08-01"].field(column).type) == "double"
        assert str(stored["2026-08-02"].field(column).type) == "null"
        assert back[column].dtype == "float64"
    assert back.set_index("Game")["Legs Resolved"].to_dict() == pytest.approx(
        {"LAD/SD": np.nan, "BOS/NYY": 3.0, "CHC/STL": np.nan}, nan_ok=True
    )


def test_days_read_skips_the_legacy_single_file(tmp_path, monkeypatch):
    """A ``days`` read is the sole source for the write-back, so the un-partitioned
    legacy file must not leak other dates into it."""
    _patch_paths(tmp_path, monkeypatch)
    io.write_parlay_hist(_parlays([("LAD/SD", "2026-08-02", 1.20, 1.05, None)]))
    _parlays([("OLD/GAME", "2025-01-01", 1.40, 1.20, None)]).to_parquet(
        io.PARLAY_HIST_PATH, index=False
    )
    assert set(io.read_parlay_hist(days=["2026-08-02"])["Date"]) == {"2026-08-02"}


def test_resolving_one_day_keeps_that_day_s_already_resolved_rows(tmp_path, monkeypatch):
    """The narrowed read loads whole partitions: a day's settled rows must survive
    the write-back, not be dropped because only pending rows were graded."""
    _patch_paths(tmp_path, monkeypatch)
    io.write_parlay_hist(
        _parlays(
            [
                ("BOS/NYY", "2026-08-02", 1.10, 1.00, 3.0),
                ("LAD/SD", "2026-08-02", 1.20, 1.05, None),
                ("CHC/STL", "2026-08-05", 1.30, 1.15, 2.0),
            ]
        )
    )
    day = io.read_parlay_hist(days=["2026-08-02"])
    day.loc[day["Legs Resolved"].isna(), ["Legs Resolved", "Misses"]] = [(4.0, 0)]
    io.write_parlay_hist(day, days=["2026-08-02"])

    back = io.read_parlay_hist()
    assert len(back) == 3
    assert not back["Legs Resolved"].isna().any()
    assert sorted(back.loc[back["Date"] == "2026-08-02", "Legs Resolved"]) == [3.0, 4.0]


def _row(slip_id, builder_type="constellation", stake=Decimal("5.00")):
    return {
        "slip_id": slip_id,
        "saved_at": "2026-06-12T10:00:00",
        "builder_type": builder_type,
        "platform": "Underdog",
        "legs": [
            {
                "player": "A. Wilson",
                "bet": "Over",
                "line": 23.5,
                "market": "PTS",
                "league": "WNBA",
                "game": "LV",
                "date": "2026-06-12",
            }
        ],
        "stake": stake,
        "status": "pending",
    }


def _patch_path(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")


def test_upsert_appends_then_replaces_in_place(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    io.upsert_user_slip(_row("s1"))
    io.upsert_user_slip(_row("s2", stake=Decimal("7.00")))
    assert len(io.read_user_slips()) == 2

    io.upsert_user_slip(_row("s1", stake=Decimal("9.00")))  # same slip_id → replace, not append
    df = io.read_user_slips()
    assert len(df) == 2
    assert df.loc[df["slip_id"] == "s1", "stake"].iloc[0] == Decimal("9.00")


def test_both_builder_types_round_trip(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    io.upsert_user_slip(_row("c1", builder_type="constellation"))
    io.upsert_user_slip(_row("s1", builder_type="simple"))
    df = io.read_user_slips()
    assert set(df["builder_type"]) == {"constellation", "simple"}
    legs = df.loc[df["slip_id"] == "c1", "legs"].iloc[0]
    assert legs[0]["league"] == "WNBA"


def test_delete_removes_one_slip_and_no_ops_when_absent(tmp_path, monkeypatch):
    _patch_path(tmp_path, monkeypatch)
    io.upsert_user_slip(_row("s1"))
    io.upsert_user_slip(_row("s2"))
    io.delete_user_slip("s1")
    remaining = io.read_user_slips()
    assert list(remaining["slip_id"]) == ["s2"]
    io.delete_user_slip("ghost")  # absent id is a no-op, not an error
    assert list(io.read_user_slips()["slip_id"]) == ["s2"]


def test_archive_appends_settled_slips_and_replaces_a_rearchived_one(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        io.archive_settled_slips(pd.DataFrame([_row("s1"), _row("s2")]))
        io.archive_settled_slips(pd.DataFrame([_row("s1", stake=Decimal("9.00")), _row("s3")]))
        archive = io.read_settled_slips().set_index("slip_id")
        assert sorted(archive.index) == ["s1", "s2", "s3"]
        assert archive.loc["s1", "stake"] == Decimal("9.00")
        # A slip saved before a column existed carries it blank beside archived values.
        io.archive_settled_slips(pd.DataFrame([{**_row("s4"), "payout_realized": 3.0}]))
        io.archive_settled_slips(pd.DataFrame([{**_row("s5"), "payout_realized": None}]))
    archive = io.read_settled_slips().set_index("slip_id")
    assert sorted(archive.index) == ["s1", "s2", "s3", "s4", "s5"]
    assert archive["payout_realized"].dtype == "float64"
    assert archive.loc["s4", "payout_realized"] == 3.0


def _column_types(path) -> dict[str, str]:
    return {field.name: str(field.type) for field in pq.read_schema(path)}


def test_slip_money_is_kept_to_the_cent_and_a_float_file_reads_and_converts(tmp_path, monkeypatch):
    """Bankroll and stake are dollars and cents. A file from before they were holds them as
    floats: it reads as the same amounts, and the first save or archive rewrites those two
    columns as decimals and leaves every other column's type as it was."""
    monkeypatch.setattr(io, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")
    monkeypatch.setattr(io, "USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet")
    floats = {"bankroll": "double", "stake": "double"}
    cents = {"bankroll": "decimal128(12, 2)", "stake": "decimal128(12, 2)"}
    for path, slip_id in ((io.USER_SLIPS_PATH, "s1"), (io.USER_SLIPS_SETTLED_PATH, "old")):
        old = _row(slip_id, stake=12.5) | {"bankroll": 1000.0, "ev": 1.2}
        pd.DataFrame([old]).to_parquet(path, index=False)
    before = _column_types(io.USER_SLIPS_PATH)
    assert before == before | floats

    read = io.read_user_slips()
    assert [str(read[col].iloc[0]) for col in floats] == ["1000.00", "12.50"]

    unpriced = _row("s2", stake=Decimal("0")) | {"bankroll": Decimal("2500.5"), "ev": None}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        io.upsert_user_slip(unpriced)
    assert _column_types(io.USER_SLIPS_PATH) == before | cents
    saved = io.read_user_slips()
    assert [str(amount) for amount in saved["bankroll"]] == ["1000.00", "2500.50"]
    assert [str(amount) for amount in saved["stake"]] == ["12.50", "0.00"]

    io.archive_settled_slips(saved)
    assert _column_types(io.USER_SLIPS_SETTLED_PATH) == before | cents
    assert [str(amount) for amount in io.read_settled_slips()["stake"]] == [
        "12.50",
        "12.50",
        "0.00",
    ]


_GAMELOG = pd.DataFrame(
    [
        {"DATE": "2026-06-10", "TEAM": "LV", "PLAYER": "A. Wilson", "PTS": 30, "AST": 3, "FG3M": 1},
        {"DATE": "2026-06-10", "TEAM": "LV", "PLAYER": "J. Young", "PTS": 12, "AST": 2, "FG3M": 4},
        {"DATE": "2026-06-10", "TEAM": "IND", "PLAYER": "C. Clark", "PTS": 20, "AST": 6, "FG3M": 3},
    ]
)


class _StubStats:
    """The minimal ``Stats`` surface grading reads: a gamelog + its column map."""

    def __init__(self, gamelog):
        self.gamelog = gamelog
        self.log_strings = {"date": "DATE", "team": "TEAM", "player": "PLAYER"}


def _slip(slip_id, play_type, legs, date="2026-06-10"):
    return {
        "slip_id": slip_id,
        "platform": "Underdog",
        "play_type": play_type,
        "payout_multiplier": 3.0,
        "status": "pending",
        "legs": [
            {
                "player": p,
                "bet": b,
                "line": ln,
                "stat": stat_key,
                "league": "WNBA",
                "game": g,
                "date": date,
            }
            for p, b, ln, stat_key, g in legs
        ],
    }


def test_resolve_grades_power_flex_and_skips_unplayed(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")
    monkeypatch.setattr(io, "USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet")
    stats = {"WNBA": _StubStats(_GAMELOG)}

    slips = pd.DataFrame(
        [
            _slip(
                "won",
                "Power",
                [("A. Wilson", "Over", 23.5, "PTS", "LV"), ("C. Clark", "Over", 4.5, "AST", "IND")],
            ),
            _slip(
                "lost",
                "Power",
                [("A. Wilson", "Over", 23.5, "PTS", "LV"), ("C. Clark", "Over", 7.5, "AST", "IND")],
            ),
            _slip(
                "partial",
                "Flex",
                [
                    ("A. Wilson", "Over", 23.5, "PTS", "LV"),
                    ("A. Wilson", "Over", 2.5, "AST", "LV"),
                    ("J. Young", "Over", 3.5, "FG3M", "LV"),
                    ("C. Clark", "Over", 7.5, "AST", "IND"),
                ],
            ),
            _slip(
                "unplayed",
                "Power",
                [("A. Wilson", "Over", 23.5, "PTS", "MIN")],
                date=date.today().isoformat(),
            ),
        ]
    )
    io.write_user_slips(slips)

    graded, _ = nightly.resolve_user_slips(stats, history_only=False)
    assert graded == 3  # the unplayed slip is skipped, not graded

    out = io.read_settled_slips().set_index("slip_id")
    assert out.loc["won", "status"] == "won" and out.loc["won", "legs_hit"] == 2
    assert out.loc["lost", "status"] == "lost"
    assert out.loc["partial", "status"] == "partial" and out.loc["partial", "legs_hit"] == 3
    assert io.read_user_slips()["status"].tolist() == ["pending"]


class _FakeStats:
    def __init__(self, gamelog: pd.DataFrame, log_strings: dict[str, str]) -> None:
        self.gamelog = gamelog
        self.log_strings = log_strings


_LS = {"date": "GAME_DATE", "player": "PLAYER_NAME", "team": "TEAM_ABBREVIATION"}


def _nba_stats() -> dict[str, _FakeStats]:
    gamelog = pd.DataFrame(
        {
            "GAME_DATE": ["2025-01-15"] * 3,
            "PLAYER_NAME": ["LeBron James", "Anthony Davis", "Stephen Curry"],
            "TEAM_ABBREVIATION": ["LAL", "LAL", "GSW"],
            "points": [30.0, 10.0, 28.0],
            "assists": [8.0, 3.0, 5.0],
        }
    )
    return {"NBA": _FakeStats(gamelog, _LS)}


def _bet(legs, **overrides) -> pd.Series:
    row = {
        "League": "NBA",
        "Platform": "PrizePicks",
        "Date": "2025-01-15",
        "Game": "LAL/GSW",
        "legs": legs,
    }
    row.update(overrides)
    return pd.Series(row)


def test_grades_over_under_hit_miss_and_skips_push():
    legs = [
        {"player": "LeBron James", "bet": "Over", "line": 25.5, "stat": "points"},  # 30>25.5 hit
        {"player": "Stephen Curry", "bet": "Under", "line": 6.5, "stat": "assists"},  # 5<6.5 hit
        {"player": "Anthony Davis", "bet": "Over", "line": 12.5, "stat": "points"},  # 10<12.5 miss
        {"player": "Stephen Curry", "bet": "Under", "line": 4.5, "stat": "assists"},  # 5>4.5 miss
        {"player": "LeBron James", "bet": "Over", "line": 30, "stat": "points"},  # 30==30 push
    ]
    assert check_bet(_bet(legs), _nba_stats()) == (4, 2)


def test_plus_combo_leg_sums_both_players():
    legs = [
        {
            "player": "LeBron James + Anthony Davis",
            "bet": "Over",
            "line": 35.5,
            "stat": "points",
        }  # 30+10=40 > 35.5
    ]
    assert check_bet(_bet(legs), _nba_stats()) == (1, 0)


OFFER_ROW = {
    "Player": "Luka Doncic",
    "Team": "LAL",
    "Market": "PTS",
    "Stat": "PTS",
    "Bet": "Over",
    "Line": 26.5,
    "League": "NBA",
    "Game": "LAL/GSW",
    "Date": "2026-07-03",
    "Platform": "Underdog",
    "Win Prob": 0.623,
    "Boost": 1.5,
    "Push Prob": 0.0,
    "Kelly": 0.12,
    "Extra Col": "ignored",
}


def test_build_leg_maps_offer_row_to_schema():
    leg = build_leg(OFFER_ROW)
    assert set(leg) == set(LEG_FIELDS)
    assert leg["player"] == "Luka Doncic"
    assert leg["market"] == "PTS"
    assert leg["stat"] == "PTS"
    assert leg["bet"] == "Over"
    assert leg["line"] == 26.5
    assert leg["date"] == "2026-07-03"
    assert leg["win_prob"] == 0.623


def test_legs_round_trip_parquet(tmp_path):
    legs = [build_leg(OFFER_ROW)]
    df = pd.DataFrame({"legs": [legs]})
    p = tmp_path / "t.parquet"
    df.to_parquet(p)
    back = pd.read_parquet(p)["legs"].iloc[0]
    assert set(back[0].keys()) == set(LEG_FIELDS)
    assert back[0]["line"] == 26.5


def test_a_leg_stored_before_the_fit_is_not_priced():
    stored = {k: v for k, v in build_leg(OFFER_ROW).items() if k not in ("fit_prob", "ev", "pick")}
    assert is_priced(stored) is False
    assert is_priced({**stored, "ev": None}) is False


# Simple-sum combos: each combo market settles as the plain sum of its
# components, so combo_quote assigns every component weight 1.0.
EXPECTED_COMBO_PROPS = {
    "qb tds": ["passing tds", "rushing tds"],
    "qb yards": ["passing yards", "rushing yards"],
    "yards": ["receiving yards", "rushing yards"],
    # nfl.py's update() settles tds = rushing_tds + receiving_tds, alongside
    # qb_tds = rushing_tds + passing_tds for the QB market.
    "tds": ["receiving tds", "rushing tds"],
    "hits+runs+rbi": ["hits", "runs", "rbi"],
    "PRA": ["PTS", "REB", "AST"],
    "RA": ["REB", "AST"],
    "PR": ["PTS", "REB"],
    "PA": ["PTS", "AST"],
    "BLST": ["BLK", "STL"],
    "sogBS": ["shots", "blocked"],
}


# NBA/WNBA: PrizePicks and Underdog use identical basketball weights.
NBA_PLATFORM_SCORING = {"PTS": 1, "REB": 1.2, "AST": 1.5, "BLK": 3, "STL": 3, "TOV": -1}


# NHL Underdog: skater goals 6 / assists 4 / SOG 1 / blocked 1 / hits 0.5 /
# power-play points 0.5; goalie win 6 / save 0.6 / goal against -3. "sogBS" is
# the shots+blocked sum market (both sides weight 1); "win"/"Moneyline" both
# name the goalie-win component.
UNDERDOG_NHL_SKATER = {
    "goals": 6,
    "assists": 4,
    "shots": 1,
    "blocked": 1,
    "sogBS": 1,
    "hits": 0.5,
    "powerPlayPoints": 0.5,
}


UNDERDOG_NHL_GOALIE = {"saves": 0.6, "goalsAgainst": -3, "win": 6, "Moneyline": 6}


# NHL PrizePicks skater: goals 8 / assists 5 / SOG 1.5 / blocked 1.5.
PRIZEPICKS_NHL_SKATER = {"goals": 8, "assists": 5, "shots": 1.5, "blocked": 1.5, "sogBS": 1.5}


# MLB hit-type weights — Underdog 1B 3 / 2B 6 / 3B 8 / HR 10, PrizePicks
# 1B 3 / 2B 5 / 3B 8 / HR 10 — are deliberately NOT pinned per component here:
# the spec may quote hit types directly or split a quoted ``hits`` by compound
# multinomial (brief §8d), and the linear weight per name differs between the
# two encodings. Same for pitcher innings (Underdog settles 3 per COMPLETED
# inning, so any linear outs weight is a proxy choice; brief §8a) and quality
# start (a post functional of outs/runs). Those weights are pinned against the
# MLB lane's exported module constants below.
MLB_ENCODING_DEPENDENT = {
    "hits",
    "singles",
    "doubles",
    "triples",
    "home runs",
    "hit by pitch",
    "hbp",
    "pitching outs",
    "quality start",
}


UNDERDOG_MLB_HITTER = {"walks": 3, "rbi": 2, "runs": 2, "stolen bases": 4}


PRIZEPICKS_MLB_HITTER = {"walks": 2, "rbi": 2, "runs": 2, "stolen bases": 5}


UNDERDOG_MLB_PITCHER = {
    "pitcher strikeouts": 3,
    "runs allowed": -3,  # platform settles EARNED runs -3; quoted proxy is total runs
    "earned runs allowed": -3,
    "pitcher win": 5,
    "win": 5,
}


PRIZEPICKS_MLB_PITCHER = {
    "pitcher strikeouts": 3,
    "runs allowed": -3,
    "earned runs allowed": -3,
    "pitcher win": 6,
    "win": 6,
    "pitching outs": 1,  # PrizePicks settles exactly 1 per out (3/inning + 1/extra out)
}


# NFL: PrizePicks pass yds 0.04 / pass TD 4 / INT -1 / rush+rec yds 0.1 /
# rush+rec TD 6 / reception 1 / fumble lost -1 / 2pt conversion 2; Underdog
# identical except reception 0.5 and fumble lost -2.
PRIZEPICKS_NFL = {
    "passing yards": 0.04,
    "passing tds": 4,
    "interceptions": -1,
    "yards": 0.1,
    "rushing yards": 0.1,
    "receiving yards": 0.1,
    "tds": 6,
    "rushing tds": 6,
    "receiving tds": 6,
    "receptions": 1,
    "fumbles lost": -1,
}


UNDERDOG_NFL = PRIZEPICKS_NFL | {"receptions": 0.5, "fumbles lost": -2}


def _spec(cls, market, player="Any Player"):
    spec = object.__new__(cls)._fantasy_combo_spec(market, player)
    assert spec is not None, f"{cls.__name__} declares no combo spec for {market!r}"
    return spec


def _check_platform_weights(spec, table, league_market, allowed_extra=frozenset()):
    declared = dict(spec.marginals) | dict(spec.bernoulli)
    assert declared, f"{league_market}: spec declares no weighted components"
    for name, weight in declared.items():
        if name in table:
            assert weight == pytest.approx(table[name]), f"{league_market}: {name}"
        else:
            assert name in allowed_extra, f"{league_market}: unexpected component {name!r}"
    for name in spec.sampled:
        assert name in set(table) | allowed_extra, f"{league_market}: unexpected sampled {name!r}"


def test_combo_props_registry():
    assert combo_props == EXPECTED_COMBO_PROPS


def test_nba_weight_table_matches_platform_scoring():
    assert dict(NBA_FANTASY_WEIGHTS) == NBA_PLATFORM_SCORING


NHL_MARKET_TABLES = {
    "skater fantasy points underdog": UNDERDOG_NHL_SKATER,
    "goalie fantasy points underdog": UNDERDOG_NHL_GOALIE,
    "fantasy points prizepicks": PRIZEPICKS_NHL_SKATER,
}


MLB_MARKET_TABLES = {
    "hitter fantasy points underdog": UNDERDOG_MLB_HITTER,
    "pitcher fantasy points underdog": UNDERDOG_MLB_PITCHER,
    "hitter fantasy score": PRIZEPICKS_MLB_HITTER,
    "pitcher fantasy score": PRIZEPICKS_MLB_PITCHER,
}


# The hit types reach the sum through the compound-multinomial split of a
# quoted ``hits`` draw, so their weights live in the post-term table rather
# than in spec.marginals.
MLB_HIT_TYPE_TABLES = {
    "hitter fantasy points underdog": {"singles": 3, "doubles": 6, "triples": 8, "home runs": 10},
    "hitter fantasy score": {"singles": 3, "doubles": 5, "triples": 8, "home runs": 10},
}


NFL_MARKET_TABLES = {
    "fantasy points underdog": UNDERDOG_NFL,
    "fantasy points prizepicks": PRIZEPICKS_NFL,
}


NFL_PLAYERS = ("A Quarterback", "A Back", "A Receiver", "An End")


def _nfl_stats():
    stats = StatsNFL()
    stats.playerProfile = pd.DataFrame(
        {"position": [stats.positions.index(pos) + 1 for pos in ("QB", "RB", "WR", "TE")]},
        index=list(NFL_PLAYERS),
    )
    return stats


def test_every_fantasy_spec_weighs_its_platforms_scoring_table(subtests):
    for cls in (StatsNBA, StatsWNBA):
        for market in ("fantasy points underdog", "fantasy points prizepicks"):
            with subtests.test(league=cls.__name__, market=market):
                spec = _spec(cls, market)
                assert dict(spec.marginals) == NBA_PLATFORM_SCORING
                assert spec.sampled == ()
                assert spec.bernoulli == ()
                assert spec.post_builder is None
    for market, table in NHL_MARKET_TABLES.items():
        with subtests.test(league="NHL", market=market):
            _check_platform_weights(_spec(StatsNHL, market), table, f"NHL {market}")
    for market, table in MLB_MARKET_TABLES.items():
        with subtests.test(league="MLB", market=market):
            _check_platform_weights(
                _spec(StatsMLB, market),
                table,
                f"MLB {market}",
                allowed_extra=MLB_ENCODING_DEPENDENT,
            )
    nfl = _nfl_stats()
    for market, table in NFL_MARKET_TABLES.items():
        for player in NFL_PLAYERS:
            with subtests.test(league="NFL", market=market, player=player):
                spec = nfl._fantasy_combo_spec(market, player)
                _check_platform_weights(spec, table, f"NFL {market} {player}")
                assert spec.sampled == ()
                assert spec.bernoulli == ()


def test_mlb_hit_type_and_hbp_weights():
    for market, table in MLB_HIT_TYPE_TABLES.items():
        assert dict(FANTASY_HIT_TYPE_WEIGHTS[market]) == table
        assert len(LEAGUE_HIT_SHARES) == len(table)
    assert sum(LEAGUE_HIT_SHARES) == pytest.approx(1.0)
    # Both platforms score a hit by pitch like a walk. No book quotes HBP, so
    # the spec carries it as a deterministic mean offset instead of a
    # component; pin it against the same walk weight the marginals use.
    assert FANTASY_HBP_WEIGHTS["hitter fantasy points underdog"] == UNDERDOG_MLB_HITTER["walks"]
    assert FANTASY_HBP_WEIGHTS["hitter fantasy score"] == PRIZEPICKS_MLB_HITTER["walks"]
