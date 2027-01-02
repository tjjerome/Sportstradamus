"""A board run's stages: a stage that fails costs the run only what needs it.

``prophecize`` runs as named stages (``helpers.stages``), each leaving one line in the job
log. On 2026-10-10 an NBA update raised on a missing seed file and three production runs
died in five seconds each, leaving no board for any league. A league whose load or update
raises now sits the run out while the others are scored; a platform whose scrape or scoring
raises is left out of the curves and its entries. A failed curve stage leaves the previous
board up. The lines a run staged are archived even when its board fails to publish. The
run exits non-zero once its snapshots are written, so the job's health check fires.
"""

from __future__ import annotations

import re
import tracemalloc
from datetime import date
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.special import logit

from sportstradamus.blend import ev_stamp
from sportstradamus.blend.ev_stamp import EV_STAMP_COLS, price_curves
from sportstradamus.collectors import capture
from sportstradamus.helpers import UNDERDOG_BOOST_BASELINE
from sportstradamus.helpers.io import GATED_OFFERS_PATH
from sportstradamus.helpers.stages import DEADLINE_ENV
from sportstradamus.history_schema import HISTORY_COLS
from sportstradamus.model import offer_records
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.prediction import cli as prediction_cli
from sportstradamus.prediction import scoring
from sportstradamus.prediction.scoring import process_offers
from sportstradamus.stats import live
from tests.golden.test_ev_stamp import _Ladder, _model_led_fit, _record

_LEAGUES = ["NBA", "NFL", "WNBA", "MLB", "NHL"]
# One date per league, so the liveness gate is seen reading each league's own.
_SEASON_STARTS = {league: date(2026, month, 1) for month, league in enumerate(_LEAGUES, start=1)}
# A stage's line as it ends; the line it starts with is left out.
# The history stage may hold the stored frame beside its concatenation with the run's rows,
# then that beside the frame it writes: two whole copies of a year of history, about a
# gigabyte each on the production box, which has no room for a third.
_HISTORY_WHOLE_COPIES = 2.5

_STAGE_END = re.compile(r"STAGE\t(ok|fail|skip)\t([^\t]*)\t")
# Every stage of a run with one league, in order; the alert names a stage by these.
_EVERY_STAGE = [
    "load NFL",
    "update NFL",
    "captures",
    "score Sleeper",
    "score Underdog",
    "fit curves",
    "entries Underdog",
    "entries Sleeper",
    "publish",
    "archive write",
    "entry replay board",
    "line movement",
    "game replay board",
    "history",
    "ledger pool",
    "gated offers",
    "prune feature log",
]


@pytest.fixture(autouse=True)
def no_deadline(monkeypatch):
    """No job deadline unless a test sets one: past it a run skips its optional stages."""
    monkeypatch.delenv(DEADLINE_ENV, raising=False)


class _FakeStats:
    """What a board run touches on a ``Stats``; ``load`` and ``update`` land in ``calls``."""

    def __init__(self, league, calls, update_error=None):
        self.league = league
        self.season_start = _SEASON_STARTS[league]
        self.upcoming_games = {}
        self.upcoming_games_by_date = {}
        self._calls = calls
        self._update_error = update_error

    def load(self):
        self._calls.append((self.league, "load"))

    def update(self):
        self._calls.append((self.league, "update"))
        if self._update_error is not None:
            raise self._update_error


def _fake_leagues(calls, leagues=_LEAGUES, update_errors=None):
    """``LIVE_LEAGUES`` over ``_FakeStats``; the real classes read gamelog files and call
    the league APIs."""
    update_errors = update_errors or {}
    return tuple(
        (league, partial(_FakeStats, league, calls, update_errors.get(league)))
        for league in leagues
    )


def _set_live(monkeypatch, leagues):
    def league_is_live(league, season_start):
        assert season_start == _SEASON_STARTS[league]
        return league in leagues

    monkeypatch.setattr(live.odds_budget, "league_is_live", league_is_live)


def test_a_league_is_loaded_and_handed_back_only_when_live(monkeypatch):
    """A live league is left to its caller to update; one out of season is loaded, not returned."""
    calls = []
    _set_live(monkeypatch, ["NFL"])

    struct = live.load_live("NFL", partial(_FakeStats, "NFL", calls))

    assert struct.league == "NFL"
    assert live.load_live("NBA", partial(_FakeStats, "NBA", calls)) is None
    assert calls == [("NFL", "load"), ("NBA", "load")]


# The names ``main`` writes or deletes through, matched by prefix rather than listed:
# this suite runs in the developer's checkout, where a writer added to ``main`` later
# and missed here would replace a real snapshot with this slate's empty frame.
_WRITER_PREFIXES = ("write_", "_write_", "upsert_", "trim_", "prune_", "snapshot_", "capture_")


# The fake archive's ``(consensus, reference)`` lines by (league, archive market, date, player):
# none unless a test files one, and a player with none reads 0.0 as the archive answers.
_ARCHIVED_LINES: dict[tuple, tuple[float, float]] = {}


def _slate_lines(league, market, date, players):
    return {
        player: _ARCHIVED_LINES.get((league, market, date, player), (0.0, 0.0))
        for player in players
    }


# No offers, under the columns ``main`` reads before it checks a platform's frame for rows.
_EMPTY_SLATE = pd.DataFrame(
    columns=["League", "Market", "Market Level", "Boost", "Boost_Over", "Boost_Under"]
)


def _run_board(
    monkeypatch,
    tmp_path,
    leagues=None,
    live_leagues=_LEAGUES,
    offers=_EMPTY_SLATE,
    writers=None,
    parlays=None,
    posted=None,
    curves=price_curves,
    gated=None,
):
    """Run ``prophecize`` with both platforms' searches handing back ``offers`` and
    ``parlays`` (none unless given); return its result and one mock holding its writers, its
    ``process_offers``, ``price_curves`` and ``archive.write`` calls, and each search's
    platform and records (``searched``).

    ``leagues`` stands in for ``LIVE_LEAGUES``, one ``_FakeStats`` league unless given, and
    ``live_leagues`` names the leagues in season. Each platform posts its slate in ``posted``,
    nothing unless given; a slate that is an exception is what the platform's scrape raises.
    The scoring runs for real on it, and ``curves`` stands in for the curves, the real ones
    unless given. ``gated`` is what the unquoted gate dropped while scoring, by platform. No
    slate here has a row of the default league, so nothing reads its
    ``Stats``. A test that needs a writer to do something passes its own ``writers`` mock.
    """
    monkeypatch.chdir(tmp_path)  # get_logger opens its JSONL under the cwd
    # main rebinds tqdm.__init__ for the whole process; this hands it back afterwards.
    monkeypatch.setattr(prediction_cli.tqdm, "__init__", prediction_cli.tqdm.__init__)
    monkeypatch.setattr(prediction_cli, "due_slot", lambda now: None)
    if writers is None:
        writers = Mock()
    for name in list(vars(prediction_cli)):
        if name.startswith(_WRITER_PREFIXES):
            monkeypatch.setattr(prediction_cli, name, getattr(writers, name))
    if leagues is None:
        leagues = _fake_leagues([], leagues=["NFL"])
    monkeypatch.setattr(prediction_cli, "LIVE_LEAGUES", leagues)
    _set_live(monkeypatch, live_leagues)
    if parlays is None:
        parlays = pd.DataFrame()
    posted = posted or {}

    def scrape(platform):
        slate = posted.get(platform, {})
        if isinstance(slate, Exception):
            raise slate
        return slate

    def find_correlation(records, stats, platform, **sinks):
        # A copy, as the real search reads the records into its frame when it is called.
        writers.searched(platform, [dict(record) for record in records])
        return offers.copy(), parlays.copy()

    writers.process_offers.side_effect = process_offers
    writers.price_curves.side_effect = curves
    # In scoring, where score_platform looks it up.
    monkeypatch.setattr(scoring, "SLEEPER_CAPTURE_DIR", tmp_path / "sleeper")
    monkeypatch.setattr(scoring, "process_offers", writers.process_offers)
    monkeypatch.setattr(prediction_cli, "price_curves", writers.price_curves)
    monkeypatch.setattr(prediction_cli, "find_correlation", find_correlation)
    monkeypatch.setattr(
        prediction_cli, "get_ud", lambda capture_dir=None, scored_at=None: scrape("Underdog")
    )
    monkeypatch.setattr(prediction_cli, "get_sleeper", lambda: scrape("Sleeper"))
    monkeypatch.setattr(prediction_cli, "read_history", lambda _: pd.DataFrame())
    monkeypatch.setattr(
        prediction_cli,
        "archive",
        SimpleNamespace(
            default_totals={},
            write=writers.archive_write,
            get_slate_lines=_slate_lines,
            get_team_market=lambda *key: np.nan,
        ),
    )
    monkeypatch.setattr(offer_records, "gated_records", gated or {})
    return CliRunner().invoke(prediction_cli.main, [], catch_exceptions=False), writers


def _stages(result) -> list[tuple[str, str]]:
    """The run's stages as ``(status, name)``, in the order they ended."""
    return _STAGE_END.findall(result.output)


def _ended(statuses: dict[str, str]) -> list[tuple[str, str]]:
    """``_EVERY_STAGE`` ended with ``statuses``, each stage they leave out ``ok``."""
    return [(statuses.get(name, "ok"), name) for name in _EVERY_STAGE]


def test_a_league_whose_load_or_update_raised_sits_the_run_out(monkeypatch, tmp_path):
    calls = []
    unreadable = Mock()
    unreadable.load.side_effect = OSError("NHL gamelog bundle")
    leagues = dict(_fake_leagues(calls, update_errors={"NBA": FileNotFoundError("seed file")}))
    leagues["MLB"] = Mock(side_effect=RuntimeError("MLB constructor"))
    leagues["NHL"] = Mock(return_value=unreadable)

    result, writers = _run_board(
        monkeypatch,
        tmp_path,
        leagues=tuple(leagues.items()),
        live_leagues=["NBA", "NFL", "MLB", "NHL"],
    )

    assert result.exit_code == 1
    assert _stages(result)[:8] == [
        ("ok", "load NBA"),
        ("fail", "update NBA"),
        ("ok", "load NFL"),
        ("ok", "update NFL"),
        ("ok", "load WNBA"),
        ("fail", "load MLB"),
        ("fail", "load NHL"),
        ("ok", "captures"),
    ]
    assert "FileNotFoundError: seed file" in result.output
    # WNBA is out of season: loaded, never updated.
    assert calls == [
        ("NBA", "load"),
        ("NBA", "update"),
        ("NFL", "load"),
        ("NFL", "update"),
        ("WNBA", "load"),
    ]
    # Only the league that updated is scored, and the board still goes out.
    assert [list(call.args[2]) for call in writers.process_offers.call_args_list] == [
        ["NFL"],
        ["NFL"],
    ]
    writers.write_current_offers.assert_called_once()
    writers.write_history.assert_called_once()


def test_a_platform_whose_scrape_raised_is_left_out_of_the_curves_and_the_board(
    monkeypatch, tmp_path
):
    posted = {"Underdog": TimeoutError("Underdog feed stalled")}

    result, writers = _run_board(monkeypatch, tmp_path, posted=posted)

    assert result.exit_code == 1
    assert _stages(result) == _ended({"score Underdog": "fail", "entries Underdog": "skip"})
    assert "TimeoutError: Underdog feed stalled" in result.output
    (curves,) = writers.price_curves.call_args_list
    assert list(curves.args[0]) == ["Sleeper"]
    assert [call.args[0] for call in writers.searched.call_args_list] == ["Sleeper"]
    assert writers.write_current_offers.call_args.args[3] == ["Sleeper"]
    assert list(writers.write_ledger_pool.call_args.args[0]) == ["Sleeper"]


def test_failed_curves_keep_individual_prices_out_of_the_board_and_ledger(monkeypatch, tmp_path):
    def broken_curves(records_by_platform, scored_at, *, stats):
        raise RuntimeError("no curve")

    result, writers = _run_board(monkeypatch, tmp_path, curves=broken_curves)

    assert result.exit_code == 1
    assert _stages(result) == _ended(
        {
            "fit curves": "fail",
            "entries Underdog": "skip",
            "entries Sleeper": "skip",
            "publish": "skip",
            "line movement": "skip",
            "game replay board": "skip",
            "history": "skip",
            "ledger pool": "skip",
            "gated offers": "skip",
            "entry replay board": "skip",
        }
    )
    writers.searched.assert_not_called()
    writers.write_current_offers.assert_not_called()
    writers.write_ledger_pool.assert_not_called()
    writers.archive_write.assert_called_once()


def test_a_board_that_failed_to_publish_still_archives_the_runs_lines(monkeypatch, tmp_path):
    writers = Mock()
    writers.write_current_offers.side_effect = OSError("disk full")

    result, _ = _run_board(monkeypatch, tmp_path, writers=writers)

    assert result.exit_code == 1
    assert _stages(result) == _ended(
        {
            "publish": "fail",
            "line movement": "skip",
            "history": "skip",
            "gated offers": "skip",
            "game replay board": "skip",
            "entry replay board": "skip",
        }
    )
    writers.archive_write.assert_called_once()
    writers.write_history.assert_not_called()


def test_game_replay_uses_the_official_first_kickoff_even_if_that_game_has_no_offer(monkeypatch):
    day = "2026-12-06"
    board = pd.DataFrame(
        [
            {
                "League": "NFL",
                "Date": day,
                "Commence": f"{day}T21:25:00Z",
                "Platform": "Underdog",
                "Game Market": "spread",
            }
        ]
    )
    nfl = SimpleNamespace(
        schedule=pd.DataFrame({"gameday": [day, day], "gametime": ["13:00", "16:25"]})
    )
    save = Mock()
    monkeypatch.setattr(prediction_cli, "capture_app_board", save)
    poll = pd.Timestamp(f"{day} 17:46")
    prediction_cli.record_game_replay(board, {"NFL": nfl}, poll, poll + pd.Timedelta(minutes=7))
    assert save.call_args.args[3].loc[("NFL", day)] == pd.Timestamp(f"{day}T18:00:00Z")

    poll = pd.Timestamp(f"{day} 18:07")
    prediction_cli.record_game_replay(board, {"NFL": nfl}, poll, poll + pd.Timedelta(minutes=7))
    assert save.call_args.args[3].empty
    assert save.call_args.kwargs["shared_starts"].loc[day] == pd.Timestamp(f"{day}T18:00:00Z")


def test_a_run_where_no_platform_scored_leaves_the_last_board_up(monkeypatch, tmp_path):
    posted = {
        "Underdog": TimeoutError("Underdog feed stalled"),
        "Sleeper": ConnectionError("Sleeper down"),
    }

    result, writers = _run_board(monkeypatch, tmp_path, posted=posted)

    assert result.exit_code == 1
    assert _stages(result) == [
        ("ok", "load NFL"),
        ("ok", "update NFL"),
        ("ok", "captures"),
        ("fail", "score Sleeper"),
        ("fail", "score Underdog"),
        ("skip", "entries Underdog"),
        ("skip", "entries Sleeper"),
        ("ok", "archive write"),
        ("ok", "prune feature log"),
    ]
    writers.price_curves.assert_not_called()
    writers.write_current_offers.assert_not_called()
    writers.write_ledger_pool.assert_not_called()


def test_a_late_run_drops_its_optional_stages_and_still_publishes(monkeypatch, tmp_path):
    monkeypatch.setenv(DEADLINE_ENV, "0")

    result, writers = _run_board(monkeypatch, tmp_path)

    assert result.exit_code == 1
    assert _stages(result) == _ended(
        {"captures": "skip", "gated offers": "skip", "prune feature log": "skip"}
    )
    writers.write_current_offers.assert_called_once()


def test_a_capture_that_failed_is_counted_in_a_note_and_costs_the_run_nothing(
    monkeypatch, tmp_path
):
    """A failed capture never raises, so it was an ERROR in the log and nothing in the ping."""
    # The count lives for the process: drop what an earlier test's failed capture left in it.
    capture.note_failures()
    result, _ = _run_board(monkeypatch, tmp_path)

    assert "NOTE\t" not in result.output

    def refused():
        raise ConnectionError("lineups feed refused")

    writers = Mock()
    writers.capture_lineups.side_effect = lambda stats, scored_at: capture.capture_league(
        "NBA", "lineup", refused, tmp_path, scored_at
    )
    writers.capture_injuries.side_effect = lambda scored_at: capture.capture_league(
        "MLB", "injury", refused, tmp_path, scored_at
    )
    result, _ = _run_board(monkeypatch, tmp_path, writers=writers)

    assert result.exit_code == 0, result.output
    assert _stages(result) == _ended({})
    assert "NOTE\t2 captures not written: NBA lineup, MLB injury\n" in result.output
    # The count is one run's: the next run's note starts from nothing.
    result, _ = _run_board(monkeypatch, tmp_path)
    assert "NOTE\t" not in result.output


def _nhl_assists_slate() -> pd.DataFrame:
    """One NHL leg as ``find_correlation`` hands it back, its market under Underdog's label."""
    leg = dict.fromkeys(
        [*SCORED_RECORD_COLS, *EV_STAMP_COLS, "Corr Same", "Corr Opp", "Position", "Game"], np.nan
    )
    leg.update(
        {
            "League": "NHL",
            "Date": "2026-10-12",
            "Team": "EDM",
            "Opponent": "CGY",
            "Game": "CGY/EDM",
            "Player": "Connor McDavid",
            "Market": "Assists",
            "Market Level": "player",
            "Line": 1.5,
            "Bet": "Over",
            "Boost": 1.0,
            "Model EV": 1.1,
            "Position": "C1",
        }
    )
    return pd.DataFrame([leg])


def test_board_stat_is_the_leagues_own_key_and_market_the_boards_name(monkeypatch, tmp_path):
    """The board renames a market through its platform's map and ``Stat`` names it the
    way the league does, the gamelog column and archive key its readers look up: an NHL
    ``AST`` row is the ``assists`` stat. ``Market`` stays the board's name, which the
    correlation slice, pair modifiers and line-movement rows all join on. The board's two
    archive lines are read under that key, and a row with no key reads none."""
    filed = ("NHL", "assists", "2026-10-12", "Connor McDavid")
    monkeypatch.setitem(_ARCHIVED_LINES, filed, (0.5, 1.5))

    result, writers = _run_board(monkeypatch, tmp_path, offers=_nhl_assists_slate())

    assert result.exit_code == 0
    board = writers.write_current_offers.call_args.args[0].set_index("Platform")
    assert board.loc["Underdog", ["Market", "Stat"]].tolist() == ["AST", "assists"]
    assert board.loc["Underdog", ["Consensus Line", "Reference Line"]].tolist() == [0.5, 1.5]
    # Sleeper's map holds no "Assists" label: a market with no board name has no key.
    assert board.loc["Sleeper", ["Market", "Stat"]].isna().all()
    assert board.loc["Sleeper", ["Consensus Line", "Reference Line"]].isna().all()


def test_a_team_line_keeps_its_raw_label_on_the_board_and_in_history(monkeypatch, tmp_path):
    """A team line the platform's map does not name has no cell: its raw label is its market,
    and the NHL fold that names a player's AST as assists leaves it alone, though this label
    spells the board name."""
    team_line = _nhl_assists_slate().assign(Player="EDM", Market="AST", **{"Market Level": "team"})
    slate = pd.concat([_nhl_assists_slate(), team_line], ignore_index=True)

    result, writers = _run_board(monkeypatch, tmp_path, offers=slate)

    assert result.exit_code == 0
    board = writers.write_current_offers.call_args.args[0].query("Platform == 'Underdog'")
    assert board.set_index("Player")[["Market", "Stat"]].to_dict("index") == {
        "Connor McDavid": {"Market": "AST", "Stat": "assists"},
        "EDM": {"Market": "AST", "Stat": "AST"},
    }
    history = writers.write_history.call_args.args[0].query("Platform == 'Underdog'")
    assert history.set_index("Player")["Market"].to_dict() == {
        "Connor McDavid": "assists",
        "EDM": "AST",
    }
    assert history.set_index("Player")["Market Level"].to_dict() == {
        "Connor McDavid": "player",
        "EDM": "team",
    }


def test_a_level_scored_but_missing_from_the_board_is_named_in_the_log(monkeypatch, tmp_path):
    """A kind of line the platform scored and the entry search dropped whole is the failure a
    new market meets first: nothing on the board, so nothing in the history that would price it."""
    scored = [
        {"League": "NHL", "Market Level": "player"},
        {"League": "NHL", "Market Level": "matchup"},
        {"League": "NHL", "Market Level": "matchup"},
    ]
    monkeypatch.setattr(scoring, "score_league", lambda league, markets, stats, book, bar: scored)
    monkeypatch.setattr(scoring, "stamp_records", Mock())
    log = Mock()
    monkeypatch.setattr(prediction_cli, "logger", log)
    posted = {"Sleeper": {"NHL": {"assists": [{"Market Level": "player"}]}}}

    # The search hands back a board of player legs alone.
    result, _ = _run_board(
        monkeypatch, tmp_path, offers=_nhl_assists_slate(), posted=posted, curves=Mock()
    )

    assert result.exit_code == 0
    log.warning.assert_called_once_with(
        "Sleeper NHL matchup lines scored but none reached the board"
    )


def test_both_platforms_are_scored_under_the_stamp_their_history_rows_carry(monkeypatch, tmp_path):
    """One stamp per run: a sportsbook quote is aged against the ``Scored At`` its leg is
    stored with, not against a clock read again for each platform."""
    _, writers = _run_board(monkeypatch, tmp_path, offers=_nhl_assists_slate())

    (scored_at,) = writers.write_history.call_args.args[0]["Scored At"]
    scoring_stamps = [call.kwargs["scored_at"] for call in writers.process_offers.call_args_list]
    assert scoring_stamps == [scored_at, scored_at]
    # Both platforms' records are priced off their curves in one call, under the same stamp.
    (curves,) = writers.price_curves.call_args_list
    assert list(curves.args[0]) == ["Underdog", "Sleeper"]
    assert curves.args[1] == scored_at


@pytest.mark.usefixtures("blank_consensus")
def test_a_line_both_apps_post_is_searched_at_one_price_times_each_apps_payout(
    monkeypatch, tmp_path
):
    """Both apps post Ann's Over 2.5 on shots, at different payouts. The run draws her one
    curve over both apps' lines before either app's entry search, so both searches read one
    chance of the Over, and each app's row names the side that chance values higher at its own
    payouts."""
    monkeypatch.setattr(ev_stamp, "LIVE_FIT_PATH", tmp_path / "live_fit.parquet")
    _model_led_fit(ev_stamp.LIVE_FIT_PATH)
    scored = {
        "Underdog": [_record("Ann", "Over", win_prob=0.51) | {"Team": "EDM"}],
        "Sleeper": [
            _record("Ann", "Over", market="shots", boost_over=2.1, boost_under=1.6)
            | {"Team": "EDM"}
        ],
    }
    monkeypatch.setattr(
        scoring, "score_league", lambda league, markets, stats, book, bar: scored[book]
    )
    monkeypatch.setattr(scoring, "archive", _Ladder({}))
    offer = {"Market Level": "player"}
    posted = {"Underdog": {"NHL": {"Shots": [offer]}}, "Sleeper": {"NHL": {"shots": [offer]}}}

    result, writers = _run_board(monkeypatch, tmp_path, posted=posted)

    assert result.exit_code == 0
    searched = dict(call.args for call in writers.searched.call_args_list)
    (underdog,), (sleeper,) = searched["Underdog"], searched["Sleeper"]
    # Priced alone, the two offers disagree; the curve gives them one chance of the Over, under
    # a half. At Underdog's even payouts the Under is worth more; at 2.1 Sleeper's Over is.
    assert (underdog["Bet"], sleeper["Bet"]) == ("Under", "Over")
    assert 1 - underdog["Offer Fit Prob"] != pytest.approx(sleeper["Offer Fit Prob"])
    assert 1 - underdog["Fit Prob"] == pytest.approx(sleeper["Fit Prob"], abs=1e-12)
    assert underdog["EV"] == pytest.approx(underdog["Fit Prob"] * UNDERDOG_BOOST_BASELINE)
    assert sleeper["EV"] == pytest.approx(sleeper["Fit Prob"] * 2.1)
    # The ledger searches the records again later: the pool holds them as these searches read them.
    assert writers.write_ledger_pool.call_args.args[0] == searched


def test_history_rows_keep_the_ev_stamp_a_scored_leg_carries(monkeypatch, tmp_path):
    stamp = {
        "Book Prob": 0.56,
        "Book Mean": 0.57,
        "Book Count": 2,
        "Book Class": "A",
        "Book Observed At": pd.Timestamp("2026-10-12T17:40:00"),
        "Sim Prob": 0.54,
        "Sim Mean": 1.2,
        "Offer Fit Prob": 0.55,
        "Fit Prob": 0.53,
        "Fit Prob Low": 0.5,
        "EV": 0.97,
        "Model Share": 0.3,
        "Book Share": 0.5,
        "Sim Share": 0.2,
        "Fit Mean": 1.4,
        "Fit Median": 1.0,
        "Pick": True,
    }
    slate = _nhl_assists_slate().assign(**stamp)

    _, writers = _run_board(monkeypatch, tmp_path, offers=slate)

    (row,) = writers.write_history.call_args.args[0][EV_STAMP_COLS].to_dict("records")
    assert row == stamp


def test_an_offer_the_gate_dropped_is_kept_in_a_file_of_its_own(monkeypatch, tmp_path):
    """Two offers are scored alike but for the gate: one reaches the board and history, the other
    only the gated file, as the same row."""
    dropped = _nhl_assists_slate().assign(
        **{"Uncut Win Prob": 0.93, "Player": "Dropped Skater", "Market": "Assists"}
    )
    record = dropped.iloc[0].to_dict()
    stamped = Mock(
        side_effect=lambda records, *_, **__: [r.update({"Book Class": "C"}) for r in records]
    )
    monkeypatch.setattr(prediction_cli, "stamp_records", stamped)

    result, writers = _run_board(
        monkeypatch, tmp_path, offers=_nhl_assists_slate(), gated={"Underdog": [record]}
    )

    assert result.exit_code == 0, result.output
    # Priced beside the board of its own platform, whose margins price a lone side.
    board_records = writers.price_curves.call_args.args[0]["Underdog"]
    assert stamped.call_args.kwargs["board"] is board_records
    board = writers.write_current_offers.call_args.args[0]
    (recorded, *to_history), (gated, path) = (
        call.args for call in writers.write_history.call_args_list
    )
    assert to_history == [None] and path == GATED_OFFERS_PATH
    assert "Dropped Skater" not in {*board["Player"], *recorded["Player"]}
    (row,) = gated.to_dict("records")
    assert (row["Player"], row["Platform"], row["Book Class"]) == (
        "Dropped Skater",
        "Underdog",
        "C",
    )
    assert list(gated.columns) == list(recorded.columns)
    shared = ["Market", "Line", "Bet", "Boost", "Payout Over"]
    pd.testing.assert_frame_equal(gated[shared], recorded.iloc[:1][shared])
    assert gated["Uncut Win Prob"].dtype == "float32"
    assert row["Uncut Win Prob"] == pytest.approx(0.93)


def test_history_keeps_the_models_side_of_a_row_the_board_named_at_the_other(monkeypatch, tmp_path):
    """The board names the Under, which the fit values higher at its payout; the model read the
    Over at .55. History keeps the model's own bet, priced at that side, and the side the board
    named."""
    named = {
        "Bet": "Under",
        "Boost": 1.2,
        "Boost_Over": 1.5006,
        "Boost_Under": 2.196,
        "Win Prob": 0.45,
        "Market Prob": 0.4,
        "Offer Fit Prob": 0.47,
        "Fit Prob": 0.46,
        "Fit Prob Low": 0.43,
        "EV": 0.46 * 2.196,
        "Pick": True,
    }
    slate = _nhl_assists_slate().assign(**named)

    _, writers = _run_board(monkeypatch, tmp_path, offers=slate)

    (row,) = writers.write_history.call_args.args[0].to_dict("records")
    assert (row["Bet"], row["Board Bet"], row["Pick"]) == ("Over", "Under", True)
    assert row["Boost"] == pytest.approx(0.82)
    kept = ["Win Prob", "Market Prob", "Offer Fit Prob", "Fit Prob", "EV", "Model EV"]
    assert [row[column] for column in kept] == pytest.approx(
        [0.55, 0.6, 0.53, 0.54, 0.54 * 1.5006, 0.55 * 1.5006]
    )
    assert logit(row["Fit Prob Low"]) - logit(0.54) == pytest.approx(logit(0.43) - logit(0.46))


def test_the_boards_entries_go_out_highest_ev_first(monkeypatch, tmp_path):
    """The board's entries reach the snapshot and the parlay history in one order, by the
    fitted ``EV``, whatever the model claims for them."""
    entries = pd.DataFrame(
        {
            "League": "NHL",
            "Date": "2026-10-12",
            "EV": [0.9, 1.1, 1.0],
            "Model EV": [3.0, 1.0, 2.0],
            "Market EV": 1.0,
            "legs": [[], [], []],
        }
    )

    _, writers = _run_board(monkeypatch, tmp_path, parlays=entries)

    assert writers.write_current_offers.call_args.args[1]["EV"].tolist() == [1.1, 1.0, 0.9]
    assert writers.upsert_parlay_hist.call_args.args[0]["EV"].tolist() == [1.1, 1.0, 0.9]


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None)


def _slate_starting_in(lead: pd.Timedelta) -> pd.DataFrame:
    """The NHL leg, its game ``lead`` from now under the start time Underdog posts."""
    kickoff = (_utc_now() + lead).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _nhl_assists_slate().assign(Commence=kickoff)


def test_history_records_only_a_leg_that_could_still_be_bet(monkeypatch, tmp_path):
    """History is the record of what could be bet: a leg whose game started before the board
    landed stays on the board, and no bettor could have acted on it."""
    _, writers = _run_board(monkeypatch, tmp_path, offers=_slate_starting_in(pd.Timedelta(hours=1)))
    assert len(writers.write_history.call_args.args[0]) == 1

    _, writers = _run_board(
        monkeypatch, tmp_path, offers=_slate_starting_in(-pd.Timedelta(hours=1))
    )
    assert len(writers.write_current_offers.call_args.args[0]) == 2
    assert writers.write_history.call_args.args[0].empty


def test_history_keeps_the_game_forecast_available_before_the_slate_started(monkeypatch):
    now = _utc_now()
    game = _nhl_assists_slate().assign(
        Date=now.date().isoformat(),
        Platform="Underdog",
        Player="EDM",
        Market="full total over push",
        **{"Market Level": "game", "Game Market": "total", "Win Prob": 0.55},
    )
    early, late = (
        game.assign(
            Commence=(now + pd.Timedelta(hours=lead)).tz_localize("UTC").isoformat(),
            **{"Game ID": option, "Game Option ID": option},
        )
        for option, lead in (("early", -1), ("late", 1))
    )
    writer = Mock()
    monkeypatch.setattr(prediction_cli, "write_history", writer)
    monkeypatch.setattr(prediction_cli, "read_history", lambda _: pd.DataFrame())
    before_start = now - pd.Timedelta(hours=2)
    prediction_cli.record_history([early, late], pd.DataFrame(), before_start, before_start)
    recorded = writer.call_args.args[0]
    official = pd.Series(
        [pd.Timestamp(early["Commence"].iat[0])],
        index=pd.MultiIndex.from_frame(early[["League", "Date"]]),
    )
    for history, slate_starts in (
        (recorded, None),
        (recorded.loc[recorded["Game Option ID"].eq("late")], official),
    ):
        monkeypatch.setattr(prediction_cli, "read_history", lambda _, history=history: history)
        prediction_cli.record_history(
            [late.assign(**{"Win Prob": 0.64})], pd.DataFrame(), now, now, slate_starts=slate_starts
        )
        saved = writer.call_args.args[0].set_index("Game Option ID").loc["late"]
        assert saved["Game Published At"] == before_start
        assert saved["Win Prob"] == 0.55


def test_the_history_stage_holds_two_whole_copies_of_the_stored_year_at_most(monkeypatch):
    today = _utc_now().date().isoformat()
    whole = {}

    def stored_year(_path) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        rows = 20_000
        players = np.array([f"Player {i}" for i in range(500)], dtype=object)
        stored = pd.DataFrame(rng.random((rows, len(HISTORY_COLS))), columns=HISTORY_COLS).assign(
            Player=np.repeat(players, rows // len(players)),
            League="NHL",
            Date=today,
            Market="assists",
            Line=np.tile(np.arange(rows // len(players)) + 0.5, len(players)),
            Platform="Underdog",
            Team="EDM",
            Commence=None,
            **{
                "Game Market": None,
                "Close Market Prob": np.where(rng.random(rows) < 0.7, 0.5, np.nan),
                "First Scored At": pd.Timestamp("2026-10-11"),
            },
        )
        whole["bytes"] = stored.memory_usage(index=False).sum()
        return stored

    monkeypatch.setattr(prediction_cli, "read_history", stored_year)
    monkeypatch.setattr(prediction_cli, "write_history", Mock())
    leg = _nhl_assists_slate().assign(Date=today, Platform="Underdog")
    now = _utc_now()

    tracemalloc.start()
    try:
        prediction_cli.record_history([leg], pd.DataFrame(), now, now)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert len(prediction_cli.write_history.call_args.args[0]) == 20_001
    assert peak <= _HISTORY_WHOLE_COPIES * whole["bytes"]


def test_what_could_be_bet_is_judged_from_when_the_board_went_out(monkeypatch, tmp_path):
    """A run publishes once, at its end, some twenty minutes after its stamp. A leg is
    bettable only from then, so the clock is read after the board's last write."""
    clock = {}
    writers = Mock()
    writers.write_current_offer_details.side_effect = lambda *args: clock.setdefault(
        "board_out", _utc_now()
    )
    recordable = prediction_cli.recordable_rows

    def spy(history, new_df, published_at):
        clock["published_at"] = published_at
        return recordable(history, new_df, published_at)

    monkeypatch.setattr(prediction_cli, "recordable_rows", spy)

    _run_board(monkeypatch, tmp_path, offers=_nhl_assists_slate(), writers=writers)

    assert clock["published_at"] >= clock["board_out"]


def test_sleeper_board_survives_failed_scoring(monkeypatch, tmp_path):
    monkeypatch.setattr(scoring, "SLEEPER_CAPTURE_DIR", tmp_path)
    monkeypatch.setattr(scoring, "process_offers", Mock(side_effect=RuntimeError("scoring")))
    scored_at = pd.Timestamp("2026-12-31 21:15:00")
    markets = {
        "points": [
            {"Line": 19.5, "Boost_Over": 1.8, "Boost_Under": 1.9},
            {"Line": 25.5, "Boost_Over": 2.7, "Boost_Under": 0},
        ],
        "full total over loss": [
            {
                "Line": 201.5,
                "Game Public Cost": "0.52",
                "Game Price Observed At": "2026-12-31T21:10:00Z",
            }
        ],
    }
    before = pd.Timestamp.now("UTC").tz_localize(None)
    with pytest.raises(RuntimeError, match="scoring"):
        scoring.score_platform(lambda: {"NBA": markets}, "Sleeper", {}, scored_at=scored_at)

    board = pd.read_parquet(tmp_path / "NBA/date=2026-12-31/211500.parquet")
    assert board["Scored At"].eq(scored_at).all()
    assert board["Observed At"].ge(before).all()
    assert board["Line"].tolist() == [19.5, 25.5, 201.5]
    assert board.loc[1, "Boost_Over"] == 2.7
    assert board.loc[1, "Boost_Under"] == 0
    assert board.loc[2, "Game Public Cost"] == "0.52"
    assert board.loc[2, "Game Price Observed At"] == "2026-12-31T21:10:00Z"
