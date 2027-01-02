"""Reflect's stages and its upkeep: what runs, in what order, on what, and when a weekly or monthly stage is due."""

import json
import re
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import duckdb
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import nightly, upkeep
from sportstradamus.helpers import odds_budget
from sportstradamus.helpers import stages as stages_module
from sportstradamus.helpers.stages import DEADLINE_ENV, Stages
from sportstradamus.scripts import backfill_historical_odds as bho

# The fixture below stubs the writer; the test of what it writes puts this one back.
_WRITE_RESOLVE_META = nightly.write_resolve_meta
# A night where every stage succeeds, by stage name in order: the owner's alert names these.
NIGHTLY_STAGES = [
    "load NFL",
    "update NFL",
    "grade history",
    "grade gated offers",
    "closing lines",
    "grade parlays",
    "grade slips",
    "settle ledger",
    "resolve meta",
    "live metrics",
    "realized by side",
    "live gap",
    "entry replay",
    "profit sim",
    "calibration",
    "fold overrides",
    "play record",
    "sim update",
    "ev fit",
    "game app replay",
    "book weights",
    "default totals",
    "game line spread",
    "pair links",
    "sim replay",
    "pair mix",
    "sim refit",
    "sim prewarm",
    "pillar scores",
    "sim health",
]
# The core stages that make requests, which --skip-update drops.
REQUEST_STAGES = {"update NFL", "sim update", "pair links", "sim refit"}
THURSDAY = date(2026, 12, 10)
SUNDAY = date(2026, 11, 29)


def _stage_names(output, status):
    return re.findall(rf"STAGE\t{status}\t([^\t]*)\t", output)


@pytest.fixture
def reflect(monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    league = SimpleNamespace(
        load=MagicMock(), update=MagicMock(), gamelog=pd.DataFrame({"Date": ["2026-12-07"]})
    )
    monkeypatch.setattr(nightly, "LEAGUE_CLASSES", {"NFL": lambda: league})
    history = pd.DataFrame({"League": ["NFL"]})
    steps = SimpleNamespace(
        league=league,
        history=history,
        grade=MagicMock(return_value=(history, 0)),
        fit=MagicMock(),
        scores=MagicMock(),
        links=MagicMock(),
        replay=MagicMock(),
        refit=MagicMock(),
        prewarm=MagicMock(),
        health=MagicMock(return_value="Simulation health: ok"),
        upkeep=MagicMock(),
    )
    monkeypatch.setattr(nightly, "grade_history", steps.grade)
    monkeypatch.setattr(nightly, "_close_history", lambda history: history)
    for step in (
        "_resolve_parlays",
        "resolve_user_slips",
        "resolve_ledger",
        "write_resolve_meta",
        "_precompute_live_metrics",
        "precompute_realized_by_side",
        "precompute_live_gap",
        "write_entry_results",
        "_precompute_profit_sim",
        "precompute_calibration",
        "_fold_overrides",
        "precompute_play_record",
        "grade_gated_offers",
        "_precompute_game_app_replay",
        "refit_book_consensus",
        "refit_default_totals",
        "refit_game_line_spread",
    ):
        monkeypatch.setattr(nightly, step, MagicMock(return_value=0))
    monkeypatch.setattr(nightly, "precompute_live_fit", steps.fit)
    monkeypatch.setattr(nightly, "precompute_pillar_scores", steps.scores)
    monkeypatch.setattr(nightly.simulation, "update", MagicMock())
    monkeypatch.setattr(nightly.pair_links, "update", steps.links)
    monkeypatch.setattr(nightly.monitor, "replay_finished", steps.replay)
    monkeypatch.setattr(nightly.simulation, "refit_due", steps.refit)
    monkeypatch.setattr(nightly.simulation, "prewarm", steps.prewarm)
    monkeypatch.setattr(nightly.health, "check", steps.health)
    monkeypatch.setattr(nightly, "Archive", lambda: "the archive")
    monkeypatch.setattr(nightly, "run_upkeep", steps.upkeep)
    return steps


def test_reflect_runs_its_stages_in_order_then_its_upkeep_unless_it_skips_requests(reflect):
    for flags in ([], ["--skip-update"]):
        reflect.upkeep.reset_mock()
        result = CliRunner().invoke(nightly.run, flags)

        assert result.exit_code == 0, result.output
        dropped = REQUEST_STAGES if flags else set()
        expected = [s for s in NIGHTLY_STAGES if s not in dropped]
        assert _stage_names(result.output, "ok") == expected
        if flags:
            reflect.upkeep.assert_not_called()
        else:
            stages, today = reflect.upkeep.call_args.args
            assert isinstance(stages, Stages) and today == date.today()


def test_reflect_names_the_leagues_it_takes_when_given_another():
    result = CliRunner().invoke(nightly.run, ["--league", "nba"])

    assert result.exit_code == 2, result.output
    assert "'nba' is not one of 'NBA'" in result.output


def test_reflect_hands_each_stage_the_stats_history_and_clock_it_reads(reflect):
    result = CliRunner().invoke(nightly.run)

    assert result.exit_code == 0, result.output
    stats = {"NFL": reflect.league}
    reflect.fit.assert_called_once_with(reflect.history, stats)
    # A failed fetch of the links costs the night no table: the stage gets the loaded stats.
    reflect.links.assert_called_once_with(stats)
    warmed, archive, now = reflect.prewarm.call_args.args
    assert warmed == stats and archive == "the archive"
    # The pre-warm reads the games as of now, on the scoring runs' clock: naive UTC.
    assert abs(now - pd.Timestamp.now(tz="UTC").tz_localize(None)) < pd.Timedelta(minutes=1)
    # The replay grades each finished game on the table that served it, so it runs on the
    # same clock as the refit after it; the health check reads what both left.
    reflect.replay.assert_called_once_with(stats, reflect.history, "the archive", now)
    reflect.refit.assert_called_once_with(stats, now)
    reflect.health.assert_called_once_with(stats, now)
    # The scorecard grades the window the EV fit read.
    reflect.scores.assert_called_once_with(reflect.fit.return_value)


def test_a_failed_stage_skips_what_needs_it_the_rest_run_and_reflect_exits_1(reflect):
    reflect.league.update.side_effect = ConnectionError("stats API timed out")
    reflect.grade.side_effect = ValueError("history.parquet is empty or missing")

    result = CliRunner().invoke(nightly.run)

    assert result.exit_code == 1
    assert _stage_names(result.output, "fail") == ["update NFL", "grade history"]
    # A league whose update failed grades on its stored gamelog.
    assert reflect.grade.call_args.args == ({"NFL": reflect.league},)
    assert _stage_names(result.output, "skip") == [
        "closing lines",
        "live metrics",
        "realized by side",
        "live gap",
        "entry replay",
        "profit sim",
        "calibration",
        "play record",
        "ev fit",
        "sim replay",
        "pair mix",
        "pillar scores",
    ]
    # The meta is written whatever failed: it is where the dashboard learns of it.
    assert {"grade parlays", "resolve meta", "book weights", "sim prewarm", "sim health"} <= set(
        _stage_names(result.output, "ok")
    )


def test_a_failed_grade_or_settle_stage_reads_failed_in_the_closing_line_and_the_meta(
    reflect, monkeypatch, tmp_path
):
    """Once "Parlays: None resolved." and a null count, which a quiet night's zero also read as."""

    def write_meta_under_tmp_path(*args, **kwargs):
        # Only for this call: the stages after it read their config through the same lookup.
        with monkeypatch.context() as writing:
            writing.setattr(nightly.pkg_resources, "files", lambda _pkg: tmp_path)
            _WRITE_RESOLVE_META(*args, **kwargs)

    (tmp_path / "runtime").mkdir()
    monkeypatch.setattr(nightly, "write_resolve_meta", write_meta_under_tmp_path)
    graded = pd.DataFrame({"League": ["NFL", "NFL"], "Actual": [1.0, float("nan")]})
    reflect.grade.return_value = (graded, 4)
    monkeypatch.setattr(nightly, "resolve_user_slips", MagicMock(return_value=(2, 1)))
    nights = [
        ({}, [], "History: 4 resolved. Parlays: 0 resolved. Slips: 2 graded, 1 cleared."),
        (
            {
                "_resolve_parlays": OSError("parlay partition unreadable"),
                "resolve_ledger": KeyError,
            },
            ["parlays", "ledger"],
            "History: 4 resolved. Parlays: failed. Slips: 2 graded, 1 cleared. Ledger: failed.",
        ),
        (
            {"grade_history": ValueError("history.parquet is empty or missing")},
            ["history"],
            "History: failed. Parlays: 0 resolved.",
        ),
    ]
    for errors, failed, closing in nights:
        with monkeypatch.context() as night:
            for step, error in errors.items():
                night.setattr(nightly, step, MagicMock(side_effect=error))
            result = CliRunner().invoke(nightly.run)

        assert result.exit_code == bool(failed), result.output
        assert f"Done. {closing}" in result.output
        assert "None" not in result.output.split("Done. ")[1]
        meta = json.loads((tmp_path / "runtime" / "resolve_meta.json").read_text())
        assert meta["failed"] == failed
        assert meta["history_pending"] == (None if "history" in failed else 1)


def test_latest_weekday_is_on_or_before_today():
    cases = [
        (THURSDAY, upkeep.FP_WEEKDAY, THURSDAY),
        (date(2026, 12, 9), upkeep.FP_WEEKDAY, date(2026, 12, 3)),
        (date(2027, 1, 2), upkeep.FP_WEEKDAY, date(2026, 12, 31)),
        (date(2026, 12, 7), upkeep.CTG_WEEKDAY, date(2026, 12, 7)),
        (date(2026, 12, 13), upkeep.CTG_WEEKDAY, date(2026, 12, 7)),
    ]
    for today, weekday, latest in cases:
        assert upkeep.latest_weekday(today, weekday) == latest, today


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    monkeypatch.setattr(stages_module, "STAGE_STAMPS_PATH", tmp_path / "stage_stamps.json")
    mocks = MagicMock()
    monkeypatch.setattr(upkeep, "backfill_historical_odds", mocks.backfill)
    monkeypatch.setattr(upkeep, "backfill_early_windows", mocks.early)
    monkeypatch.setattr(upkeep, "fp_fetch", mocks.fp)
    monkeypatch.setattr(upkeep, "ctg_fetch", mocks.ctg)
    monkeypatch.setattr(upkeep, "subprocess", mocks.subprocess)
    monkeypatch.setattr(upkeep, "headshots", mocks.headshots)
    return mocks


def _ran(jobs):
    return [name for name, _, _ in jobs.mock_calls]


def _stamp(tmp_path, day, names=("fp fetch", "ctg fetch", "gate status", "headshots")):
    (tmp_path / "stage_stamps.json").write_text(json.dumps(dict.fromkeys(names, day)))


def test_a_first_night_stamps_each_due_stage_and_runs_only_the_backfills(jobs, tmp_path):
    upkeep.run_upkeep(Stages("reflect"), THURSDAY)

    assert _ran(jobs) == ["backfill", "early"]
    jobs.early.assert_called_once_with("odds_api_plus", THURSDAY)
    assert json.loads((tmp_path / "stage_stamps.json").read_text()) == {
        "fp fetch": "2026-12-10",
        "ctg fetch": "2026-12-07",
        "gate status": "2026-12-01",
        "headshots": "2026-12-01",
    }


def test_every_upkeep_stage_past_its_day_runs_in_order(jobs, tmp_path):
    _stamp(tmp_path, "2026-11-01")

    upkeep.run_upkeep(Stages("reflect"), THURSDAY)

    assert _ran(jobs) == ["backfill", "early", "fp", "ctg", "subprocess.run", "headshots"]
    jobs.fp.assert_called_once_with(["run"], standalone_mode=False)
    jobs.ctg.assert_called_once_with(["run"], standalone_mode=False)
    jobs.headshots.assert_called_once_with([], standalone_mode=False)
    jobs.subprocess.run.assert_called_once_with(
        ["bash", str(upkeep.GATE_STATUS_SCRIPT)], check=True
    )
    assert upkeep.GATE_STATUS_SCRIPT.is_file()


def test_a_stage_that_succeeded_on_or_since_its_day_waits_for_the_next(jobs, tmp_path):
    stamps = tmp_path / "stage_stamps.json"
    stamps.write_text(
        json.dumps(
            {
                "fp fetch": "2026-12-10",
                "ctg fetch": "2026-12-06",
                "gate status": "2026-12-01",
                "headshots": "2026-11-30",
            }
        )
    )

    upkeep.run_upkeep(Stages("reflect"), THURSDAY)

    assert _ran(jobs) == ["backfill", "early", "ctg", "headshots"]
    written = json.loads(stamps.read_text())
    assert written["ctg fetch"] == written["headshots"] == date.today().isoformat()
    assert (written["fp fetch"], written["gate status"]) == ("2026-12-10", "2026-12-01")


def test_ctg_fetch_runs_only_november_through_april(jobs, tmp_path):
    for monday, fetches in (
        (date(2026, 10, 26), False),
        (date(2026, 11, 2), True),
        (date(2027, 4, 26), True),
        (date(2027, 5, 3), False),
    ):
        _stamp(tmp_path, "2026-01-01", names=("ctg fetch",))
        jobs.ctg.reset_mock()

        upkeep.run_upkeep(Stages("reflect"), monday)

        assert jobs.ctg.called == fetches, monday


def test_gate_status_waits_on_the_live_metrics_it_reads(jobs, tmp_path):
    _stamp(tmp_path, "2026-11-01", names=("gate status",))
    stages = Stages("reflect")
    stages.run("live metrics", MagicMock(side_effect=ValueError("no settled offers")))

    upkeep.run_upkeep(stages, THURSDAY)

    jobs.subprocess.run.assert_not_called()
    assert stages.skipped == {"gate status": "needs live metrics"}
    assert json.loads((tmp_path / "stage_stamps.json").read_text())["gate status"] == "2026-11-01"


def test_odds_backfill_pulls_the_budget_configs_range_with_the_leftover_only_flags(jobs):
    upkeep.run_upkeep(Stages("reflect"), THURSDAY)

    (args,), kwargs = jobs.backfill.call_args
    assert kwargs == {"standalone_mode": False}
    params = bho.main.make_context("backfill", list(args)).params
    pull = odds_budget.BUDGET_CFG["backfill"]
    assert params["league"] == pull["league"]
    assert params["markets"].split(",") == pull["markets"]
    assert (params["start"], params["end"]) == (pull["start"], pull["end"])
    assert params["dates_from"].split(",") == pull["dates_from"]
    assert params["key_name"] == "odds_api_plus"
    assert params["props_only"] and params["newest_first"] and params["surplus_only"]


def test_the_backfill_reads_its_dates_beside_the_archive_reflect_holds(tmp_path, monkeypatch):
    db = tmp_path / "archive.duckdb"
    bought = []
    quota = SimpleNamespace(headers={"X-Requests-Remaining": "5000"})
    props = {"NFL": {"player_pass_yds": "passing yards"}}
    monkeypatch.setattr(bho, "ARCHIVE_DB", db)
    monkeypatch.setattr(bho, "PROGRESS_PATH", tmp_path / "progress.json")
    monkeypatch.setattr(bho, "Archive", MagicMock())
    monkeypatch.setattr(bho, "_load_keys_and_props", lambda *_: ({"odds_api_plus": "key"}, props))
    monkeypatch.setattr(bho, "get_with_retry", lambda url, params=None: quota)
    monkeypatch.setattr(odds_budget, "backfill_allowance", lambda now, remaining, cfg: 21)
    monkeypatch.setattr(
        bho, "get_props", lambda archive, apikey, props, **kwargs: bought.append(kwargs["date"])
    )
    november = ["--start", "2026-11-01", "--end", "2026-11-30", "--dates-from", "Moneyline"]
    leftover_pull = ["--key-name", "odds_api_plus", "--props-only", "--surplus-only"]
    # The read-write connection Archive() keeps open for the rest of reflect.
    with duckdb.connect(str(db)) as held:
        held.execute("CREATE TABLE odds (league TEXT, market TEXT, game_date DATE, entity TEXT)")
        held.executemany(
            "INSERT INTO odds VALUES (?, ?, ?, ?)",
            [("NFL", "Moneyline", SUNDAY, team) for team in ("Bal", "Kc")],
        )

        result = CliRunner().invoke(bho.main, [*november, *leftover_pull])

    assert result.exit_code == 0, result.output
    assert [as_of.date() for as_of in bought] == [SUNDAY]
    # The events call, then one market at 10 a game for the one game held and one over.
    assert "21 spare -> 1 date(s), priced at most 21 credits" in result.output
