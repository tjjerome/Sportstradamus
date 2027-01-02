"""The Odds API jobs: ``vigil``'s close-line pass, ``confer``'s stages and the league-activity
classifier behind the budget governor.

``vigil``'s pass pins which games of the ``upcoming_events`` ledger a tick fetches (each from
shortly before the last scoring run that can record it, past-commence pruning, and the no-op
tick that calls no API, takes no lock and writes nothing), the plus-key routing with its one-shot margin-key fallback, and the capture spool:
every fetch is spooled before it is archived, a busy archive lock leaves it there, and a later
tick archives it at its stored fetch time and its game's Chicago date. No test lets the pass
write the ledger, which broad confer owns.

``confer``: a failed stage does not stop the rest, a budget skip is no failure, and a due
ledger slot commits after the fetches, never from a fixture run.

``classify_league_activity`` feeds the governor and the prophecize, meditate and bet pickem
update gates: the tier assignment from events-feed commence times, the opening night captured
only on a return from an off-season, the season-end idle record, the previous-record carry on
a failed events fetch, and the persisted snapshot at ``helpers.io.LEAGUE_ACTIVITY_PATH``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from sportstradamus import moneylines
from sportstradamus.cli import cli
from sportstradamus.helpers import io, odds_budget, stat_map
from sportstradamus.helpers.locks import ARCHIVE_LOCK_FILE, LOCK_DIR_ENV, file_lock
from sportstradamus.helpers.stages import DEADLINE_ENV

_PROPS = {"NBA": {"player_points": "PTS"}}
_KEYS = {"odds_api": "fake-margin", "odds_api_plus": "fake-plus"}


# The tick ten minutes before a scoring run (``moneylines.SCORING_MINUTE``).
_TICK = datetime(2026, 10, 22, 23, 10, tzinfo=UTC)


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return _TICK.astimezone(tz)


def _event(minutes, event_id, league="NBA", sport_key="basketball_nba"):
    commence = _TICK + timedelta(minutes=minutes)
    return {
        "sport_key": sport_key,
        "event_id": event_id,
        "league": league,
        "commence_time": commence.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _event_url(event_id, sport="basketball_nba"):
    return moneylines.ODDS_API_EVENT_ODDS_URL.format(sport=sport, eventId=event_id)


class _FakeResponse:
    def __init__(self, payload, status_code=HTTPStatus.OK):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeArchive:
    def __init__(self, write_error):
        self.write_calls = 0
        self.write_error = write_error

    def write(self):
        self.write_calls += 1
        if self.write_error is not None:
            raise self.write_error


def _ok_get(url, params=None):
    return _FakeResponse({"url": url})


def _no_api(url, params=None):
    raise AssertionError(f"unexpected API call {url}")


def _wire(monkeypatch, tmp_path, events, fake_get, spooled=(), write_error=None):
    """Wire the pass's collaborators in memory; returns the trackers the tests read.

    The spool round-trips through JSON on every read and write, as the file does.
    """
    monkeypatch.setattr(odds_budget, "ODDS_USAGE_LEDGER_PATH", tmp_path / "ledger.jsonl")
    monkeypatch.setenv(LOCK_DIR_ENV, str(tmp_path))
    # get_logger writes its logs/ under the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(moneylines, "read_keys", lambda: _KEYS)
    monkeypatch.setattr(moneylines, "datetime", _Clock)
    monkeypatch.setitem(moneylines.stat_map, "Odds API", _PROPS)
    wired = SimpleNamespace(
        spool=json.loads(json.dumps(list(spooled))),
        spool_writes=0,
        archives=[],
        archived=[],
        lock_path=tmp_path / Path(ARCHIVE_LOCK_FILE).name,
    )

    def _write_spool(captures):
        wired.spool = json.loads(json.dumps(captures))
        wired.spool_writes += 1

    def _archive():
        wired.archives.append(_FakeArchive(write_error))
        return wired.archives[-1]

    def _write_ledger(events):
        raise AssertionError("close-lines wrote upcoming_events.json")

    def _archive_event_props(archive, game, league, props, game_date, observed_at):
        wired.archived.append((game["url"], league, game_date, observed_at))

    monkeypatch.setattr(moneylines, "read_upcoming_events", lambda: [dict(e) for e in events])
    monkeypatch.setattr(moneylines, "write_upcoming_events", _write_ledger)
    monkeypatch.setattr(
        moneylines, "read_close_line_captures", lambda: json.loads(json.dumps(wired.spool))
    )
    monkeypatch.setattr(moneylines, "write_close_line_captures", _write_spool)
    monkeypatch.setattr(moneylines, "Archive", _archive)
    monkeypatch.setattr(moneylines, "archive_event_props", _archive_event_props)
    monkeypatch.setattr(moneylines, "get_with_retry", fake_get)
    return wired


def _vigil() -> None:
    """One ``vigil`` tick, as cron runs it."""
    result = CliRunner().invoke(moneylines.vigil, [], catch_exceptions=False)
    assert result.exit_code == 0, result.output


def test_close_lines_fetches_each_game_ahead_of_its_last_scoring_run(monkeypatch, tmp_path) -> None:
    # The run ten minutes off is the last to publish in time for a game up to 94 minutes
    # out; a nearer game was due earlier and is still fetched, one past it waits an hour.
    events = [
        _event(-10, "past"),
        _event(2, "soon"),
        _event(20, "due1"),
        _event(35, "due2"),
        _event(94, "due3"),
        _event(95, "later"),
    ]
    calls, markets = [], set()

    def fake_get(url, params=None):
        calls.append(url)
        markets.update(params["markets"].split(","))
        return _FakeResponse({"url": url})

    wired = _wire(monkeypatch, tmp_path, events, fake_get)

    _vigil()

    assert calls == [_event_url("due1"), _event_url("due2"), _event_url("due3")]
    # The closing pass skips the books' alternate ladders to save credits.
    assert {"totals", "spreads"} <= markets
    assert not any(market.startswith("alternate_") for market in markets)
    assert [url for url, *_ in wired.archived] == calls
    assert [archive.write_calls for archive in wired.archives] == [1]
    # Archived captures stay spooled without their payload until their games start.
    assert [(c["event_id"], c["game"]) for c in wired.spool] == [
        ("due1", None),
        ("due2", None),
        ("due3", None),
    ]


def test_close_lines_opens_a_capture_a_quarter_hour_before_its_first_read(
    monkeypatch, tmp_path, subtests
) -> None:
    # (tick in UTC, minutes to the start, fetched): Central is five hours behind in October.
    cases = [
        # Its training row reads an hour before the start, ahead of the run at 19:20 Central.
        (datetime(2026, 10, 22, 23, 30, tzinfo=UTC), 75, True),
        (datetime(2026, 10, 22, 23, 30, tzinfo=UTC), 76, False),
        # A 22:00 start has no run after 20:20 Central, so that one prices it.
        (datetime(2026, 10, 23, 1, 0, tzinfo=UTC), 120, False),
        (datetime(2026, 10, 23, 1, 10, tzinfo=UTC), 110, True),
    ]
    for tick, minutes, fetched in cases:
        with subtests.test(tick=tick.isoformat(), minutes=minutes):
            monkeypatch.setattr(sys.modules[__name__], "_TICK", tick)
            calls = []

            def fake_get(url, params=None, calls=calls):
                calls.append(url)
                return _FakeResponse({"url": url})

            _wire(monkeypatch, tmp_path, [_event(minutes, "game")], fake_get)

            _vigil()

            assert bool(calls) is fetched


def test_close_lines_tick_with_nothing_due_touches_nothing(monkeypatch, tmp_path) -> None:
    archived = _event(15, "archived")
    events = [_event(-10, "past"), _event(2, "soon"), archived, _event(95, "later")]
    spooled = [{**archived, "observed_at": "2026-10-22T23:40:00", "game": None}]
    wired = _wire(monkeypatch, tmp_path, events, _no_api, spooled=spooled)

    _vigil()

    assert wired.archives == []
    assert wired.spool_writes == 0
    assert not wired.lock_path.exists()


def test_close_lines_spools_the_capture_while_the_archive_lock_is_busy(
    monkeypatch, tmp_path
) -> None:
    wired = _wire(monkeypatch, tmp_path, [_event(10, "due1")], _ok_get)
    monkeypatch.setattr(moneylines, "CLOSE_LINES_LOCK_WAIT_S", 0)

    with file_lock(ARCHIVE_LOCK_FILE, timeout_s=0, label="prophecize", contention_hint=""):
        _vigil()

    assert wired.archives == []
    [capture] = wired.spool
    assert (capture["event_id"], capture["game"]["url"]) == ("due1", _event_url("due1"))
    # Naive UTC, the stamp the archive stages.
    fetched = datetime.fromisoformat(capture["observed_at"])
    assert fetched == _TICK.replace(tzinfo=None)


def test_close_lines_archives_a_spooled_capture_at_its_fetch_time(monkeypatch, tmp_path) -> None:
    # Still inside its window: only the spool keeps it from a second paid fetch.
    event = _event(10, "due1")
    fetched = datetime(2026, 10, 22, 23, 41, 7)
    spooled = [{**event, "observed_at": fetched.isoformat(), "game": {"url": "spooled"}}]
    wired = _wire(monkeypatch, tmp_path, [event], _no_api, spooled=spooled)

    _vigil()

    assert [(url, observed_at) for url, _, _, observed_at in wired.archived] == [
        ("spooled", fetched)
    ]
    assert [c["game"] for c in wired.spool] == [None]


def test_close_lines_archives_a_started_game_under_its_chicago_date(monkeypatch, tmp_path) -> None:
    started = {
        "sport_key": "basketball_nba",
        "event_id": "started",
        "league": "NBA",
        "commence_time": "2026-10-22T00:15:00Z",
        "observed_at": "2026-10-21T23:55:00",
        "game": {"url": "spooled"},
    }
    wired = _wire(monkeypatch, tmp_path, [], _no_api, spooled=[started])

    _vigil()

    # 00:15 UTC tips off at 7:15 pm the evening before in Chicago.
    assert wired.archived == [("spooled", "NBA", "2026-10-21", datetime(2026, 10, 21, 23, 55))]
    assert wired.spool == []


def test_close_lines_falls_back_to_margin_key_once(monkeypatch, tmp_path) -> None:
    events = [_event(10, "due1"), _event(20, "due2")]
    calls = []

    def fake_get(url, params=None):
        calls.append((url, params["apiKey"]))
        if params["apiKey"] == _KEYS["odds_api_plus"]:
            raise moneylines.OddsAPIAuthError("plus key exhausted")
        return _FakeResponse({"url": url})

    wired = _wire(monkeypatch, tmp_path, events, fake_get)

    _vigil()

    assert calls == [
        (_event_url("due1"), "fake-plus"),
        (_event_url("due1"), "fake-margin"),
        (_event_url("due2"), "fake-margin"),
    ]
    assert [url for url, *_ in wired.archived] == [_event_url("due1"), _event_url("due2")]


def test_close_lines_archive_failure_raises_and_keeps_the_spool(monkeypatch, tmp_path) -> None:
    wired = _wire(
        monkeypatch,
        tmp_path,
        [_event(10, "due1")],
        _ok_get,
        write_error=RuntimeError("duckdb write failed"),
    )

    with pytest.raises(RuntimeError, match="duckdb write failed"):
        _vigil()

    assert [c["game"]["url"] for c in wired.spool] == [_event_url("due1")]


def test_close_lines_failed_fetch_stays_due(monkeypatch, tmp_path, caplog) -> None:
    status = HTTPStatus.INTERNAL_SERVER_ERROR
    events = [_event(10, "due1"), _event(20, "due2")]
    calls = []

    def fake_get(url, params=None):
        calls.append(url)
        failed = calls == [_event_url("due1")]
        return _FakeResponse({"url": url}, status_code=status if failed else HTTPStatus.OK)

    wired = _wire(monkeypatch, tmp_path, events, fake_get)

    with caplog.at_level(logging.WARNING, logger="log"):
        _vigil()
    assert [c["event_id"] for c in wired.spool] == ["due2"]
    assert f"due1 us returned status {int(status)}" in caplog.text

    _vigil()
    assert calls == [_event_url("due1"), _event_url("due2"), _event_url("due1")]
    assert [c["event_id"] for c in wired.spool] == ["due2", "due1"]


def test_vigil_runs_the_pass_under_the_close_lines_usage_kind(monkeypatch, tmp_path) -> None:
    # get_logger writes its logs/ under the working directory.
    monkeypatch.chdir(tmp_path)
    runs = []
    monkeypatch.setattr(
        moneylines,
        "_close_lines_pass",
        lambda keys, props: runs.append((odds_budget.run_summary()["kind"], props)),
    )

    result = CliRunner().invoke(cli, ["vigil"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    # The usage ledger's stored kind outlives the job's old close-lines name.
    assert runs == [("close_lines", stat_map["Odds API"])]


def _wire_confer(monkeypatch, tmp_path, admission, slot=None):
    """Stub confer's collaborators; return its archive and the ledger slots it committed."""
    # get_logger writes its logs/ under the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    archive = _FakeArchive(None)
    committed = []
    monkeypatch.setattr(
        moneylines,
        "_resolve_broad_run_leagues",
        lambda keys, log: admission and (*admission, False),
    )
    monkeypatch.setattr(moneylines, "Archive", lambda: archive)
    monkeypatch.setattr(moneylines, "get_moneylines", lambda archive, keys, leagues: archive)
    monkeypatch.setattr(moneylines, "get_props", lambda archive, *args, **kwargs: archive)
    # confer imports the ledger when it reaches the slot, so a stand-in module serves it.
    ledger = SimpleNamespace(due_slot=lambda now: slot, commit_slot=committed.append)
    monkeypatch.setitem(sys.modules, "sportstradamus.strategies.ledger", ledger)
    return archive, committed


def _ended(output):
    """``(status, name)`` of each stage as it ended, in order."""
    lines = [line.split("\t") for line in output.splitlines() if line.startswith("STAGE\t")]
    return [(status, name) for _, status, name, *_ in lines if status != "start"]


def test_a_failed_game_lines_stage_still_fetches_and_archives_the_props(
    monkeypatch, tmp_path
) -> None:
    archive, _ = _wire_confer(monkeypatch, tmp_path, admission=(None, None, False, 0))

    def _down(archive, keys, leagues):
        raise RuntimeError("odds api down")

    monkeypatch.setattr(moneylines, "get_moneylines", _down)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 1
    assert _ended(result.output) == [
        ("ok", "governor"),
        ("fail", "game lines"),
        ("ok", "archive write"),
        ("ok", "props"),
        ("ok", "archive write props"),
    ]
    assert archive.write_calls == 2


def test_a_budget_skip_exits_clean_and_still_commits_the_due_ledger_slot(
    monkeypatch, tmp_path
) -> None:
    _, committed = _wire_confer(
        monkeypatch, tmp_path, admission=(None, None, True, 0), slot="morning"
    )

    def _no_archive():
        raise AssertionError("a budget skip opened the archive")

    monkeypatch.setattr(moneylines, "Archive", _no_archive)

    result = CliRunner().invoke(moneylines.confer, [])

    assert result.exit_code == 0, result.output
    assert _ended(result.output) == [("ok", "governor"), ("ok", "ledger morning")]
    assert committed == ["morning"]


def test_a_fixture_run_fetches_props_only_and_commits_no_ledger_slot(monkeypatch, tmp_path) -> None:
    _, committed = _wire_confer(monkeypatch, tmp_path, admission=None, slot="afternoon")

    result = CliRunner().invoke(moneylines.confer, ["--fixture-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert _ended(result.output) == [("ok", "props"), ("ok", "archive write props")]
    assert committed == []


_NOW = datetime.now(UTC)


def _sport(key, title):
    return {"key": key, "title": title}


def _events_url(sport_key):
    return moneylines.ODDS_API_EVENTS_URL.format(sport=sport_key)


def _commence(days):
    return (_NOW + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _wire_activity(monkeypatch, tmp_path, events_by_sport, previous=None):
    path = tmp_path / "league_activity.json"
    monkeypatch.setattr(io, "LEAGUE_ACTIVITY_PATH", path)
    if previous is not None:
        path.write_text(json.dumps({"updated": _NOW.isoformat(), "leagues": previous}))
    monkeypatch.setattr(moneylines, "get_with_retry", lambda url, params=None: events_by_sport[url])
    return path


def test_classify_tiers_and_persist_snapshot(monkeypatch, tmp_path) -> None:
    events = {
        _events_url("baseball_mlb"): _FakeResponse(
            [{"commence_time": _commence(0.2)}, {"commence_time": _commence(1.2)}]
        ),
        _events_url("americanfootball_nfl"): _FakeResponse([{"commence_time": _commence(10)}]),
        _events_url("icehockey_nhl"): _FakeResponse([{"commence_time": _commence(60)}]),
        _events_url("basketball_wnba"): _FakeResponse([]),
    }
    path = _wire_activity(monkeypatch, tmp_path, events)
    sports = [
        _sport("baseball_mlb", "MLB"),
        _sport("americanfootball_nfl", "NFL"),
        _sport("icehockey_nhl", "NHL"),
        _sport("basketball_wnba", "WNBA"),
    ]

    tiers = moneylines.classify_league_activity("k", sports)

    # Beyond-horizon NHL and empty-slate WNBA are idle: absent entirely.
    assert tiers == {"MLB": "live", "NFL": "preseason"}
    snapshot = json.loads(path.read_text())
    assert set(snapshot) == {"updated", "leagues"}
    assert snapshot["leagues"] == {
        # Mid-season MLB never saw its opener; preseason NFL's earliest
        # upcoming game IS opening night.
        "MLB": {"tier": "live", "next_game": _commence(0.2)},
        "NFL": {"tier": "preseason", "next_game": _commence(10), "opener": _commence(10)},
    }


def test_classify_season_end_leaves_idle_record_with_last_game(monkeypatch, tmp_path) -> None:
    events = {_events_url("basketball_wnba"): _FakeResponse([])}
    previous = {
        "WNBA": {"tier": "live", "next_game": _commence(-0.5), "opener": _commence(-60)},
    }
    path = _wire_activity(monkeypatch, tmp_path, events, previous=previous)

    tiers = moneylines.classify_league_activity("k", [_sport("basketball_wnba", "WNBA")])

    # Feed emptied: the finals game rolls into last_game so Stats.update keeps
    # its post-season ingest tail; the governor stops polling immediately. The
    # opener stays, because a mid-season break empties the feed the same way.
    assert tiers == {}
    assert json.loads(path.read_text())["leagues"] == {
        "WNBA": {"tier": "idle", "last_game": _commence(-0.5), "opener": _commence(-60)}
    }


def test_classify_opener_captured_on_return_from_off_season(monkeypatch, tmp_path) -> None:
    events = {_events_url("icehockey_nhl"): _FakeResponse([{"commence_time": _commence(10)}])}
    previous = {"NHL": {"tier": "idle", "last_game": _commence(-150)}}
    path = _wire_activity(monkeypatch, tmp_path, events, previous=previous)

    moneylines.classify_league_activity("k", [_sport("icehockey_nhl", "NHL")])

    assert json.loads(path.read_text())["leagues"]["NHL"] == {
        "tier": "preseason",
        "next_game": _commence(10),
        "opener": _commence(10),
        "last_game": _commence(-150),
    }


def test_classify_opener_not_recaptured_mid_season(monkeypatch, tmp_path) -> None:
    events = {_events_url("baseball_mlb"): _FakeResponse([{"commence_time": _commence(3)}])}
    previous = {"MLB": {"tier": "idle", "last_game": _commence(-4), "opener": _commence(-100)}}
    path = _wire_activity(monkeypatch, tmp_path, events, previous=previous)

    moneylines.classify_league_activity("k", [_sport("baseball_mlb", "MLB")])

    # The return from an All-Star break tiers preseason (no game within a
    # day) exactly as opening night does; only the gap since the last game
    # tells them apart.
    assert json.loads(path.read_text())["leagues"]["MLB"] == {
        "tier": "preseason",
        "opener": _commence(-100),
        "last_game": _commence(-4),
        "next_game": _commence(3),
    }


def test_classify_failed_fetch_carries_previous_record(monkeypatch, tmp_path) -> None:
    events = {
        _events_url("baseball_mlb"): _FakeResponse(None, HTTPStatus.INTERNAL_SERVER_ERROR),
        _events_url("basketball_nba"): _FakeResponse(None, HTTPStatus.INTERNAL_SERVER_ERROR),
    }
    previous = {"MLB": {"tier": "live", "next_game": _commence(0.5)}}
    path = _wire_activity(monkeypatch, tmp_path, events, previous=previous)
    sports = [_sport("baseball_mlb", "MLB"), _sport("basketball_nba", "NBA")]

    tiers = moneylines.classify_league_activity("k", sports)

    # MLB rides its previous record; NBA had none, so it stays absent.
    assert tiers == {"MLB": "live"}
    assert json.loads(path.read_text())["leagues"] == previous
