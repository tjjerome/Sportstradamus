"""The pair-link store: what two players' play shares in a game, read off its play-by-play.

``stats.pair_links`` stores, one finished game at a time, the NBA's passes (a passer's assists
to a given scorer) and the NHL's goals two teammates both earned a point on off the power play.
Each fetch here answers a payload in the live response's shape, trimmed to the keys the parse
reads; the store sits in a temporary leagues dir and the clock moves only by what the module
sleeps, so nothing touches the network or waits.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from nba_api.stats.endpoints import playbyplayv3

from sportstradamus import nightly
from sportstradamus.stats import StatsNBA, StatsNHL, nba_client, pair_links

_DAY = "2026-01-15"
_NHL_URL = "https://api-web.nhle.com/v1/gamecenter/{}/play-by-play"

_NYK, _OKC, _DEN, _CHA = 1610612752, 1610612760, 1610612743, 1610612766
_BRUNSON, _TOWNS, _HART, _HARTENSTEIN = 1628973, 1626157, 1628404, 1628392
_JOKIC, _PORTER, _MURRAY, _CANCAR = 203999, 1629008, 1627750, 1628427
_SGA, _JALEN, _JAYLIN, _GRANT, _BALL = 1628983, 1631114, 1631119, 1629684, 1630163
# The gamelog's spelling: no generational suffix, and an older row's accent.
_NBA_NAMES = {
    _BRUNSON: "Jalen Brunson",
    _TOWNS: "Karl-Anthony Towns",
    _HART: "Josh Hart",
    _HARTENSTEIN: "Isaiah Hartenstein",
    _JOKIC: "Nikola Jokic",
    _PORTER: "Michael Porter",
    _MURRAY: "Jamal Murray",
    _CANCAR: "Vlatko Čančar",
    _SGA: "Shai Gilgeous-Alexander",
    _JALEN: "Jalen Williams",
    _JAYLIN: "Jaylin Williams",
    _GRANT: "Grant Williams",
    _BALL: "LaMelo Ball",
}

_TOR, _BOS = 10, 6
_MATTHEWS, _NYLANDER, _RIELLY, _MARNER = 8479318, 8477939, 8476853, 8478483
_PASTRNAK, _MARCHAND, _MCAVOY = 8477956, 8473419, 8479325
# A preseason game the day before the first date, the opener on it, then a game a day.
_NHL_DAYS = {
    2025010080: "2025-09-30",
    2025020001: "2025-10-01",
    2025020601: "2026-01-10",
    2025020602: "2026-01-11",
    2025020603: "2026-01-12",
    2025020604: "2026-01-13",
    2025020605: "2026-01-14",
    2025020606: "2026-01-15",
}


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> SimpleNamespace:
    """A clock that moves only by what the module sleeps; nothing here sleeps for real."""
    clock = SimpleNamespace(now=0.0, slept=[])

    def sleep(seconds):
        clock.slept.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(pair_links, "monotonic", lambda: clock.now)
    monkeypatch.setattr(pair_links, "sleep", sleep)
    return clock


@pytest.fixture(autouse=True)
def no_simulation_store(monkeypatch) -> None:
    """The simulation's play-by-play store asks for no game here; its share of the NBA's fetch
    is pinned in test_simulation_basketball_store."""
    monkeypatch.setattr(pair_links.usage, "lacking", lambda league, games: set())


@pytest.fixture
def writes(tmp_path, monkeypatch) -> list:
    """The store lands under ``tmp_path``; each ``_atomic_write_parquet`` call lists its path."""
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    paths = []
    write = pair_links._atomic_write_parquet

    def recorded(frame, path):
        paths.append(path)
        write(frame, path)

    monkeypatch.setattr(pair_links, "_atomic_write_parquet", recorded)
    return paths


def _action(team: int, person: int, action_type: str, description: str) -> dict:
    """A ``PlayByPlayV3`` action, trimmed to the keys the parse reads."""
    return {
        "teamId": team,
        "personId": person,
        "actionType": action_type,
        "description": description,
    }


def _make(team: int, scorer: int, description: str) -> dict:
    return _action(team, scorer, "Made Shot", description)


def _nba_game(game_id: str, *actions: dict) -> dict:
    """``PlayByPlayV3(...).get_dict()`` for one game."""
    return {"meta": {"version": 1}, "game": {"gameId": game_id, "actions": list(actions)}}


def _goal(team: int, situation: str, *earners: int, period: str = "REG") -> dict:
    """An api-web goal, trimmed to the keys the parse reads: its scorer, then any assisters."""
    keys = ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId")
    return {
        "typeDescKey": "goal",
        "periodDescriptor": {"number": 2, "periodType": period},
        "situationCode": situation,
        "details": {"eventOwnerTeamId": team, **dict(zip(keys, earners, strict=False))},
    }


def _nhl_game(game_id: int, *plays: dict) -> dict:
    """api-web's ``gamecenter/{game}/play-by-play``: Toronto at home to Boston."""
    return {"id": game_id, "homeTeam": {"id": _TOR}, "awayTeam": {"id": _BOS}, "plays": list(plays)}


def _links(frame: pd.DataFrame) -> dict[tuple[str, str], float]:
    """The rows' links by ``(one, two)``."""
    return dict(zip(zip(frame["one"], frame["two"], strict=True), frame["links"], strict=True))


def test_nba_assists_are_counted_by_passer_and_scorer():
    """A last name is matched whole: Hartenstein, on the floor too, is no Hart."""
    payload = _nba_game(
        "0022500601",
        _make(_NYK, _TOWNS, "Towns 29' 3PT Jump Shot (3 PTS) (Brunson 1 AST)"),
        _action(_NYK, _HARTENSTEIN, "Rebound", "Hartenstein REBOUND (Off:0 Def:1)"),
        _make(_NYK, _HART, "Hart 3' Driving Layup Shot (2 PTS) (Brunson 2 AST)"),
        _make(_NYK, _TOWNS, "Towns 1' Dunk Shot (5 PTS) (Brunson 3 AST)"),
        _make(_NYK, _BRUNSON, "Brunson 18' Pullup Jump Shot (2 PTS) (Hart 1 AST)"),
    )

    links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {
        (str(_BRUNSON), str(_TOWNS)): 2.0,
        (str(_BRUNSON), str(_HART)): 1.0,
        (str(_HART), str(_BRUNSON)): 1.0,
    }
    assert set(links["game_id"]) == {"0022500601"}
    assert set(links["date"]) == {_DAY}


def test_nba_passer_resolves_with_an_accent_or_a_suffix_in_one_source_only():
    """The feed writes "Jokić" and "Porter Jr." where the gamelog writes "Nikola Jokic" and
    "Michael Porter"; an older gamelog row keeps the accent of "Vlatko Čančar"."""
    payload = _nba_game(
        "0022500602",
        _make(_DEN, _MURRAY, "Murray 26' 3PT Pullup Jump Shot (3 PTS) (Jokić 1 AST)"),
        _make(_DEN, _JOKIC, "Jokić 2' Hook Shot (2 PTS) (Porter Jr. 1 AST)"),
        _action(_DEN, _CANCAR, "Rebound", "Cancar REBOUND (Off:0 Def:1)"),
        _make(_DEN, _PORTER, "Porter Jr. 24' 3PT Jump Shot (3 PTS) (Cancar 1 AST)"),
    )

    links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {
        (str(_JOKIC), str(_MURRAY)): 1.0,
        (str(_PORTER), str(_JOKIC)): 1.0,
        (str(_CANCAR), str(_PORTER)): 1.0,
    }


def test_nba_teammates_sharing_a_last_name_are_told_apart_by_the_first_name_start():
    """OKC dresses Jalen and Jaylin Williams, and the feed writes "Jal." and "Jay."; a bare
    "Williams" on a Charlotte basket is looked for among Charlotte's players only."""
    payload = _nba_game(
        "0022500603",
        _make(_OKC, _SGA, "Gilgeous-Alexander 14' Pullup Jump Shot (2 PTS) (Jal. Williams 1 AST)"),
        _make(_OKC, _JALEN, "Williams 25' 3PT Jump Shot (3 PTS) (Jay. Williams 1 AST)"),
        _make(_OKC, _JAYLIN, "Williams 1' Layup Shot (2 PTS) (Jal. Williams 2 AST)"),
        _action(_CHA, _GRANT, "Rebound", "Williams REBOUND (Off:0 Def:1)"),
        _make(_CHA, _BALL, "Ball 27' 3PT Jump Shot (3 PTS) (Williams 1 AST)"),
    )

    links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {
        (str(_JALEN), str(_SGA)): 1.0,
        (str(_JAYLIN), str(_JALEN)): 1.0,
        (str(_JALEN), str(_JAYLIN)): 1.0,
        (str(_GRANT), str(_BALL)): 1.0,
    }


def test_nba_passer_fitting_no_teammate_or_two_is_left_out_and_counted(caplog):
    """Wiggins is missing from the gamelog, and a bare "Williams" fits both of OKC's."""
    payload = _nba_game(
        "0022500604",
        _make(_OKC, _SGA, "Gilgeous-Alexander 3' Driving Layup Shot (2 PTS) (Wiggins 1 AST)"),
        _make(_OKC, _SGA, "Gilgeous-Alexander 20' Jump Shot (4 PTS) (Williams 1 AST)"),
        _action(_OKC, _JAYLIN, "Rebound", "Williams REBOUND (Off:0 Def:1)"),
        _make(_OKC, _JALEN, "Williams 2' Layup Shot (2 PTS) (Gilgeous-Alexander 1 AST)"),
    )

    with caplog.at_level(logging.INFO, logger="log"):
        links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {(str(_SGA), str(_JALEN)): 1.0}
    assert "NBA game 0022500604: 2 assists left out" in caplog.text


def test_nba_missed_shot_or_free_throw_adds_nothing():
    """The and-one free throw after an assisted dunk links nothing more."""
    payload = _nba_game(
        "0022500605",
        _action(_NYK, _TOWNS, "Missed Shot", "MISS Towns 26' 3PT Jump Shot"),
        _make(_NYK, _TOWNS, "Towns 1' Dunk Shot (2 PTS) (Brunson 1 AST)"),
        _action(_NYK, _TOWNS, "Free Throw", "Towns Free Throw 1 of 1 (3 PTS)"),
        _action(_NYK, _BRUNSON, "Free Throw", "MISS Brunson Free Throw 1 of 2"),
    )

    links = pair_links._nba_links(payload, _DAY, _NBA_NAMES)

    assert _links(links) == {(str(_BRUNSON), str(_TOWNS)): 1.0}


def test_nhl_even_strength_goal_links_each_pair_of_its_point_earners_once():
    """Matthews from Nylander and Rielly at five on five; a pair is stored ``one < two``."""
    payload = _nhl_game(2025020601, _goal(_TOR, "1551", _MATTHEWS, _NYLANDER, _RIELLY))

    links = pair_links._nhl_links(payload, _DAY)

    assert _links(links) == {
        (str(_RIELLY), str(_NYLANDER)): 1.0,
        (str(_RIELLY), str(_MATTHEWS)): 1.0,
        (str(_NYLANDER), str(_MATTHEWS)): 1.0,
    }
    assert (links["one"] < links["two"]).all()
    assert set(links["game_id"]) == {"2025020601"}
    assert set(links["date"]) == {_DAY}


def test_nhl_power_play_goal_links_no_pair():
    """The situation code reads away goalie, away skaters, home skaters, home goalie: Toronto
    scores five on four at home, Boston five on four on the road."""
    payload = _nhl_game(
        2025020602,
        _goal(_TOR, "1451", _MATTHEWS, _NYLANDER, _RIELLY),
        _goal(_BOS, "1541", _PASTRNAK, _MARCHAND),
        _goal(_TOR, "1551", _NYLANDER, _MATTHEWS),
    )

    links = pair_links._nhl_links(payload, _DAY)

    assert _links(links) == {(str(_NYLANDER), str(_MATTHEWS)): 1.0}


def test_nhl_short_handed_goal_links_its_point_earners():
    """Toronto scores four on five at home, Boston four on five on the road."""
    payload = _nhl_game(
        2025020603,
        _goal(_TOR, "1541", _MARNER, _MATTHEWS),
        _goal(_BOS, "1451", _PASTRNAK, _MCAVOY),
    )

    links = pair_links._nhl_links(payload, _DAY)

    assert _links(links) == {
        (str(_MARNER), str(_MATTHEWS)): 1.0,
        (str(_PASTRNAK), str(_MCAVOY)): 1.0,
    }


def test_nhl_shootout_goal_is_ignored():
    """A shootout goal is its shooter's alone and earns no point."""
    payload = _nhl_game(
        2025020604,
        _goal(_TOR, "1551", _MATTHEWS, _MARNER),
        _goal(_BOS, "0101", _PASTRNAK, period="SO"),
        _goal(_TOR, "1010", _NYLANDER, period="SO"),
    )

    links = pair_links._nhl_links(payload, _DAY)

    assert _links(links) == {(str(_MARNER), str(_MATTHEWS)): 1.0}


def _loaded(cls: type, gamelog: pd.DataFrame) -> dict:
    """Reflect's stats for one league: its ``Stats`` with ``gamelog`` loaded, by league."""
    stats = cls()
    stats.gamelog = gamelog
    return {stats.league: stats}


_NBA_LOG_COLUMNS = ["GAME_ID", "GAME_DATE", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION"]


def _nba_log(*games: tuple[str, str]) -> pd.DataFrame:
    """The NBA gamelog as stored: Brunson and Towns, for New York, in each ``(game, date)``."""
    return pd.DataFrame(
        [
            (game, f"{day}T00:00:00", player, _NBA_NAMES[player], "NYK")
            for game, day in games
            for player in (_BRUNSON, _TOWNS)
        ],
        columns=_NBA_LOG_COLUMNS,
    )


def _nhl_log(*games: int) -> pd.DataFrame:
    """The NHL gamelog as stored: Matthews and Nylander, for Toronto, in each game, on its
    ``_NHL_DAYS`` date."""
    return pd.DataFrame(
        [
            (game, _NHL_DAYS[game], str(player), name, "TOR")
            for game in games
            for player, name in ((_MATTHEWS, "Auston Matthews"), (_NYLANDER, "William Nylander"))
        ],
        columns=["gameId", "gameDate", "playerId", "playerName", "team"],
    )


def _nba_site(monkeypatch, answers: dict[str, dict | None]) -> list[str]:
    """Stand stats.nba.com in: each game's payload, ``None`` where ``fetch`` gives up."""
    asked = []

    def fetch(endpoint_cls, **params):
        assert endpoint_cls is playbyplayv3.PlayByPlayV3
        asked.append(params["game_id"])
        payload = answers[params["game_id"]]
        if payload is None:
            raise nba_client.NBAStatsError("PlayByPlayV3 failed after 5 attempts")
        return SimpleNamespace(get_dict=lambda: payload)

    monkeypatch.setattr(nba_client, "fetch", fetch)
    return asked


def _nhl_site(monkeypatch, answers: dict[int, dict]) -> list[tuple[str, int]]:
    """Stand api-web in: each game's payload, ``{}`` where the request fails."""
    calls = []

    def get(url, max_attempts):
        calls.append((url, max_attempts))
        return answers[int(url.split("/")[-2])]

    monkeypatch.setattr(pair_links, "scraper", SimpleNamespace(get=get))
    return calls


def _one_goal(game_id: int) -> dict:
    return _nhl_game(game_id, _goal(_TOR, "1551", _MATTHEWS, _NYLANDER))


def _one_assist(game_id: str) -> dict:
    return _nba_game(
        game_id,
        _action(_NYK, _BRUNSON, "Rebound", "Brunson REBOUND (Off:0 Def:1)"),
        _make(_NYK, _TOWNS, "Towns 1' Dunk Shot (2 PTS) (Brunson 1 AST)"),
    )


def _stored(tmp_path, league: str) -> pd.DataFrame:
    return pd.read_parquet(tmp_path / league / "pair_links.parquet")


def _store(tmp_path, league: str, *games: pd.DataFrame) -> None:
    """The league's store under ``tmp_path``: each game's rows as ``update`` stores them."""
    path = tmp_path / league / "pair_links.parquet"
    path.parent.mkdir()
    pd.concat(games, ignore_index=True).to_parquet(path)


def _passes(game_id: str, day: str, count: int) -> pd.DataFrame:
    """A stored NBA game in which Brunson found Towns ``count`` times, and no one else scored
    off a pass."""
    return pair_links._store_rows(game_id, day, [(str(_BRUNSON), str(_TOWNS))] * count)


def _read(links: pd.DataFrame, one: str, two: str) -> dict[str, float]:
    """``trailing``'s link from ``one`` to ``two``, by date."""
    rows = links[(links["one"] == one) & (links["two"] == two)]
    return dict(zip(rows["date"], rows["link"], strict=True))


def test_every_league_reflect_loaded_is_handed_over_and_only_the_nba_and_nhl_collected(
    tmp_path, writes, monkeypatch
):
    """A league whose play links nothing the pair model reads is passed over untouched: its
    stand-in fails on any attribute read."""
    calls = _nhl_site(monkeypatch, {2025020601: _one_goal(2025020601)})
    asked = _nba_site(monkeypatch, {"0022500601": _one_assist("0022500601")})
    stats = {
        **_loaded(StatsNHL, _nhl_log(2025020601)),
        **_loaded(StatsNBA, _nba_log(("0022500601", "2026-01-15"))),
        "MLB": object(),
    }

    assert pair_links.update(stats) == 2

    assert calls == [(_NHL_URL.format(2025020601), 1)]
    assert asked == ["0022500601"]
    assert _links(_stored(tmp_path, "nhl")) == {(str(_NYLANDER), str(_MATTHEWS)): 1.0}
    assert _links(_stored(tmp_path, "nba")) == {(str(_BRUNSON), str(_TOWNS)): 1.0}


@pytest.mark.parametrize("skip_update", [False, True])
def test_reflect_collects_the_links_last_unless_it_skips_updates(monkeypatch, skip_update):
    """Reflect hands the stats it loaded to ``update`` after every table it writes, so a
    failed fetch costs the night none of them; ``--skip-update`` makes no request."""
    steps = []
    answers = {
        "_load_league_stats": {"NHL": "the league's stats"},
        "_grade_history": ("history", 0),
        "_close_history": "history",
        "_compute_live_metrics": [],
        "fold_overlay": {"pairs": 0, "rakes": 0},
    }
    for step in (
        *answers,
        "_resolve_parlays",
        "_resolve_user_slips",
        "_resolve_ledger",
        "_write_resolve_meta",
        "_atomic_write_parquet",
        "_warn_calibration_divergence",
        "_precompute_realized_by_side",
        "_precompute_live_gap",
        "_precompute_profit_sim",
        "_precompute_calibration",
        "_precompute_play_record",
        "_precompute_live_fit",
        "_refit_book_consensus",
    ):
        monkeypatch.setattr(
            nightly, step, lambda *args, step=step: steps.append(step) or answers.get(step)
        )
    monkeypatch.setattr(pair_links, "update", lambda stats: steps.append(("links", stats)))
    # The simulation's steps around it are pinned in test_simulation_jobs.
    monkeypatch.setattr(nightly, "Archive", lambda: None)
    monkeypatch.setattr(nightly.simulation, "update", lambda stats: None)
    monkeypatch.setattr(nightly.simulation, "refit_due", lambda stats, now: None)
    monkeypatch.setattr(nightly.simulation, "prewarm", lambda stats, archive, now: None)
    monkeypatch.setattr(
        nightly.monitor, "replay_finished", lambda stats, history, archive, now: None
    )
    monkeypatch.setattr(nightly.health, "check", lambda stats, now: "Simulation health: NFL ok")
    monkeypatch.setattr(nightly, "_precompute_pillar_scores", lambda recent: None)
    monkeypatch.setattr(nightly, "run_upkeep", lambda stages, today: None)

    nightly.run.callback(league=None, skip_update=skip_update, history_only=False, log_level="INFO")

    links = [] if skip_update else [("links", {"NHL": "the league's stats"})]
    assert steps[steps.index("_refit_book_consensus") + 1 :] == links


def test_update_fetches_only_the_games_the_store_lacks_newest_first(
    tmp_path, writes, clock, monkeypatch
):
    """The gamelog holds a row a player; each game is asked for once, with one attempt, the
    gap slept before each request."""
    games = (2025020601, 2025020602, 2025020603)
    calls = _nhl_site(monkeypatch, {game: _one_goal(game) for game in games})
    assert pair_links.update(_loaded(StatsNHL, _nhl_log(2025020602))) == 1

    assert pair_links.update(_loaded(StatsNHL, _nhl_log(*games))) == 2

    assert calls == [(_NHL_URL.format(game), 1) for game in (2025020602, 2025020603, 2025020601)]
    assert clock.slept == [pair_links._NHL_REQUEST_GAP_S] * 3
    stored = _stored(tmp_path, "nhl")
    assert sorted(zip(stored["game_id"], stored["date"], strict=True)) == [
        (str(game), _NHL_DAYS[game]) for game in games
    ]
    assert writes == [tmp_path / "nhl" / "pair_links.parquet"] * 2


def test_a_game_with_no_link_is_one_blank_row_and_is_not_fetched_again(
    tmp_path, writes, monkeypatch
):
    """An unassisted make and a miss: nothing links, yet the game is stored."""
    asked = _nba_site(
        monkeypatch,
        {
            "0022500601": _nba_game(
                "0022500601",
                _make(_NYK, _BRUNSON, "Brunson 18' Pullup Jump Shot (2 PTS)"),
                _action(_NYK, _TOWNS, "Missed Shot", "MISS Towns 26' 3PT Jump Shot"),
            )
        },
    )
    stats = _loaded(StatsNBA, _nba_log(("0022500601", "2026-01-15")))

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert asked == ["0022500601"]
    stored = _stored(tmp_path, "nba")
    assert stored[["game_id", "date", "links"]].to_numpy().tolist() == [
        ["0022500601", "2026-01-15", 0.0]
    ]
    assert stored["one"].isna().all() and stored["two"].isna().all()
    assert len(writes) == 1


def test_games_before_the_first_date_are_never_fetched(tmp_path, writes, monkeypatch):
    calls = _nhl_site(monkeypatch, {game: _one_goal(game) for game in (2025010080, 2025020001)})
    stats = _loaded(StatsNHL, _nhl_log(2025010080, 2025020001))

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert calls == [(_NHL_URL.format(2025020001), 1)]


def test_a_failed_fetch_is_not_stored_and_is_tried_again_next_run(
    tmp_path, writes, monkeypatch, caplog
):
    """The newer game's fetch gives up once; the older game is stored on the same run."""
    answers = {"0022500601": _one_assist("0022500601"), "0022500602": None}
    asked = _nba_site(monkeypatch, answers)
    stats = _loaded(StatsNBA, _nba_log(("0022500601", "2026-01-14"), ("0022500602", "2026-01-15")))

    with caplog.at_level(logging.WARNING, logger="log"):
        assert pair_links.update(stats) == 1
    assert "0022500602" in caplog.text
    assert set(_stored(tmp_path, "nba")["game_id"]) == {"0022500601"}

    answers["0022500602"] = _nba_game(
        "0022500602",
        _action(_NYK, _TOWNS, "Rebound", "Towns REBOUND (Off:0 Def:1)"),
        _make(_NYK, _BRUNSON, "Brunson 18' Pullup Jump Shot (2 PTS) (Towns 1 AST)"),
    )
    assert pair_links.update(stats) == 1

    assert asked == ["0022500602", "0022500601", "0022500602"]
    assert _links(_stored(tmp_path, "nba")) == {
        (str(_BRUNSON), str(_TOWNS)): 1.0,
        (str(_TOWNS), str(_BRUNSON)): 1.0,
    }


def test_three_failures_in_a_row_stop_the_run(tmp_path, writes, monkeypatch):
    """Newest first: a failure, a game, then three failures; the oldest game waits for the
    next run, and the one fetched is written."""
    answers = {
        2025020606: {},
        2025020605: _one_goal(2025020605),
        2025020604: {},
        2025020603: {},
        2025020602: {},
        2025020601: _one_goal(2025020601),
    }
    calls = _nhl_site(monkeypatch, answers)

    assert pair_links.update(_loaded(StatsNHL, _nhl_log(*sorted(answers)))) == 1

    assert calls == [(_NHL_URL.format(game), 1) for game in list(answers)[:5]]
    assert set(_stored(tmp_path, "nhl")["game_id"]) == {"2025020605"}
    assert len(writes) == 1


def test_the_budget_stops_new_fetches_and_what_was_fetched_is_written(
    tmp_path, writes, monkeypatch
):
    """The clock moves by the gap slept before each request, so a budget of two and a half
    gaps starts three games; the fourth waits for the next run, whose budget counts from its
    own start."""
    games = (2025020601, 2025020602, 2025020603, 2025020604)
    calls = _nhl_site(monkeypatch, {game: _one_goal(game) for game in games})
    stats = _loaded(StatsNHL, _nhl_log(*games))
    budget = 2.5 * pair_links._NHL_REQUEST_GAP_S

    assert pair_links.update(stats, budget_s=budget) == 3
    assert set(_stored(tmp_path, "nhl")["game_id"]) == {str(game) for game in games[1:]}
    assert pair_links.update(stats, budget_s=budget) == 1

    assert calls == [(_NHL_URL.format(game), 1) for game in reversed(games)]
    assert len(writes) == 2


def test_a_link_is_the_passes_a_game_over_the_pairs_last_fifteen_games_together(tmp_path, writes):
    """Brunson finds Towns 0, 1, 2, 3, 0, 1, ... times over twenty straight games: the link
    is read from the fifth on, over the last fifteen through each, and Towns finds him none."""
    games = [(f"00225007{index:02d}", f"2026-01-{index + 1:02d}") for index in range(20)]
    passes = [index % 4 for index in range(20)]
    _store(
        tmp_path,
        "nba",
        *(_passes(game, day, count) for (game, day), count in zip(games, passes, strict=True)),
    )

    links = pair_links.trailing("NBA", _nba_log(*games), StatsNBA().log_strings)

    days = [day for _, day in games]
    expected = {days[last]: np.mean(passes[max(0, last - 14) : last + 1]) for last in range(4, 20)}
    assert _read(links, "Jalen Brunson", "Karl-Anthony Towns") == pytest.approx(expected)
    assert _read(links, "Karl-Anthony Towns", "Jalen Brunson") == dict.fromkeys(days[4:], 0.0)
    assert list(links.columns) == ["one", "two", "date", "link"]


def test_only_the_games_the_store_holds_count_toward_a_link(tmp_path, writes):
    """Seven games together, the store lacking the second and the fourth: the fifth game it
    holds is the seventh, and the two it lacks count as no game at all."""
    games = [(f"00225008{index:02d}", f"2026-02-{index + 1:02d}") for index in range(7)]
    _store(
        tmp_path,
        "nba",
        *(_passes(game, day, 2) for index, (game, day) in enumerate(games) if index not in (1, 3)),
    )

    links = pair_links.trailing("NBA", _nba_log(*games), StatsNBA().log_strings)

    assert _read(links, "Jalen Brunson", "Karl-Anthony Towns") == {"2026-02-07": 2.0}


def test_games_the_two_did_not_play_together_do_not_count(tmp_path, writes):
    """Towns sits out two of seven games; Hart plays all seven for the other side."""
    games = [(f"00225009{index:02d}", f"2026-03-{index + 1:02d}") for index in range(7)]
    sat_out = {games[1][0], games[4][0]}
    opponent = pd.DataFrame(
        [(game, f"{day}T00:00:00", _HART, "Josh Hart", "BOS") for game, day in games],
        columns=_NBA_LOG_COLUMNS,
    )
    log = pd.concat([_nba_log(*games), opponent], ignore_index=True)
    log = log[~((log["PLAYER_ID"] == _TOWNS) & log["GAME_ID"].isin(sat_out))]
    _store(tmp_path, "nba", *(_passes(game, day, int(game not in sat_out)) for game, day in games))

    links = pair_links.trailing("NBA", log, StatsNBA().log_strings)

    assert _read(links, "Jalen Brunson", "Karl-Anthony Towns") == {"2026-03-07": 1.0}
    assert "Josh Hart" not in {*links["one"], *links["two"]}


def test_an_nhl_link_runs_both_ways(tmp_path, writes):
    """The store holds a shared goal once, the smaller id first; the read gives it each way."""
    games = list(_NHL_DAYS)[1:7]
    one, two = sorted((str(_MATTHEWS), str(_NYLANDER)))
    _store(
        tmp_path,
        "nhl",
        *(
            pair_links._store_rows(str(game), _NHL_DAYS[game], [(one, two)] * shared)
            for game, shared in zip(games, [1, 0, 2, 1, 0, 1], strict=True)
        ),
    )

    links = pair_links.trailing("NHL", _nhl_log(*games), StatsNHL().log_strings)

    expected = {_NHL_DAYS[games[4]]: 4 / 5, _NHL_DAYS[games[5]]: 5 / 6}
    assert _read(links, "Auston Matthews", "William Nylander") == pytest.approx(expected)
    assert _read(links, "William Nylander", "Auston Matthews") == pytest.approx(expected)


def test_a_league_with_no_store_reads_no_link(writes):
    links = pair_links.trailing("NHL", _nhl_log(2025020601), StatsNHL().log_strings)

    assert links.empty
    assert list(links.columns) == ["one", "two", "date", "link"]
