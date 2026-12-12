"""The NBA's play-by-play store: a game's payload as events and stints, summed and stored.

One hand-built game in the feed's shape carries every rule of the parse: Boston at home to
Denver over two periods and an overtime, 14-8. Each fetch answers a payload from memory and
each store sits under a temporary leagues dir, so nothing touches the network or the data dir.
"""

import gzip
import json
import logging
from itertools import pairwise
from types import SimpleNamespace

import pandas as pd
import pytest
from click.testing import CliRunner
from nba_api.stats.endpoints import playbyplayv3

from sportstradamus.scripts import backfill_play_by_play
from sportstradamus.simulation import failures
from sportstradamus.simulation.basketball import pbp, usage
from sportstradamus.stats import StatsNBA, nba_client, pair_links

_GAME, _DAY = "0022500601", "2026-01-15"
_TEAMS = {"BOS": (1610612738, "h"), "DEN": (1610612743, "v"), "NOP": (1610612740, "v")}
# The feed's code for New Orleans is not the gamelog's.
_GAMELOG_CODES = {"NOP": "NO"}
_TATUM, _JAYLEN, _WHITE, _HOLIDAY, _PORZINGIS, _JABARI, _PRITCHARD, _KORNET = range(11, 19)
_JOKIC, _MURRAY, _GORDON, _BRAUN, _PORTER, _WATSON, _STRAWTHER = range(21, 28)
_MURPHY, _ALVARADO, _HAWKINS = range(31, 34)
# A Strawther who left Denver before the game: the gamelog knows him from another night.
_NAMESAKE = 28
_COACH = 999
# Each player's team, the feed's ``playerName`` and the gamelog's ``PLAYER_NAME``: the feed
# keeps an accent and a suffix the gamelog drops, and calls both of Boston's Browns "Brown".
_PLAYERS = {
    _TATUM: ("BOS", "Tatum", "Jayson Tatum"),
    _JAYLEN: ("BOS", "Brown", "Jaylen Brown"),
    _WHITE: ("BOS", "White", "Derrick White"),
    _HOLIDAY: ("BOS", "Holiday", "Jrue Holiday"),
    _PORZINGIS: ("BOS", "Porziņģis", "Kristaps Porzingis"),
    _JABARI: ("BOS", "Brown", "Jabari Brown"),
    _PRITCHARD: ("BOS", "Pritchard", "Payton Pritchard"),
    _KORNET: ("BOS", "Kornet", "Luke Kornet"),
    _JOKIC: ("DEN", "Jokić", "Nikola Jokic"),
    _MURRAY: ("DEN", "Murray", "Jamal Murray"),
    _GORDON: ("DEN", "Gordon", "Aaron Gordon"),
    _BRAUN: ("DEN", "Braun", "Christian Braun"),
    _PORTER: ("DEN", "Porter Jr.", "Michael Porter"),
    _WATSON: ("DEN", "Watson", "Peyton Watson"),
    _STRAWTHER: ("DEN", "Strawther", "Julian Strawther"),
    _NAMESAKE: ("DEN", "Strawther", "Jordan Strawther"),
    _MURPHY: ("NOP", "Murphy III", "Trey Murphy"),
    _ALVARADO: ("NOP", "Alvarado", "Jose Alvarado"),
    _HAWKINS: ("NOP", "Hawkins", "Jordan Hawkins"),
}
# What the game's actions sum to, by player; a stat not listed is 0. Kornet plays its last
# thirty seconds of the first period and nothing else, so the gamelog has no row of his.
_BOX = {
    _TATUM: {"PTS": 5, "FGM": 2, "FGA": 3, "FG3M": 1, "FG3A": 1, "AST": 1, "TOV": 1},
    _JAYLEN: {"FGA": 1, "FG3A": 1, "OREB": 1, "DREB": 1, "AST": 1, "STL": 1, "TOV": 1, "PF": 1},
    _WHITE: {"PTS": 2, "FGA": 1, "FTM": 2, "FTA": 2, "AST": 1, "PF": 1},
    _HOLIDAY: {"FGA": 1, "FG3A": 1, "DREB": 1, "PF": 1},
    _PORZINGIS: {"PTS": 2, "FGM": 1, "FGA": 1, "AST": 1, "BLK": 1},
    _JABARI: {"PTS": 5, "FGM": 2, "FGA": 2, "FG3M": 1, "FG3A": 1},
    _PRITCHARD: {},
    _JOKIC: {"PTS": 4, "FGM": 2, "FGA": 3, "AST": 1},
    _MURRAY: {"PTS": 1, "FGA": 2, "FG3A": 2, "FTM": 1, "FTA": 1, "AST": 1, "STL": 1, "TOV": 1},
    _GORDON: {"FGA": 1, "DREB": 1},
    _BRAUN: {"PTS": 2, "FGM": 1, "FGA": 1, "TOV": 1, "PF": 1},
    _PORTER: {"PTS": 1, "FTM": 1, "FTA": 2, "DREB": 1, "PF": 1},
    _WATSON: {"DREB": 1, "BLK": 1},
    _STRAWTHER: {},
}
_SECONDS = {
    _TATUM: 1200,
    _JAYLEN: 1740,
    _WHITE: 1740,
    _HOLIDAY: 1500,
    _PORZINGIS: 1410,
    _JABARI: 840,
    _PRITCHARD: 240,
    _KORNET: 30,
    _JOKIC: 1740,
    _MURRAY: 1740,
    _GORDON: 1020,
    _BRAUN: 1740,
    _PORTER: 1680,
    _WATSON: 720,
    _STRAWTHER: 60,
}


def _action(period, clock, who, kind, text, sub="", value=0, score=("", ""), **overrides) -> dict:
    """A ``PlayByPlayV3`` action, trimmed to the keys the parse reads.

    ``who`` is a player's id, a tricode for a team's own action (the feed writes the team's
    id as the person, and no team), or None for an action of nobody's.
    """
    minutes, seconds = clock.split(":")
    team = _PLAYERS[who][0] if who in _PLAYERS else who
    team_id, side = _TEAMS.get(team, (0, ""))
    return {
        "period": period,
        "clock": f"PT{int(minutes):02d}M{float(seconds):05.2f}S",
        "teamId": team_id if who in _PLAYERS else 0,
        "teamTricode": team if who in _PLAYERS else "",
        "personId": who if who in _PLAYERS else team_id,
        "playerName": _PLAYERS[who][1] if who in _PLAYERS else "",
        "location": side,
        "actionType": kind,
        "subType": sub,
        "description": text,
        "shotValue": value,
        "scoreHome": str(score[0]),
        "scoreAway": str(score[1]),
    } | overrides


def _first_period() -> list[dict]:
    return [
        _action(1, "12:00", None, "period", "Start of 1st Period", "start", score=(0, 0)),
        _action(1, "12:00", _PORZINGIS, "Jump Ball", "Jump Ball Porzingis vs. Jokic"),
        _action(
            1, "11:40", _TATUM, "Made Shot", "Tatum 26' 3PT Jump Shot (3 PTS) (Jay. Brown 1 AST)",
            "Jump Shot", 3, (3, 0),
        ),
        _action(1, "11:20", _JOKIC, "Missed Shot", "MISS Jokic 5' Hook Shot", "Hook Shot", 2),
        _action(1, "11:20", _PORZINGIS, "", "Porzingis BLOCK (1 BLK)"),
        _action(1, "11:18", "DEN", "Rebound", "Nuggets Rebound", "Unknown"),
        _action(1, "11:05", _MURRAY, "Turnover", "Murray Bad Pass Turnover (P1.T1)", "Bad Pass"),
        _action(1, "11:05", _JAYLEN, "", "Brown STEAL (1 STL)"),
        _action(1, "10:50", _HOLIDAY, "Missed Shot", "MISS Holiday 25' 3PT Jump Shot", value=3),
        _action(1, "10:48", _GORDON, "Rebound", "Gordon REBOUND (Off:0 Def:1)", "Unknown"),
        _action(
            1, "10:30", _BRAUN, "Made Shot", "Braun 2' Cutting Layup Shot (2 PTS) (Jokic 1 AST)",
            "Cutting Layup Shot", 2, (3, 2),
        ),
        _action(1, "10:10", _WHITE, "Foul", "White S.FOUL (P1.T1)", "Shooting"),
        _action(
            1, "10:10", _PORTER, "Free Throw", "MISS Porter Jr. Free Throw 1 of 2",
            "Free Throw 1 of 2",
        ),
        _action(1, "10:10", "DEN", "Rebound", "Nuggets Rebound", "Normal Rebound"),
        _action(
            1, "10:10", _PORTER, "Free Throw", "Porter Jr. Free Throw 2 of 2 (1 PTS)",
            "Free Throw 2 of 2", score=(3, 3),
        ),
        _action(1, "9:00", _TATUM, "Substitution", "SUB: Jab. Brown FOR Tatum"),
        _action(
            1, "8:30", _JABARI, "Made Shot", "Brown 2' Layup Shot (2 PTS) (Porzingis 1 AST)",
            "Layup Shot", 2, (5, 3),
        ),
        _action(1, "8:00", None, "Foul", "Joe Mazzulla Foul:T.FOUL", "Technical", personId=_COACH),
        _action(1, "8:00", None, "Instant Replay", "Instant Replay", "Support Ruling"),
        _action(
            1, "8:00", _MURRAY, "Free Throw", "Murray Free Throw Technical (1 PTS)",
            "Free Throw Technical", score=(5, 4),
        ),
        _action(1, "6:00", _GORDON, "Substitution", "SUB: Watson FOR Gordon"),
        _action(1, "4:00", _HOLIDAY, "Substitution", "SUB: Pritchard FOR Holiday"),
        _action(1, "0:30", _PORZINGIS, "Substitution", "SUB: Kornet FOR Porzingis"),
        _action(1, "0:00.7", None, "Heave", "CELTICS Heave", "Team Field Goal Attempt", location="h"),
        _action(1, "0:00.7", None, "", "Watson BLOCK (1 BLK)", location="v"),
        _action(1, "0:00", "BOS", "Rebound", "CELTICS Rebound", "Unknown"),
        _action(1, "0:00", None, "period", "End of 1st Period", "end"),
    ]  # fmt: skip


def _second_period() -> list[dict]:
    return [
        _action(2, "12:00", None, "period", "Start of 2nd Period", "start"),
        _action(
            2, "11:30", _TATUM, "Made Shot", "Tatum 8' Driving Layup Shot (5 PTS)", value=2,
            score=(7, 4),
        ),
        _action(
            2, "11:00", _JOKIC, "Made Shot", "Jokic 3' Hook Shot (2 PTS) (Murray 1 AST)", value=2,
            score=(7, 6),
        ),
        _action(2, "10:40", _WHITE, "Missed Shot", "MISS White 12' Pullup Jump Shot", value=2),
        _action(2, "10:38", _JAYLEN, "Rebound", "Brown REBOUND (Off:1 Def:1)", "Unknown"),
        _action(2, "10:30", _JAYLEN, "Missed Shot", "MISS Brown 24' 3PT Jump Shot", value=3),
        _action(2, "10:28", _PORTER, "Rebound", "Porter Jr. REBOUND (Off:0 Def:1)", "Unknown"),
        _action(2, "10:00", _BRAUN, "Turnover", "Braun Traveling Turnover (P1.T2)", "Traveling"),
        _action(2, "9:30", _HOLIDAY, "Foul", "Holiday P.FOUL (P1.T1)", "Personal"),
        _action(
            2, "9:00", _PORZINGIS, "Made Shot", "Porzingis 1' Dunk Shot (2 PTS) (Tatum 1 AST)",
            value=2, score=(9, 6),
        ),
        _action(2, "8:00", _JABARI, "Foul", "Brown T.FOUL (P1.T3)", "Technical", location=""),
        _action(2, "7:00", _BRAUN, "Foul", "Braun Defense 3 Second (P1.T2)", "Defense 3 Second"),
        _action(2, "6:00", _GORDON, "Substitution", "SUB: Watson FOR Gordon"),
        _action(2, "5:40", _TATUM, "Missed Shot", "MISS Tatum 15' Fadeaway Jump Shot", value=2),
        _action(2, "5:38", _WATSON, "Rebound", "Watson REBOUND (Off:0 Def:1)", "Unknown"),
        _action(2, "5:10", _MURRAY, "Missed Shot", "MISS Murray 27' 3PT Jump Shot", value=3),
        _action(2, "5:08", _JAYLEN, "Rebound", "Brown REBOUND (Off:1 Def:1)", "Unknown"),
        _action(2, "0:00", None, "period", "End of 2nd Period", "end"),
    ]  # fmt: skip


def _overtime() -> list[dict]:
    return [
        _action(5, "5:00", None, "period", "Start of 1st OT", "start"),
        _action(
            5, "4:40", _JABARI, "Made Shot", "Brown 25' 3PT Jump Shot (5 PTS) (White 1 AST)",
            value=3, score=(12, 6),
        ),
        _action(5, "4:20", _GORDON, "Missed Shot", "MISS Gordon 4' Layup", value=2),
        _action(5, "4:18", _HOLIDAY, "Rebound", "Holiday REBOUND (Off:0 Def:1)", "Unknown"),
        _action(5, "4:00", _TATUM, "Turnover", "Tatum Lost Ball Turnover (P1.T1)", "Lost Ball"),
        _action(5, "4:00", _MURRAY, "", "Murray STEAL (1 STL)"),
        _action(5, "3:40", _JOKIC, "Made Shot", "Jokic 2' Layup (4 PTS)", value=2, score=(12, 8)),
        _action(5, "3:00", _JAYLEN, "Foul", "Brown OFF.Foul (P2.T1)", "Offensive"),
        _action(
            5, "3:00", _JAYLEN, "Turnover", "Brown Offensive Foul Turnover (P1.T2)",
            "Offensive Foul Turnover",
        ),
        _action(5, "2:30", _BRAUN, "Foul", "Braun S.FOUL (P1.T1)", "Shooting"),
        _action(
            5, "2:30", _WHITE, "Free Throw", "White Free Throw 1 of 2 (1 PTS)", "Free Throw 1 of 2",
            score=(13, 8),
        ),
        _action(
            5, "2:30", _WHITE, "Free Throw", "White Free Throw 2 of 2 (2 PTS)", "Free Throw 2 of 2",
            score=(14, 8),
        ),
        _action(5, "2:00", _MURRAY, "Missed Shot", "MISS Murray 26' 3PT Jump Shot", value=3),
        _action(5, "1:58", "BOS", "Rebound", "Celtics Rebound", "Unknown"),
        _action(5, "1:00", _PORTER, "Substitution", "SUB: Strawther FOR Porter Jr."),
        _action(5, "1:00", _PORTER, "Foul", "Porter Jr. P.FOUL (P1.T2)", "Personal"),
        _action(5, "0:00", None, "period", "End of 1st OT", "end"),
    ]  # fmt: skip


def _numbered(game_id: str, actions: list[dict]) -> dict:
    """``PlayByPlayV3(...).get_dict()`` for a game of ``actions``."""
    numbered = [action | {"actionId": number} for number, action in enumerate(actions, start=1)]
    return {"meta": {"version": 1}, "game": {"gameId": game_id, "actions": numbered}}


def _payload() -> dict:
    """The hand-built game's payload."""
    return _numbered(_GAME, [*_first_period(), *_second_period(), *_overtime()])


def _quiet_game(game_id: str) -> dict:
    """A payload in which Kornet wins the tip and nothing else happens: no action gives a
    score, so it reads 0-0 throughout."""
    return _numbered(
        game_id,
        [
            _action(1, "12:00", None, "period", "Start of 1st Period", "start"),
            _action(1, "12:00", _KORNET, "Jump Ball", "Jump Ball Kornet vs. Jokic"),
            _action(1, "0:00", None, "period", "End of 1st Period", "end"),
        ],
    )


def _free_throw(clock: str, kind: str, made: bool, score: tuple = ("", "")) -> dict:
    text = f"Alvarado Free Throw {kind} (1 PTS)" if made else f"MISS Alvarado Free Throw {kind}"
    return _action(1, clock, _ALVARADO, "Free Throw", text, f"Free Throw {kind}", score=score)


_PELICANS_GAME = "0022500610"
_PELICANS_BOX = {_MURPHY: {}, _ALVARADO: {"PTS": 7, "FTM": 7, "FTA": 9}, _HAWKINS: {}}


def _pelicans_game() -> dict:
    """New Orleans alone on the floor: Alvarado at the line for every kind of free throw, then
    off for Hawkins, who does nothing."""
    return _numbered(
        _PELICANS_GAME,
        [
            _action(1, "12:00", None, "period", "Start of 1st Period", "start", score=(0, 0)),
            _action(1, "12:00", _MURPHY, "Jump Ball", "Jump Ball Murphy III vs. Jokic"),
            _action(1, "9:00", _MURPHY, "Substitution", "SUB: Alvarado FOR Murphy III"),
            _free_throw("8:00", "1 of 1", True, (0, 1)),
            _free_throw("7:00", "1 of 3", True, (0, 2)),
            _free_throw("7:00", "2 of 3", False),
            _free_throw("7:00", "3 of 3", True, (0, 3)),
            _free_throw("6:00", "Flagrant 1 of 2", True, (0, 4)),
            _free_throw("6:00", "Flagrant 2 of 2", True, (0, 5)),
            _free_throw("5:00", "Clear Path 1 of 2", True, (0, 6)),
            _free_throw("5:00", "Clear Path 2 of 2", False),
            _action(1, "4:58", "NOP", "Rebound", "Pelicans Rebound", "Unknown"),
            _free_throw("4:00", "Technical", True, (0, 7)),
            _action(1, "1:00", _ALVARADO, "Substitution", "SUB: Hawkins FOR Alvarado"),
            _action(1, "0:00", None, "period", "End of 1st Period", "end"),
        ],
    )


def _find(payload: dict, fragment: str) -> dict:
    """The payload's one action whose description holds ``fragment``."""
    (found,) = (a for a in payload["game"]["actions"] if fragment in a["description"])
    return found


def _log_rows(game_id: str, day: str, box: dict[int, dict[str, int]]) -> pd.DataFrame:
    """The gamelog's rows of a game: each player of ``box`` with his stats."""
    return pd.DataFrame(
        [
            {
                "GAME_ID": game_id,
                "GAME_DATE": f"{day}T00:00:00",
                "PLAYER_ID": player,
                "PLAYER_NAME": _PLAYERS[player][2],
                "TEAM_ABBREVIATION": _GAMELOG_CODES.get(_PLAYERS[player][0], _PLAYERS[player][0]),
                **dict.fromkeys(pbp.STATS, 0),
                **stats,
            }
            for player, stats in box.items()
        ]
    )


def _gamelog(*quiet: tuple[str, str]) -> pd.DataFrame:
    """The hand-built game's rows, then a row of Kornet's and of the other Strawther's for each
    ``(game, day)`` of ``quiet``: the gamelog knows both from another night."""
    quiet = quiet or (("0022500590", "2026-01-13"),)
    others = [_log_rows(game, day, {_KORNET: {}, _NAMESAKE: {}}) for game, day in quiet]
    return pd.concat([_log_rows(_GAME, _DAY, _BOX), *others], ignore_index=True)


def _parsed(payload: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = _gamelog()
    return pbp.parse(payload or _payload(), log[log["GAME_ID"] == _GAME], pbp.team_names(log))


def _refusal(payload: dict | None = None, log: pd.DataFrame | None = None) -> str | None:
    """Why the hand-built game, parsed against ``log``, is refused; None where it is kept."""
    log = _gamelog() if log is None else log
    played = log[log["GAME_ID"] == _GAME]
    events, stints = pbp.parse(payload or _payload(), played, pbp.team_names(log))
    return pbp.reconcile(events, stints, played)


@pytest.fixture
def leagues(tmp_path, monkeypatch):
    """Both stores land under ``tmp_path``, and a failed step is recorded there too."""
    monkeypatch.setattr(usage, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return tmp_path


@pytest.fixture
def site(monkeypatch) -> SimpleNamespace:
    """stats.nba.com stood in: ``answers`` by game, ``asked`` in order. Each request takes a
    second of the clock ``pair_links`` reads its budget off."""
    site = SimpleNamespace(answers={}, asked=[], now=0.0)

    def fetch(endpoint_cls, **params):
        assert endpoint_cls is playbyplayv3.PlayByPlayV3
        site.asked.append(params["game_id"])
        site.now += 1.0
        return SimpleNamespace(get_dict=lambda: site.answers[params["game_id"]])

    monkeypatch.setattr(nba_client, "fetch", fetch)
    monkeypatch.setattr(pair_links, "monotonic", lambda: site.now)
    return site


def _loaded(gamelog: pd.DataFrame) -> dict[str, StatsNBA]:
    """Reflect's stats for the NBA: its ``Stats`` with ``gamelog`` loaded."""
    stats = StatsNBA()
    stats.gamelog = gamelog
    return {"NBA": stats}


def test_every_action_kept_is_one_typed_event_in_the_feeds_order():
    """A replay is dropped; a steal and a block, which the feed leaves untyped, are named."""
    events, _ = _parsed()

    assert events["kind"].value_counts().to_dict() == {
        "shot": 16,
        "rebound": 10,
        "foul": 8,
        "substitution": 6,
        "free throw": 5,
        "turnover": 4,
        "period start": 3,
        "period end": 3,
        "steal": 2,
        "block": 2,
        "jump ball": 1,
        "heave": 1,
    }
    assert events.dtypes.astype(str).to_dict() == pbp.EVENT_DTYPES
    assert set(events["game_id"]) == {_GAME}
    # The replay was the nineteenth action.
    assert events["order"].tolist() == [*range(1, 19), *range(20, 63)]
    tip, last = events.iloc[1], events.iloc[-1]
    assert (tip["period"], tip["seconds_left"], tip["team"], tip["player"]) == (
        1,
        720.0,
        "BOS",
        _PORZINGIS,
    )
    assert (last["period"], last["kind"], last["seconds_left"]) == (5, "period end", 0.0)
    heave = events[events["kind"] == "heave"].iloc[0]
    assert (heave["team"], heave["player"]) == ("BOS", 0)
    assert heave["seconds_left"] == pytest.approx(0.7)


def test_a_shot_holds_its_value_and_a_free_throw_one_made_or_missed():
    events, _ = _parsed()

    shots = events[events["kind"] == "shot"]
    assert shots["points"].tolist() == [3, 2, 3, 2, 2, 2, 2, 2, 3, 2, 2, 3, 3, 2, 2, 3]
    assert shots["made"].tolist() == [
        True, False, False, True, True, True, True, False, False, True, False, False,
        True, False, True, False,
    ]  # fmt: skip
    throws = events[events["kind"] == "free throw"]
    assert throws["points"].tolist() == [1, 1, 1, 1, 1]
    assert throws["made"].tolist() == [False, True, True, True, True]
    assert throws["sub_type"].tolist()[:3] == [
        "Free Throw 1 of 2",
        "Free Throw 2 of 2",
        "Free Throw Technical",
    ]
    assert not events.loc[~events["kind"].isin(["shot", "free throw"]), ["made", "points"]].any(
        axis=None
    )


def test_a_name_in_the_text_becomes_a_player_id():
    """The assister of a made shot and the player a substitution brings on are text only.
    "Jokic" is the feed's own Jokić; "Jay. Brown" and "Jab. Brown" are told apart by the
    gamelog's first names; Pritchard and Strawther come on and never act, so only the game's
    gamelog rows know them, which hold one Strawther where the wider gamelog holds two; Kornet
    is not in those rows, and the wider gamelog names him."""
    events, _ = _parsed()

    made = events[(events["kind"] == "shot") & events["made"]]
    assert dict(zip(made["order"], made["second"], strict=True)) == {
        3: _JAYLEN,
        11: _JOKIC,
        17: _PORZINGIS,
        29: 0,
        30: _MURRAY,
        37: _TATUM,
        47: _WHITE,
        52: 0,
    }
    swaps = events[events["kind"] == "substitution"]
    assert list(zip(swaps["player"], swaps["second"], strict=True)) == [
        (_TATUM, _JABARI),
        (_GORDON, _WATSON),
        (_HOLIDAY, _PRITCHARD),
        (_PORZINGIS, _KORNET),
        (_GORDON, _WATSON),
        (_PORTER, _STRAWTHER),
    ]
    others = events[~events["kind"].isin(["shot", "substitution"])]
    assert not others["second"].any()


def test_the_feeds_own_spelling_names_a_player_the_gamelog_lacks():
    """Jokić acts in the game under his accent, and the text's "Jokic" is his with no gamelog
    row to say so."""
    log = _gamelog()[lambda log: log["PLAYER_ID"] != _JOKIC]

    events, _ = pbp.parse(_payload(), log[log["GAME_ID"] == _GAME], pbp.team_names(log))

    assert events.set_index("order").at[11, "second"] == _JOKIC


def test_the_block_of_a_heave_names_its_blocker_in_text_alone():
    """The feed gives it no person and no team: the side says whose, the name says who. A
    steal or a block with its person keeps him, whatever its text: a bare "Brown" fits two."""
    events, _ = _parsed()

    credited = events[events["kind"].isin(["steal", "block"])]
    assert list(zip(credited["kind"], credited["team"], credited["player"], strict=True)) == [
        ("block", "BOS", _PORZINGIS),
        ("steal", "BOS", _JAYLEN),
        ("block", "DEN", _WATSON),
        ("steal", "DEN", _MURRAY),
    ]
    assert not credited["second"].any()


def test_a_rebound_is_offensive_when_the_last_miss_was_the_rebounders_own_teams():
    """A shot, a free throw or a heave, and a player's rebound as a team's. The running counts
    in the text are no guide: the feed writes both of Jaylen Brown's rebounds, one at each end,
    with the counts after the second."""
    events, _ = _parsed()

    rebounds = events[events["kind"] == "rebound"]
    assert list(zip(rebounds["team"], rebounds["player"], rebounds["offensive"], strict=True)) == [
        ("DEN", 0, True),
        ("DEN", _GORDON, False),
        ("DEN", 0, True),
        ("BOS", 0, True),
        ("BOS", _JAYLEN, True),
        ("DEN", _PORTER, False),
        ("DEN", _WATSON, False),
        ("BOS", _JAYLEN, False),
        ("BOS", _HOLIDAY, False),
        ("BOS", 0, False),
    ]
    assert not events.loc[events["kind"] != "rebound", "offensive"].any()


def test_a_technical_kind_of_foul_is_not_personal_and_a_coachs_is_nobodys():
    events, _ = _parsed()

    fouls = events[events["kind"] == "foul"]
    assert list(
        zip(fouls["team"], fouls["player"], fouls["sub_type"], fouls["personal"], strict=True)
    ) == [
        ("BOS", _WHITE, "Shooting", True),
        ("", 0, "Technical", False),
        ("BOS", _HOLIDAY, "Personal", True),
        ("BOS", _JABARI, "Technical", False),
        ("DEN", _BRAUN, "Defense 3 Second", False),
        ("BOS", _JAYLEN, "Offensive", True),
        ("DEN", _BRAUN, "Shooting", True),
        ("DEN", _PORTER, "Personal", True),
    ]
    assert not events.loc[events["kind"] != "foul", "personal"].any()


def test_the_score_is_carried_forward_from_the_last_action_that_gave_one():
    events, _ = _parsed()

    scores = events.set_index("order")[["home_score", "away_score"]]
    assert scores.loc[[1, 2, 3, 10, 11, 16, 20, 28, 29, 62]].to_numpy().tolist() == [
        [0, 0],
        [0, 0],
        [3, 0],
        [3, 0],
        [3, 2],
        [3, 3],
        [5, 4],
        [5, 4],
        [7, 4],
        [14, 8],
    ]


def test_the_box_sums_events_and_stints_under_the_gamelogs_names():
    events, stints = _parsed()

    box = pbp.box(events, stints)

    assert box.dtypes.astype(str).to_dict() == pbp.BOX_DTYPES
    counts = ["trips", "fouled twos", "technical throws"]
    assert list(box.columns) == [*pbp.BOX_KEYS, *pbp.STATS, *counts, "seconds"]
    totals = box.groupby("player")[[*pbp.STATS, "trips", "seconds"]].sum()
    assert totals["trips"][totals["trips"] > 0].to_dict() == {_WHITE: 1, _PORTER: 1}
    assert sorted(totals.index) == sorted(_SECONDS)
    for player, seconds in _SECONDS.items():
        expected = dict.fromkeys(pbp.STATS, 0) | _BOX.get(player, {})
        assert totals.loc[player, pbp.STATS].to_dict() == expected, _PLAYERS[player][2]
        assert totals.at[player, "seconds"] == seconds, _PLAYERS[player][2]
    by_period = box[box["player"] == _TATUM].set_index("period")
    assert by_period["team"].tolist() == ["BOS"] * 3
    assert by_period[["PTS", "FGA", "AST", "TOV", "seconds"]].to_dict("index") == {
        1: {"PTS": 3, "FGA": 1, "AST": 0, "TOV": 0, "seconds": 180.0},
        2: {"PTS": 2, "FGA": 2, "AST": 1, "TOV": 0, "seconds": 720.0},
        5: {"PTS": 0, "FGA": 0, "AST": 0, "TOV": 1, "seconds": 300.0},
    }


def test_every_frame_holds_the_gamelogs_team_code_and_a_trip_is_two_or_three_free_throws():
    """The feed writes New Orleans as NOP and the gamelog as NO. Hawkins comes on and does
    nothing, so only the gamelog's rows of NO know him. Alvarado's three trips are the three
    throws, the flagrant's two and the clear path's two; the lone throw and the technical's
    are none, and the technical's is the one technical throw he took."""
    log = pd.concat([_gamelog(), _log_rows(_PELICANS_GAME, _DAY, _PELICANS_BOX)])
    played = log[log["GAME_ID"] == _PELICANS_GAME]

    events, stints = pbp.parse(_pelicans_game(), played, pbp.team_names(log))

    assert set(played["TEAM_ABBREVIATION"]) == {"NO"}
    assert pbp.reconcile(events, stints, played) is None
    assert set(events["team"]) == {"", "NO"}
    assert set(stints["team"]) == {"NO"}
    assert events.loc[events["kind"] == "substitution", "second"].tolist() == [_ALVARADO, _HAWKINS]
    rebound = events[events["kind"] == "rebound"].iloc[0]
    assert (rebound["team"], rebound["player"], rebound["offensive"]) == ("NO", 0, True)
    box = pbp.box(events, stints).set_index("player")
    assert set(box["team"]) == {"NO"}
    assert box[["FTM", "FTA", "trips", "seconds"]].to_dict("index") == {
        _MURPHY: {"FTM": 0, "FTA": 0, "trips": 0, "seconds": 180.0},
        _ALVARADO: {"FTM": 7, "FTA": 9, "trips": 3, "seconds": 480.0},
        _HAWKINS: {"FTM": 0, "FTA": 0, "trips": 0, "seconds": 60.0},
    }
    assert box["technical throws"].to_dict() == {_MURPHY: 0, _ALVARADO: 1, _HAWKINS: 0}
    # His lone throw followed no made shot of his.
    assert box["fouled twos"].sum() == 0


def test_five_of_each_team_are_on_court_at_every_moment():
    """A regulation period is twelve minutes and an overtime five. Gordon starts the second
    period and is known only by leaving it; Jabari Brown's technical from the bench in it puts
    him on no court; and Porter, who starts the overtime and is known only by leaving it, is
    not put back on by the foul the feed lists after he has gone."""
    _, stints = _parsed()

    assert stints.dtypes.astype(str).to_dict() == pbp.STINT_DTYPES
    for (period, team), spells in stints.groupby(["period", "team"]):
        clocks = sorted({*spells["start_left"], *spells["end_left"]}, reverse=True)
        assert (clocks[0], clocks[-1]) == (300.0 if period == 5 else 720.0, 0.0)
        for start, end in pairwise(clocks):
            on = spells[(spells["start_left"] >= start) & (spells["end_left"] <= end)]
            assert len(on) == 5, (period, team, start, end)
    spell = stints.set_index(["player", "period"])[["start_left", "end_left"]]
    assert spell.loc[(_GORDON, 2)].tolist() == [720.0, 360.0]
    assert spell.loc[(_WATSON, 2)].tolist() == [360.0, 0.0]
    assert spell.loc[(_PRITCHARD, 1)].tolist() == [240.0, 0.0]
    assert spell.loc[(_KORNET, 1)].tolist() == [30.0, 0.0]
    assert spell.loc[(_PORTER, 5)].tolist() == [300.0, 60.0]
    assert (_JABARI, 2) not in spell.index


def test_a_game_is_kept_when_it_sums_to_the_gamelog_or_misses_a_stat_by_one():
    """The league corrects a box score after the feed is final: Gordon's rebound may have
    become nobody's, and an assist of Tatum's been added."""
    corrected = _gamelog()
    corrected.loc[corrected["PLAYER_ID"] == _GORDON, "DREB"] = 0
    corrected.loc[corrected["PLAYER_ID"] == _TATUM, "AST"] = 2

    assert _refusal() is None
    assert _refusal(log=corrected) is None


def test_a_game_that_misses_a_stat_by_two_is_refused():
    """Two of a player's assists gone is no correction: the parse lost them. A gamelog row of
    someone the feed never shows is held to its stats all the same."""
    two_off = _gamelog()
    two_off.loc[two_off["PLAYER_ID"] == _TATUM, "AST"] = 3
    unseen = pd.concat([_gamelog(), _log_rows(_GAME, _DAY, {_HAWKINS: {"PTS": 2}})])

    assert _refusal(log=two_off) == (
        f"AST of player {_TATUM} is 1 in the play-by-play and 3 in the gamelog"
    )
    assert _refusal(log=unseen) == (
        f"PTS of player {_HAWKINS} is 0 in the play-by-play and 2 in the gamelog"
    )


def test_a_name_that_fits_no_single_player_refuses_the_game():
    """A bare "Brown" fits both of Boston's; "Hauser" fits nobody; and without the wider
    gamelog nobody knows Kornet. An assist dropped in silence would still sum within one."""
    two_fit, nobody = _payload(), _payload()
    _find(two_fit, "Jay. Brown 1 AST")["description"] = "Tatum 26' 3PT Jump Shot (Brown 1 AST)"
    _find(nobody, "SUB: Pritchard")["description"] = "SUB: Hauser FOR Holiday"
    events, _ = _parsed(two_fit)

    assert events.set_index("order").at[3, "second"] == pbp.UNRESOLVED
    assert _refusal(two_fit) == "the name in action 3 fits no single player"
    assert _refusal(nobody) == "the name in action 22 fits no single player"
    assert _refusal(log=_gamelog()[lambda log: log["GAME_ID"] == _GAME]) == (
        "the name in action 23 fits no single player"
    )


def test_the_block_of_a_heave_by_a_name_nobody_fits_refuses_the_game():
    payload = _payload()
    _find(payload, "Watson BLOCK")["description"] = "Hauser BLOCK (1 BLK)"

    assert _refusal(payload) == "the name in action 25 fits no single player"


def test_a_store_no_game_has_reached_reads_empty_with_its_columns(leagues):
    events, stints = usage.read_store("NBA")
    box = usage.read_box("NBA")

    assert events.empty and stints.empty and box.empty
    assert events.dtypes.astype(str).to_dict() == pbp.EVENT_DTYPES
    assert stints.dtypes.astype(str).to_dict() == pbp.STINT_DTYPES
    assert box.dtypes.astype(str).to_dict() == pbp.BOX_DTYPES
    assert usage.lacking("NBA", [_GAME]) == {_GAME}


def test_update_appends_a_game_and_passes_over_one_the_store_holds(leagues):
    log = _gamelog(("0022500590", "2026-01-13"))
    quiet = ("0022500590", _quiet_game("0022500590"))

    assert usage.update("NBA", [quiet], log) == 1
    assert usage.update("NBA", [(_GAME, _payload()), quiet], log) == 1
    files = [leagues / "nba" / f"pbp_{name}.parquet" for name in ("events", "stints", "box")]
    written = [path.stat().st_mtime_ns for path in files]
    assert usage.update("NBA", [(_GAME, _payload()), quiet], log) == 0

    events, stints = usage.read_store("NBA")
    box = usage.read_box("NBA")
    parsed_events, parsed_stints = _parsed()
    assert events["game_id"].value_counts().to_dict() == {_GAME: 61, "0022500590": 3}
    pd.testing.assert_frame_equal(
        events[events["game_id"] == _GAME].reset_index(drop=True), parsed_events
    )
    pd.testing.assert_frame_equal(
        stints[stints["game_id"] == _GAME].reset_index(drop=True), parsed_stints
    )
    assert stints.loc[stints["game_id"] == "0022500590", "player"].tolist() == [_KORNET]
    pd.testing.assert_frame_equal(
        box[box["game_id"] == _GAME].reset_index(drop=True), pbp.box(parsed_events, parsed_stints)
    )
    assert box.loc[box["game_id"] == "0022500590", ["player", "seconds"]].to_numpy().tolist() == [
        [_KORNET, 720.0]
    ]
    assert [path.stat().st_mtime_ns for path in files] == written
    assert usage.lacking("NBA", [_GAME, "0022500590", "0022500777"]) == {"0022500777"}
    assert not (leagues / "nba" / "pbp_refused.parquet").exists()


def test_a_refused_game_is_logged_and_tried_again_until_it_has_failed_three_times(leagues, caplog):
    """The gamelog credits Tatum two assists the feed never shows. The store keeps the game it
    could reconcile, asks for the other on two more nights, and then no longer."""
    log = _gamelog(("0022500590", "2026-01-13"))
    log.loc[log["PLAYER_ID"] == _TATUM, "AST"] = 3
    payloads = [(_GAME, _payload()), ("0022500590", _quiet_game("0022500590"))]

    with caplog.at_level(logging.WARNING, logger="log"):
        assert usage.update("NBA", payloads, log) == 1
    assert f"NBA play-by-play of game {_GAME} not stored: AST of player {_TATUM}" in caplog.text
    assert set(usage.read_store("NBA")[0]["game_id"]) == {"0022500590"}
    assert usage.lacking("NBA", [_GAME, "0022500590"]) == {_GAME}

    assert usage.update("NBA", payloads, log) == 0
    assert usage.lacking("NBA", [_GAME]) == {_GAME}
    assert usage.update("NBA", payloads, log) == 0
    assert usage.lacking("NBA", [_GAME]) == set()
    refused = pd.read_parquet(leagues / "nba" / "pbp_refused.parquet")
    assert refused["game_id"].tolist() == [_GAME] * usage.MAX_TRIES
    assert refused["reason"].str.startswith("AST of player").all()


def test_a_refused_game_is_stored_once_its_box_score_is_corrected(leagues):
    wrong = _gamelog()
    wrong.loc[wrong["PLAYER_ID"] == _TATUM, "AST"] = 3

    assert usage.update("NBA", [(_GAME, _payload())], wrong) == 0
    assert usage.update("NBA", [(_GAME, _payload())], _gamelog()) == 1

    assert usage.lacking("NBA", [_GAME]) == set()
    assert set(usage.read_store("NBA")[1]["game_id"]) == {_GAME}
    assert set(usage.read_box("NBA")["game_id"]) == {_GAME}


def test_one_fetch_feeds_the_links_and_the_simulations_store(leagues, site):
    """The link store already holds the older game and the simulation's holds neither: each
    game is asked for once, the older one's payload goes to the simulation's store alone, and
    a second run asks for nothing."""
    older = "0022500590"
    site.answers = {_GAME: _payload(), older: _quiet_game(older)}
    stats = _loaded(_gamelog((older, "2026-01-13")))
    path = leagues / "nba" / "pair_links.parquet"
    path.parent.mkdir()
    pair_links._store_rows(older, "2026-01-13", []).to_parquet(path)

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert site.asked == [_GAME, older]
    links = pd.read_parquet(path)
    assert links["game_id"].value_counts().to_dict() == {_GAME: 6, older: 1}
    passes = links[links["game_id"] == _GAME]
    assert set(zip(passes["one"], passes["two"], passes["links"], strict=True)) == {
        (str(_JAYLEN), str(_TATUM), 1.0),
        (str(_JOKIC), str(_BRAUN), 1.0),
        (str(_PORZINGIS), str(_JABARI), 1.0),
        (str(_MURRAY), str(_JOKIC), 1.0),
        (str(_TATUM), str(_PORZINGIS), 1.0),
        (str(_WHITE), str(_JABARI), 1.0),
    }
    events, _ = usage.read_store("NBA")
    assert events["game_id"].value_counts().to_dict() == {_GAME: 61, older: 3}
    assert set(usage.read_box("NBA")["game_id"]) == {_GAME, older}


def test_a_game_the_simulations_store_holds_is_fetched_for_its_links_alone(
    leagues, site, monkeypatch
):
    """Nothing is handed to a store that lacks no game."""
    site.answers = {_GAME: _payload()}
    log = _gamelog()
    assert usage.update("NBA", [(_GAME, _payload())], log) == 1
    handed = []
    monkeypatch.setattr(usage, "update", lambda *args: handed.append(args))

    assert pair_links.update(_loaded(log[log["GAME_ID"] == _GAME])) == 1

    assert site.asked == [_GAME]
    assert handed == []
    assert len(pd.read_parquet(leagues / "nba" / "pair_links.parquet")) == 6


def test_the_budget_bounds_the_shared_fetch_and_both_stores_keep_what_it_reached(leagues, site):
    """A request takes a second: a budget of a second and a half starts two games, newest
    first, and the third waits for the next run in both stores."""
    games = [("0022500591", "2026-01-11"), ("0022500592", "2026-01-12"), ("0022500593", _DAY)]
    site.answers = {game: _quiet_game(game) for game, _ in games}
    log = _gamelog(*games)
    stats = _loaded(log[log["GAME_ID"] != _GAME])

    assert pair_links.update(stats, budget_s=1.5) == 2

    assert site.asked == ["0022500593", "0022500592"]
    links = pd.read_parquet(leagues / "nba" / "pair_links.parquet")
    assert set(links["game_id"]) == set(site.asked)
    assert set(usage.read_store("NBA")[0]["game_id"]) == set(site.asked)
    assert pair_links.update(stats, budget_s=1.5) == 1
    assert site.asked == ["0022500593", "0022500592", "0022500591"]


def test_a_failure_in_the_simulations_store_costs_the_links_nothing(leagues, site, monkeypatch):
    """The links are written first, and the store's step runs behind the simulation's
    bulkhead: its failure is recorded for the health check and the night goes on."""

    def update(league, payloads, gamelog):
        raise KeyError("clock")

    monkeypatch.setattr(usage, "update", update)
    site.answers = {_GAME: _payload()}
    log = _gamelog()

    assert pair_links.update(_loaded(log[log["GAME_ID"] == _GAME])) == 1

    assert len(pd.read_parquet(leagues / "nba" / "pair_links.parquet")) == 6
    failed = failures.recorded()
    assert failed[["league", "step", "kind"]].to_numpy().tolist() == [["NBA", "update", "KeyError"]]


@pytest.fixture
def saved(tmp_path, leagues, monkeypatch):
    """A directory holding the hand-built game's payload as the raw fixture stores one, and a
    gamelog that lists an older game with no file there."""
    directory = tmp_path / "pbp_v3"
    directory.mkdir()
    (directory / f"{_GAME}.json.gz").write_bytes(gzip.compress(json.dumps(_payload()).encode()))
    log = _gamelog(("0022500590", "2026-01-13"))
    monkeypatch.setattr(backfill_play_by_play, "read_gamelog", lambda league: {"gamelog": log})
    return directory


def test_the_backfill_reads_saved_payloads_and_asks_the_network_for_nothing(saved, site):
    result = CliRunner().invoke(backfill_play_by_play.main, ["--from-files", str(saved)])

    assert result.exit_code == 0, result.output
    assert "games stored: 1 of 1 read" in result.output
    assert site.asked == []
    assert set(usage.read_store("NBA")[0]["game_id"]) == {_GAME}
    assert not (saved.parent / "nba" / "pair_links.parquet").exists()


def test_the_backfill_fetches_the_newest_games_the_store_lacks_up_to_its_limit(saved, site):
    site.answers = {_GAME: _payload(), "0022500590": _quiet_game("0022500590")}

    first = CliRunner().invoke(backfill_play_by_play.main, ["--limit", "1"])
    second = CliRunner().invoke(backfill_play_by_play.main, [])

    assert (first.exit_code, second.exit_code) == (0, 0), first.output + second.output
    assert "games stored: 1 of 1 read" in first.output
    assert "games stored: 1 of 1 read" in second.output
    assert site.asked == [_GAME, "0022500590"]
    assert set(usage.read_store("NBA")[0]["game_id"]) == {_GAME, "0022500590"}
    assert not (saved.parent / "nba" / "pair_links.parquet").exists()


def test_a_backfill_stopped_by_a_payload_it_cannot_read_keeps_the_batches_before(
    saved, site, monkeypatch
):
    monkeypatch.setattr(backfill_play_by_play, "_GAMES_A_WRITE", 1)
    site.answers = {_GAME: _payload(), "0022500590": {"game": {"gameId": "0022500590"}}}

    result = CliRunner().invoke(backfill_play_by_play.main, [])

    assert isinstance(result.exception, KeyError)
    assert set(usage.read_store("NBA")[0]["game_id"]) == {_GAME}
    assert set(usage.read_box("NBA")["game_id"]) == {_GAME}
