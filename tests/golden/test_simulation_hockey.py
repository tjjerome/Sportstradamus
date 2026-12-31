"""The hockey simulation: its play-by-play store."""

import gzip
import json
import logging
from types import SimpleNamespace

import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.scripts import backfill_play_by_play
from sportstradamus.simulation import failures, play_store
from sportstradamus.simulation.hockey import pbp, usage
from sportstradamus.stats import pair_links
from tests.golden.hockey_world import (
    FEED_GAME,
    MATTHEWS,
    MCAVOY,
    NYLANDER,
    PASTRNAK,
    RIELLY,
    SWAYMAN,
    WOLL,
    feed_gamelog,
    feed_payload,
    loaded,
)

GAME_ID = str(FEED_GAME)


@pytest.fixture
def leagues(tmp_path, monkeypatch):
    """Both stores land under ``tmp_path``, and a failed step is recorded there too."""
    monkeypatch.setattr(play_store, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return tmp_path


@pytest.fixture
def site(monkeypatch) -> SimpleNamespace:
    """api-web stood in: ``answers`` by game, ``asked`` in order."""
    site = SimpleNamespace(answers={}, asked=[])

    def get(url, max_attempts):
        site.asked.append(url.split("/")[-2])
        return site.answers[site.asked[-1]]

    monkeypatch.setattr(pair_links, "scraper", SimpleNamespace(get=get))
    monkeypatch.setattr(pair_links, "sleep", lambda seconds: None)
    return site


def test_a_stored_game_holds_its_events_its_box_and_how_it_ended(leagues):
    """The shootout's goal decides the score and counts in nobody's box; the goal into the
    empty net is on no goalie; a shot a teammate's body stopped is nobody's block."""
    assert usage.update("NHL", [(GAME_ID, feed_payload())], feed_gamelog()) == 1

    events = usage.read("NHL", "events").set_index("order")
    assert events.dtypes.astype(str).to_dict() == {
        name: kind for name, kind in pbp.EVENT_DTYPES.items() if name != "order"
    }
    assert list(events.index) == [1, 2, *range(4, 17)]
    goal = events.loc[6]
    assert (goal["kind"], goal["team"], goal["seconds"]) == (pbp.GOAL, "TOR", 375)
    assert [goal["player"], goal["second"], goal["third"]] == [MATTHEWS, NYLANDER, RIELLY]
    assert [goal["away_skaters"], goal["home_skaters"]] == [4, 5]
    assert events.loc[4, ["kind", "sub_type", "minutes"]].tolist() == [pbp.PENALTY, "hooking", 2]
    assert events.loc[13, ["goalie", "away_empty", "home_empty"]].tolist() == [0, False, True]
    assert events.loc[16, ["away_score", "home_score"]].tolist() == [2, 2]

    game = usage.read("NHL", "games").iloc[0]
    assert game[["away", "home", "away_score", "home_score", "ended"]].tolist() == [
        "BOS", "TOR", 2, 3, "SO",
    ]  # fmt: skip
    assert not game["playoff"] and game["start"] == pd.Timestamp("2026-01-11")
    # From the penalty at 5:00 to the goal at 6:15; an empty net is no power play.
    assert game[["away_power_play", "home_power_play"]].tolist() == [0, 75]

    box = usage.read("NHL", "box").groupby(["team", "player"]).sum(numeric_only=True)
    assert box.loc[("TOR", MATTHEWS), ["goals", "shots", "faceOffWins"]].tolist() == [2, 3, 1]
    assert box.loc[("TOR", RIELLY), ["assists", "blocked"]].tolist() == [1, 1]
    assert box.loc[("TOR", WOLL), ["saves", "goalsAgainst"]].tolist() == [1, 1]
    assert box.loc[("BOS", PASTRNAK), ["goals", "faceOffWins", "faceOffsTaken"]].tolist() == [
        2, 0, 1,
    ]  # fmt: skip
    assert box.loc[("BOS", MCAVOY), ["assists", "blocked"]].tolist() == [1, 0]
    assert box["blocked"].sum() == 1
    up_a_man = ["powerPlayPoints", "pp goals", "pp assists", "pp shots"]
    assert box.loc[("TOR", MATTHEWS), up_a_man].tolist() == [1, 1, 0, 1]
    assert box.loc[("TOR", RIELLY), up_a_man].tolist() == [1, 0, 1, 0]
    assert box.loc[("BOS", SWAYMAN), "pp faced"] == 2
    assert box["empty goals"].loc[lambda goals: goals > 0].to_dict() == {("BOS", PASTRNAK): 1}
    first = usage.read("NHL", "box").query("period == 1").set_index("player")
    assert first.loc[SWAYMAN, ["saves", "goalsAgainst"]].tolist() == [1, 1]


def test_a_game_the_feed_cuts_short_is_refused(leagues, caplog):
    """The gamelog leaves a few shots out, so a miss of three stands; a wider one, or goals
    that do not come to the final score, is a feed that lost plays."""
    short = feed_payload()
    short["plays"] = [play for play in short["plays"] if play["sortOrder"] != 11]
    log = feed_gamelog()
    near, far = log.copy(), log.copy()
    near.loc[near["playerId"] == str(SWAYMAN), "saves"] += 3
    far.loc[far["playerId"] == str(SWAYMAN), "saves"] += 4

    with caplog.at_level(logging.WARNING, logger="log"):
        assert usage.update("NHL", [(GAME_ID, short)], log) == 0
        assert usage.update("NHL", [(GAME_ID, feed_payload())], far) == 0
    assert "its goals come to 4, not 2-3" in caplog.text
    assert f"saves of player {SWAYMAN} is 2 in the play-by-play and 6 in the gamelog" in caplog.text
    assert play_store.lacking("NHL", [GAME_ID]) == {GAME_ID}
    assert usage.update("NHL", [(GAME_ID, feed_payload())], near) == 1
    assert play_store.lacking("NHL", [GAME_ID]) == set()


def test_the_time_a_strength_changed_in_goes_half_to_each():
    """A minor from 5:00 runs out after the shot at 6:40 and before the hit at 7:20."""
    plays = [
        (0, pbp.PERIOD_START, 5),
        (300, pbp.PENALTY, 5),
        (300, pbp.FACEOFF, 4),
        (400, pbp.SHOT, 4),
        (440, pbp.HIT, 5),
        (500, pbp.PERIOD_END, 5),
    ]
    events = pd.DataFrame(plays, columns=["seconds", "kind", "away_skaters"]).assign(
        game_id="g", period=1, order=range(len(plays)), home_skaters=5,
        away_empty=False, home_empty=False,
    )  # fmt: skip

    assert pbp.spans(events).tolist() == [0, 300, 0, 120, 20, 60]


def _linkless(game_id: str, day: str) -> pd.DataFrame:
    """The link store's one blank row for a game it read and found no pair in."""
    row = {"game_id": [game_id], "date": [day], "one": [pd.NA], "two": [pd.NA]}
    return pd.DataFrame(row, dtype="string").assign(links=0.0)


def test_one_fetch_feeds_the_links_and_the_simulations_store(leagues, site):
    """The link store already holds the older game: its payload goes to the simulation's store
    alone, and a second run asks for nothing."""
    older = FEED_GAME - 1
    site.answers = {GAME_ID: feed_payload(), str(older): feed_payload(older)}
    path = leagues / "nhl" / "pair_links.parquet"
    path.parent.mkdir()
    _linkless(str(older), "2026-01-10").to_parquet(path)
    stats = loaded(feed_gamelog(FEED_GAME, older))

    assert pair_links.update(stats) == 1
    assert pair_links.update(stats) == 0

    assert sorted(site.asked) == [str(older), GAME_ID]
    assert set(usage.read("NHL", "events")["game_id"]) == {GAME_ID, str(older)}
    assert set(pd.read_parquet(path)["game_id"]) == {GAME_ID, str(older)}


def test_the_backfill_fills_the_leagues_store_from_saved_payloads(leagues, site, monkeypatch):
    saved = leagues / "payloads"
    saved.mkdir()
    (saved / f"{GAME_ID}.json.gz").write_bytes(gzip.compress(json.dumps(feed_payload()).encode()))
    log = feed_gamelog(FEED_GAME, FEED_GAME - 1)
    monkeypatch.setattr(backfill_play_by_play, "read_gamelog", lambda league: {"gamelog": log})

    result = CliRunner().invoke(
        backfill_play_by_play.main, ["--league", "NHL", "--from-files", str(saved)]
    )

    assert result.exit_code == 0, result.output
    assert "games stored: 1 of 1 read" in result.output
    assert site.asked == []
    assert set(usage.read("NHL", "games")["game_id"]) == {GAME_ID}
