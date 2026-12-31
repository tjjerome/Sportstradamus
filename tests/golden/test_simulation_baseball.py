"""The baseball simulation: its play-by-play store."""

from types import SimpleNamespace

import pytest

from sportstradamus.simulation import failures, play_store
from sportstradamus.simulation.baseball import pbp, usage
from sportstradamus.stats import pair_links
from tests.golden.baseball_world import (
    A1,
    A2,
    A3,
    A4,
    FEED_GAME,
    H1,
    H4,
    H5,
    PITCH,
    RELIEVER_H,
    STARTER_A,
    STARTER_H,
    feed_gamelog,
    feed_payload,
    loaded,
    move,
    play,
)

GAME_ID = str(FEED_GAME)


@pytest.fixture
def leagues(tmp_path, monkeypatch):
    """The stores land under ``tmp_path``, and a failed step is recorded there too."""
    monkeypatch.setattr(play_store, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(pair_links, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(failures, "SIM_FAILURES_PATH", tmp_path / "sim_failures.parquet")
    return tmp_path


@pytest.fixture
def site(monkeypatch) -> SimpleNamespace:
    """The stats API stood in: ``answers`` by game, ``asked`` in order."""
    site = SimpleNamespace(answers={}, asked=[])

    def get(url, max_attempts):
        site.asked.append(url.split("/")[-2])
        return site.answers[site.asked[-1]]

    monkeypatch.setattr(pair_links, "scraper", SimpleNamespace(get=get))
    monkeypatch.setattr(pair_links, "sleep", lambda seconds: None)
    return site


def test_a_stored_game_holds_its_plays_the_bases_at_each_and_its_box(leagues):
    """A steal is a play of its own before the plate appearance it came in, also where it came
    on the pitch that ended it; a plate appearance a caught runner cut short is no row, and its
    pitches lie on his; a run is charged to who put the runner on."""
    assert usage.update("MLB", [(GAME_ID, feed_payload())], feed_gamelog()) == 1

    events = usage.read("MLB", "events")
    told = events[["kind", "plate", "pitches", "outs", "first", "second", "third"]]
    assert told.to_numpy().tolist() == [
        ["walk", True, 4, 0, 0, 0, 0],
        ["stolen_base_2b", False, 0, 0, A1, 0, 0],
        ["single", True, 2, 0, 0, A1, 0],
        ["caught_stealing_2b", False, 0, 0, A2, 0, 0],
        ["strikeout_double_play", True, 3, 1, 0, 0, 0],
        ["home_run", True, 3, 2, 0, 0, 0],
        ["field_out", True, 1, 2, 0, 0, 0],
        ["double", True, 2, 0, 0, 0, 0],
        ["wild_pitch", False, 0, 0, 0, H1, 0],
        ["hit_by_pitch", True, 2, 0, 0, 0, H1],
        ["grounded_into_double_play", True, 1, 0, H1 + 1, 0, H1],
        ["field_error", True, 2, 2, 0, 0, 0],
        ["caught_stealing_2b", False, 2, 2, H4, 0, 0],
    ]
    went = events[["batter_to", "first_to", "second_to", "third_to", "stole", "caught"]]
    nobody = pbp.NOBODY
    assert went.iloc[1].tolist() == [nobody, 2, nobody, nobody, pbp.BASE_BITS[1], 0]
    assert went.iloc[2].tolist() == [1, nobody, pbp.SCORED, nobody, 0, 0]
    assert went.iloc[10].tolist() == [pbp.OUT, pbp.OUT, nobody, pbp.SCORED, 0, 0]
    assert events["order"].is_monotonic_increasing and events["order"].is_unique
    assert events.loc[events["batter"] == H5, "plate"].tolist() == [False]

    box = usage.read("MLB", "box").groupby("player").sum(numeric_only=True)
    assert box.at[A1, "stolen bases"] == 1 and box.at[A2, "caught"] == 1
    assert box.at[A4, "home runs"] == 1 and box.at[A4, "rbi"] == 1
    pitched = box[["batters faced", "pitching outs", "pitches thrown", "runs allowed"]]
    assert pitched.loc[STARTER_H].tolist() == [4, 2, 12, 2]
    assert pitched.loc[RELIEVER_H].tolist() == [1, 1, 1, 0]
    assert box.at[STARTER_A, "runs allowed"] == 1
    by_side = usage.read("MLB", "box").groupby(["player", "stand"]).sum(numeric_only=True)
    assert by_side.loc[(STARTER_H, "L"), "batters faced"] == 2
    assert by_side.loc[(STARTER_H, "R"), "batters faced"] == 2
    # On first with second open before the steal; on second, with third open, before the single.
    assert box.loc[A1, ["second chances", "third chances"]].tolist() == [1, 1]
    assert box.at[A2, "second chances"] == 1 and box.at[H4, "second chances"] == 1
    assert box.loc[[A1, A2, H4], "steal tries"].tolist() == [1, 1, 1]
    assert box["third tries"].sum() == 0

    game = usage.read("MLB", "games").iloc[0]
    assert (game["away"], game["home"]) == ("AWY", "HOM")
    assert (game["away_score"], game["home_score"], game["innings"]) == (2, 1, 1)
    assert (game["away_starter"], game["home_starter"]) == (STARTER_A, STARTER_H)
    assert str(game["start"]) == "2026-04-10 23:10:00"


def test_a_walk_on_the_pitch_a_runner_is_caught_on_for_the_third_out_comes_before_it():
    def out(index: int, batter: int) -> dict:
        gone = [move(batter, None, None, 0, "field_out", out=True)]
        return play(index, True, batter, STARTER_H, "field_out", [PITCH], gone, index + 1, (0, 0))

    caught = move(A3, "2B", None, 3, "caught_stealing_3b", "r_caught_stealing_3b", out=True)
    plays = [
        out(0, A1),
        out(1, A2),
        play(2, True, A3, STARTER_H, "double", [PITCH], [move(A3, None, "2B", 0, "double")], 2, (0, 0), (None, A3)),
        play(3, True, A4, STARTER_H, "walk", [PITCH] * 4, [move(A4, None, "1B", 3, "walk"), caught], 3, (0, 0)),
    ]  # fmt: skip

    events, _, box = pbp.parse(GAME_ID, {"allPlays": plays}, "AWY", "HOM")

    assert events["kind"].tolist()[-2:] == ["walk", "caught_stealing_3b"]
    assert events["outs"].tolist() == [0, 1, 2, 2, 2]
    last = events.iloc[-1]
    assert (last["first"], last["second"], last["second_to"]) == (A4, A3, pbp.OUT)
    assert box.loc[box["player"] == A4, ["plateAppearances", "walks"]].sum().tolist() == [1, 1]


def test_a_game_whose_plays_do_not_follow_or_do_not_sum_is_refused(leagues, caplog):
    """A feed that drops a runner's move leaves him where the next play does not state him; one
    cut short follows as far as it goes and misses the gamelog."""
    gapped, short = feed_payload(), feed_payload()
    del gapped["allPlays"][6]["runners"][0]
    del short["allPlays"][6:]

    assert usage.update("MLB", [(GAME_ID, gapped)], feed_gamelog()) == 0
    assert "play 6 leaves" in caplog.text
    assert usage.update("MLB", [(GAME_ID, short)], feed_gamelog()) == 0
    assert "in the play-by-play and" in caplog.text
    assert usage.read("MLB", "events").empty
    assert play_store.read("MLB", "refused", {"game_id": "object"})["game_id"].tolist() == [
        GAME_ID,
        GAME_ID,
    ]

    # A scorer's ruling changed after the night's box score does not refuse a game.
    ruled = feed_gamelog()
    ruled.loc[ruled["playerId"] == H4, "singles"] = 1
    assert usage.update("MLB", [(GAME_ID, feed_payload())], ruled) == 1


def test_the_nightly_fetch_stores_each_game_the_store_lacks_and_asks_once(leagues, site):
    """MLB has no link store: reflect's fetch feeds the simulation's store alone."""
    older = FEED_GAME - 1
    site.answers = {GAME_ID: feed_payload(), str(older): feed_payload()}
    stats = loaded(feed_gamelog(FEED_GAME, older))

    assert pair_links.update(stats) == 0
    assert pair_links.update(stats) == 0

    assert sorted(site.asked) == [str(older), GAME_ID]
    assert set(usage.read("MLB", "games")["game_id"]) == {GAME_ID, str(older)}
    assert not (leagues / "mlb" / "pair_links.parquet").exists()
