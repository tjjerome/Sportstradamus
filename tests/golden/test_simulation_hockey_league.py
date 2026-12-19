"""The NHL's weekly table, live inputs and walk, on a made-up league's store."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import remove_accents
from sportstradamus.simulation import anchor, gates, past, play_store, validate, weekly
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.hockey import league, live, priors, usage, walk
from sportstradamus.simulation.hockey.engine import simulate
from sportstradamus.simulation.hockey.history import games_of, load_history
from sportstradamus.simulation.inputs import REPORT_COLUMNS, Game
from sportstradamus.simulation.run import simulate_game
from tests.golden.hockey_world import (
    BACKUP,
    SEASON_GAMES,
    STARTER,
    game_date,
    game_number,
    player_id,
    player_name,
    season,
)

EVENTS, BOX, GAMES, LOG = season()
HISTORY = load_history(BOX, GAMES, LOG)
COUNT = sum(SEASON_GAMES)
LAST = games_of(HISTORY.teams)[-1]
STAR = player_name("HOM", 0)
MARKETS = ["shots", "timeOnIce", "goalie fantasy points underdog"]


def start(number: int) -> pd.Timestamp:
    return game_date(number) + pd.Timedelta(hours=24)


def quotes(code: str, market: str, dates: set) -> pd.DataFrame:
    """One book's totals or win chances, an hour before each start."""
    evs = {"Totals": (2.8, 3.4), "Moneyline": (0.45, 0.55)}[market]
    rows = [
        (game_date(number), team, "book", ev, start(number) - pd.Timedelta(hours=1))
        for number in range(COUNT)
        if game_date(number) in dates
        for team, ev in zip(("AWY", "HOM"), evs, strict=True)
    ]
    return pd.DataFrame(rows, columns=["game_date", "entity", "book", "ev", "observed_at"])


def cleaned(team: str, slot: int) -> str:
    """A player's name as the captures keep one."""
    return remove_accents(player_name(team, slot))


def capture(folder, at: pd.Timestamp, goalies: dict[str, int]) -> None:
    """A lineup capture of AWY at HOM that names each team's goalie of ``goalies``."""
    path = folder / "NHL" / f"date={at:%Y-%m-%d}" / f"{at:%H%M%S}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        (team, "AWY" if team == "HOM" else "HOM", team == "HOM", cleaned(team, slot))
        for team, goalie in goalies.items()
        for slot in (goalie, 0)
    ]
    pd.DataFrame(rows, columns=["team", "opponent", "home", "player"]).to_parquet(path)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The made-up league as the box's store, archive and captures hold it.

    Every capture names both starters nine hours before a game; the backups start every fourth.

    Returns:
        ``stat_data`` (the ``Stats`` a refit reads), ``held`` (the store's frames), ``report``
        (the injury report's rows) and ``lineups`` (the folder of the lineup captures).
    """
    (tmp_path / "nhl").mkdir()
    LOG.to_parquet(tmp_path / "nhl" / "gamelog.parquet")
    held = {"events": EVENTS, "box": BOX, "games": GAMES}
    report = [("BOS", "Somebody Else", "Out")]

    def listed(code, at):
        return pd.DataFrame(report, columns=REPORT_COLUMNS)

    for number in range(COUNT):
        capture(tmp_path, start(number) - pd.Timedelta(hours=9), {"AWY": STARTER, "HOM": STARTER})
    monkeypatch.setattr(usage, "read", lambda code, name: held[name])
    monkeypatch.setattr(play_store, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "nhl" / "sim_tables.json")
    monkeypatch.setattr(league, "LINEUP_CAPTURE_DIR", tmp_path)
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "Archive", lambda: SimpleNamespace(get_team_quotes=quotes))
    monkeypatch.setattr(past, "listed_statuses", listed)
    monkeypatch.setattr(live, "listed_statuses", listed)
    monkeypatch.setattr(past, "CAPTURED_GAMES", 4)
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 4)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 200)
    # The made-up book stands some goals off what the made-up league scores, and a score of
    # games parts home from away by more than four pilots can be read at.
    monkeypatch.setattr(league, "MAX_OWN_MISS", 10.0)
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: 0.02)
    monkeypatch.setattr(priors, "HALF_LIVES", (6.0, 50.0))
    monkeypatch.setattr(priors, "STALE_GAMES", (0.0, 10.0))
    stat_data = SimpleNamespace(gamelog=LOG)
    return SimpleNamespace(stat_data=stat_data, held=held, report=report, lineups=tmp_path)


@pytest.mark.slow
def test_refit_writes_the_table_a_run_loads(store):
    monday = pd.Timestamp("2026-11-16")
    assert league.due(store.stat_data, monday) == "no table yet"
    assert league.stored_games()["game_id"].tolist() == GAMES["game_id"].tolist()

    league.refit(store.stat_data)
    loaded = live.load(store.stat_data)

    table = json.loads(league.TABLE_PATH.read_text())
    assert table["fitted"]["through"] == f"{LAST.date:%Y-%m-%d}"
    assert table["fitted"]["events"] == len(EVENTS)
    assert loaded.rates["home_edge"] == 0.02
    # Both teams' named goalie sat out every fourth game, at every lead.
    assert loaded.rates["starts"] == {"lead_hours": [0.0, 3.0, 8.0], "by_lead": [0.75] * 3}
    assert set(pd.read_parquet(weekly.SIM_FITS_PATH)["setting"]) >= {
        "half_life", "level_half_life", "book_weight", "save_load", "shot_sd", "start_share",
    }  # fmt: skip
    draws = simulate(live.inputs(loaded, LAST, start(COUNT - 1)), 50, np.random.default_rng(0))
    assert (draws.score.sum(axis=1) > 0).all()
    assert league.due(store.stat_data, pd.Timestamp.now() + pd.Timedelta(days=14)) is None


def test_a_store_short_of_the_gamelogs_games_fits_no_table(store):
    store.held["games"] = GAMES.iloc[3:]

    with pytest.raises(RefitRefused, match="85% of the gamelog's 20 games"):
        league.refit(store.stat_data)

    assert not league.TABLE_PATH.exists()


def test_a_capture_names_a_goalie_for_its_teams_next_game_alone(store):
    at = start(COUNT - 1) - pd.Timedelta(hours=1)
    capture(store.lineups, at, {"HOM": BACKUP})

    assert league.named_starters(HISTORY, LAST, at) == {"HOM": player_id("HOM", BACKUP)}
    # An earlier run read the capture before it, and the return game is not the one listed.
    before = league.named_starters(HISTORY, LAST, at - pd.Timedelta(hours=1))
    assert before == {team: player_id(team, STARTER) for team in ("AWY", "HOM")}
    back = Game("NHL", "other", LAST.date, 2026, "HOM", "AWY")
    assert league.named_starters(HISTORY, back, at) == {}
    assert league.named_starters(HISTORY, LAST, pd.Timestamp("2025-12-01")) == {}


def scheduled(game: int, away: str, home: str) -> dict:
    return {
        "id": game,
        "awayTeam": {"abbrev": away},
        "homeTeam": {"abbrev": home},
        "startTimeUTC": "2026-12-18T00:30:00Z",
    }


def test_the_seasons_games_are_the_gamelogs_and_the_weeks_the_league_lists(store, monkeypatch):
    week = [
        scheduled(game_number(COUNT - 1), "AWY", "HOM"),
        scheduled(2026020500, "TBL", "WSH"),
        scheduled(2026030111, "BOS", "NJD"),
        scheduled(2026010001, "BOS", "NYR"),
    ]
    asked = []
    reply = {"gameWeek": [{"date": "2026-12-17", "games": week}]}
    monkeypatch.setattr(live.scraper, "get", lambda url: asked.append(url) or reply)
    live._scheduled.cache_clear()

    games = live.games(store.stat_data)

    # Last season's games and the preseason's are left out, and a game played is listed once.
    played = [str(game_number(number)) for number in range(SEASON_GAMES[0], COUNT)]
    assert [game.game_id for game in games] == [*played, "2026020500", "2026030111"]
    last, ahead, playoff = games[-3:]
    assert (last.date, last.away, last.home) == (LAST.date, "AWY", "HOM")
    assert last.start == start(COUNT - 1) and last.season == 2026
    assert ahead == Game(
        "NHL", "2026020500", pd.Timestamp("2026-12-17"), 2026, "TB", "WAS",
        start=pd.Timestamp("2026-12-18 00:30"),
    )  # fmt: skip
    assert playoff.playoff and playoff.home == "NJ"
    live.games(store.stat_data)
    assert len(asked) == 1
    live._scheduled.cache_clear()


@pytest.mark.slow
def test_a_runs_inputs_follow_the_report_and_the_goalie_named_at_its_lead(store):
    league.refit(store.stat_data)
    loaded = live.load(store.stat_data)
    loaded.rates["starts"]["by_lead"] = [0.9, 0.8, 0.6]
    loaded.rates["play_share"]["by_lead"] = [
        shares | {"listed": {"Day-To-Day": chance}}
        for shares, chance in zip(
            loaded.rates["play_share"]["by_lead"], (0.2, 0.5, 0.7), strict=True
        )
    ]
    store.report[:] = [("HOM", cleaned("HOM", 0), "Day-To-Day"), ("AWY", cleaned("AWY", 1), "Out")]
    game = Game("NHL", LAST.game_id, LAST.date, 2026, "AWY", "HOM", start=start(COUNT - 1))
    then = live.as_of(loaded, LAST.date)
    assert then.history.goalies["game_date"].max() < LAST.date

    for hours, plays, starts in ((0, 0.2, 0.9), (3, 0.5, 0.8), (8, 0.7, 0.6)):
        inputs = live.inputs(then, game, game.start - pd.Timedelta(hours=hours))
        at = inputs.players.index
        assert inputs.play_chance[at(STAR)] == plays
        assert inputs.play_chance[at(player_name("AWY", 1))] == 0
        assert inputs.start_chance[at(player_name("HOM", STARTER))] == starts
        assert inputs.start_chance[at(player_name("HOM", BACKUP))] == pytest.approx(1 - starts)


@pytest.fixture
def short_walk(store, monkeypatch):
    """The walk cut to its wiring: a few simulated games each, and one posted line."""
    monkeypatch.setattr(
        validate, "simulate_game", lambda *args, **_: simulate_game(*args, n_sims=200)
    )
    monkeypatch.setitem(walk.ALL_MARKETS, "NHL", MARKETS)
    posted = pd.DataFrame(
        {
            "Date": f"{LAST.date:%Y-%m-%d}",
            "Player": [STAR, "nobody listed"],
            "market": "shots",
            "Line": 2.5,
            "Result": 4.0,
            "Odds": 0.5,
        }
    )
    monkeypatch.setattr(gates, "posted_lines", lambda *args: posted)
    return store


@pytest.mark.slow
def test_a_walk_sets_each_game_against_its_box_and_its_final_score(short_walk):
    # The last game ended level and went to a shootout, whose goal is in nobody's box.
    games = GAMES.copy()
    last = games.index[-1]
    scored = BOX[BOX["game_id"] == LAST.game_id].groupby("team")["goals"].sum()
    games.loc[last, ["away_score", "home_score"]] = [scored["AWY"], scored["AWY"] + 1]
    short_walk.held["games"] = games

    frames = walk.walk(game_date(COUNT - 2), LAST.date, LOG)

    (line,) = frames["posted"].to_dict("records")
    assert line["Result"] == 4.0 and 0 < line["P"] < 1
    rows = frames["players"].set_index(["game_id", "Player", "market", "segment"])["Result"]
    box = BOX[(BOX["game_id"] == LAST.game_id) & (BOX["player"] == player_id("HOM", 0))]
    assert rows[LAST.game_id, STAR, "shots", "full"] == box["shots"].sum()
    assert rows[LAST.game_id, STAR, "shots", "first"] == box.query("period == 1")["shots"].sum()
    assert rows[LAST.game_id, STAR, "timeOnIce", "full"] == 20
    assert (LAST.game_id, STAR, "timeOnIce", "first") not in rows.index
    # The home goalie's win counts in his fantasy points.
    name = player_name("HOM", BACKUP)
    net = BOX[(BOX["game_id"] == LAST.game_id) & (BOX["player"] == player_id("HOM", BACKUP))].sum()
    fantasy = 6 + 0.6 * net["saves"] - 3 * net["goalsAgainst"]
    assert rows[LAST.game_id, name, MARKETS[2], "full"] == pytest.approx(fantasy)
    lines = frames["lines"].query("game_id == @LAST.game_id and segment == 'full' and run == 'own'")
    assert lines.set_index("market")["Result"][["away", "home"]].tolist() == [
        scored["AWY"], scored["AWY"] + 1,
    ]  # fmt: skip


@pytest.mark.slow
def test_a_listed_walk_replays_each_game_on_what_a_run_before_it_could_know(
    short_walk, monkeypatch
):
    short_walk.report[:] = [("HOM", cleaned("HOM", 0), "Out")]
    read, leads = {}, []

    def spied(name: str, held_by: int):
        fit = getattr(walk, name)

        def spy(*args):
            read[name] = args[held_by].teams["game_date"].max()
            return fit(*args)

        monkeypatch.setattr(walk, name, spy)

    spied("fit_tables", 1)
    spied("play_shares", 0)
    spied("start_shares", 0)
    roster_at = walk.roster_at

    def rostered(league, game, report, at):
        leads.append(game.start - at)
        return roster_at(league, game, report, at)

    monkeypatch.setattr(walk, "roster_at", rostered)

    frames = walk.walk(LAST.date, LAST.date, LOG, listed=True)

    # The table is fitted on the seasons before, the shares on the games before the first scored.
    assert read == {
        "fit_tables": game_date(SEASON_GAMES[0] - 1),
        "play_shares": game_date(COUNT - 2),
        "start_shares": game_date(COUNT - 2),
    }
    assert leads == [walk.LISTED_LEAD]
    # Ruled out, the star is simulated sitting the game he went on to play.
    (line,) = frames["posted"].to_dict("records")
    assert np.isnan(line["P"])
    minutes = frames["players"].query("market == 'timeOnIce'").set_index("Player")
    assert minutes.at[player_name("HOM", BACKUP), "Result"] == 60
    assert minutes.at[player_name("HOM", 1), "EV"] > 0


def test_a_finished_game_is_laid_out_off_the_store_for_a_replay(store):
    players = (STAR, "AWY other", "HOM other", player_name("HOM", BACKUP))
    held = SimpleNamespace(history=HISTORY)

    played = walk.played(held, LAST, players)

    ended = GAMES.iloc[-1]
    assert played.score.tolist() == [ended["away_score"], ended["home_score"]]
    assert played.book is None and played.appeared.tolist() == [True, False, False, True]
    assert played.box.sum(axis=0)[2] == BOX.loc[BOX["game_id"] == LAST.game_id, "shots"].sum()
    unstored = Game("NHL", "elsewhere", LAST.date, 2026, "AWY", "HOM")
    assert walk.played(held, unstored, players) is None
