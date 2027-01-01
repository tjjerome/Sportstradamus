"""MLB's weekly table, live inputs and walk, on a made-up league's store."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from sportstradamus.helpers import remove_accents
from sportstradamus.helpers.scraping import REQUEST_TIMEOUT_S
from sportstradamus.simulation import anchor, gates, play_store, validate, weekly
from sportstradamus.simulation.baseball import league, lineups, live, priors, usage, walk
from sportstradamus.simulation.baseball import plays as pl
from sportstradamus.simulation.baseball.engine import simulate
from sportstradamus.simulation.baseball.history import BENCH, games_of, load_history
from sportstradamus.simulation.failures import RefitRefused
from sportstradamus.simulation.inputs import REPORT_COLUMNS, Game
from sportstradamus.simulation.run import simulate_game
from tests.golden.baseball_season import (
    LINEUP,
    SEASON_GAMES,
    STAR,
    STARTERS,
    SUB,
    TWO_WAY,
    game_date,
    game_number,
    player_id,
    player_name,
    season,
    starter,
)

EVENTS, BOX, GAMES, LOG = season()
HISTORY = load_history(BOX, GAMES, LOG)
COUNT = sum(SEASON_GAMES)
LAST = games_of(HISTORY.teams)[-1]
START = GAMES["start"].iloc[-1]
STAR_NAME = player_name("WES", STAR)
MARKETS = ["total bases", "pitcher strikeouts", "pitcher fantasy points underdog"]
EAS = [player_id("EAS", slot) for slot in range(LINEUP)]


def quotes(code: str, market: str, dates: set) -> pd.DataFrame:
    """One book's totals or win chances, an hour before each start."""
    evs = {"Totals": (4.1, 4.6), "Moneyline": (0.46, 0.54)}[market]
    rows = [
        (game_date(number), team, "book", ev, start - pd.Timedelta(hours=1))
        for number, start in enumerate(GAMES["start"])
        if game_date(number) in dates
        for team, ev in zip(("EAS", "WES"), evs, strict=True)
    ]
    return pd.DataFrame(rows, columns=["game_date", "entity", "book", "ev", "observed_at"])


def capture(folder, at: pd.Timestamp, game_id: str, rows: list[tuple]) -> None:
    """A lineup capture at ``at``: each of ``rows`` a team's home flag, role, slot and player."""
    path = folder / "MLB" / f"date={at:%Y-%m-%d}" / f"{at:%H%M%S}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["home", "role", "slot", "player"])
    frame.assign(game_id=game_id).to_parquet(path)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The made-up league as the store, the archive and the injury report hold it.

    Returns:
        ``stat_data`` (the ``Stats`` a refit reads), ``held`` (the store's frames), ``report``
        (the injury report's rows), ``lineups`` (the folder of the lineup captures) and
        ``edges`` (the pilots and the gap each home edge was fitted on).
    """
    (tmp_path / "mlb").mkdir()
    LOG.to_parquet(tmp_path / "mlb" / "gamelog.parquet")
    held = {"events": EVENTS, "box": BOX, "games": GAMES}
    report = [("BOS", "Somebody Else", "Out")]
    monkeypatch.setattr(usage, "read", lambda code, name: held[name])
    monkeypatch.setattr(play_store, "LEAGUES_DIR", tmp_path)
    monkeypatch.setattr(league, "TABLE_PATH", tmp_path / "mlb" / "sim_tables.json")
    monkeypatch.setattr(lineups, "LINEUP_CAPTURE_DIR", tmp_path)
    monkeypatch.setattr(weekly, "SIM_FITS_PATH", tmp_path / "sim_fits.parquet")
    monkeypatch.setattr(league, "Archive", lambda: SimpleNamespace(get_team_quotes=quotes))
    monkeypatch.setattr(
        live, "listed_statuses", lambda code, at: pd.DataFrame(report, columns=REPORT_COLUMNS)
    )
    monkeypatch.setattr(league, "BOOK_FIT_GAMES", 4)
    monkeypatch.setattr(anchor, "PILOT_SIMS", 200)
    # The made-up book stands some runs off what the made-up league scores, and four pilots
    # part home from away by no more than chance.
    monkeypatch.setattr(league, "MAX_OWN_MISS", 10.0)
    edges = []
    monkeypatch.setattr(anchor, "fit_edge", lambda pilots, gap: edges.append((pilots, gap)) or 0.02)
    monkeypatch.setattr(priors, "HALF_LIVES", (6.0, 50.0))
    stat_data = SimpleNamespace(gamelog=LOG)
    return SimpleNamespace(
        stat_data=stat_data, held=held, report=report, lineups=tmp_path, edges=edges
    )


@pytest.mark.slow
def test_refit_writes_the_table_a_run_loads(store):
    monday = pd.Timestamp("2026-04-13")
    assert league.due(store.stat_data, monday) == "no table yet"
    assert league.stored_games()["game_id"].tolist() == GAMES["game_id"].tolist()

    league.refit(store.stat_data)
    loaded = live.load(store.stat_data)

    table = json.loads(league.TABLE_PATH.read_text())
    assert table["fitted"]["through"] == f"{LAST.date:%Y-%m-%d}"
    assert table["fitted"]["events"] == len(EVENTS)
    rates = loaded.rates
    assert (
        rates["home_edge"] == 0.02
        and np.isfinite([rates["margin_spread"], rates["margin_home"]]).all()
    )
    # The edge is asked to part the sides as they scored, from where the pilots of an even
    # game leave them.
    ((pilots, gap),) = store.edges
    scored = HISTORY.teams.groupby("home")["score"].mean()
    even = sum(pilot.score.mean(axis=0) for pilot in pilots)
    assert even[0] != even[1]
    assert gap == pytest.approx(np.log(scored[True] / scored[False] * even[0] / even[1]) / 2)
    # Its one postseason game's starters, against the pitches usual to each going into it.
    starts = HISTORY.pitchers[HISTORY.pitchers["started"]]
    october = starts["playoff"].to_numpy()
    usual = priors.usual_before(HISTORY, rates | {"postseason_leash": 1.0})
    assert october.sum() == 2
    assert rates["postseason_leash"] == pytest.approx(
        starts.loc[october, "pitches thrown"].sum() / usual.to_numpy()[october].sum()
    )
    # A starter is read beside the league's starters, whom its relievers do not pitch like
    # (what was due of each is scaled by its park in the table, and not here).
    struck_out, everyone = (
        rows["pitcher strikeouts"].sum() / rows["strikeouts due"].sum()
        for rows in (starts, HISTORY.pitchers)
    )
    assert rates["rate"]["strikeout_allowed"] == pytest.approx(struck_out, rel=0.005)
    assert abs(struck_out - everyone) > 0.01
    assert set(rates["park"]["home_run"]) == {"EAS", "WES"}
    assert rates["half_life"]["order"] in priors.RECENT_HALF_LIVES
    assert loaded.tables.loads.shape == (pl.STREAMS,)
    assert set(pd.read_parquet(weekly.SIM_FITS_PATH)["setting"]) == {
        "half_life", "recent_half_life", "prior", "home_edge", "book_weight", "margin_spread",
        "margin_home", "postseason_leash", "load",
    }  # fmt: skip
    game = Game("MLB", LAST.game_id, LAST.date, 2026, "EAS", "WES", start=START)
    # The report keeps a name as the captures do.
    out, open_ = remove_accents(player_name("EAS", 0)), remove_accents(STAR_NAME)
    store.report[:] = [("EAS", out, "Out"), ("WES", open_, "Day-To-Day")]
    inputs = live.inputs(live.as_of(loaded, LAST.date), game, START)
    # Nothing is posted: an unknown arm starts for each side, the star may play, and the
    # bench bats for the one ruled out.
    assert inputs.players[inputs.mound[1]] == "WES starter"
    assert STAR_NAME in inputs.players and player_name("EAS", 0) not in inputs.players
    assert (inputs.orders[0][:, 0] == inputs.bench[0]).all()
    draws = simulate(inputs, 50, np.random.default_rng(0))
    assert (draws.score.sum(axis=1) > 0).all()
    assert league.due(store.stat_data, pd.Timestamp.now() + pd.Timedelta(days=14)) is None


def test_a_store_short_of_the_gamelogs_games_fits_no_table(store):
    held = GAMES["game_id"].iloc[3:]
    store.held["games"] = GAMES[GAMES["game_id"].isin(held)]
    store.held["box"] = BOX[BOX["game_id"].isin(held)]

    with pytest.raises(RefitRefused, match="88% of the gamelog's 24 games"):
        league.refit(store.stat_data)

    assert not league.TABLE_PATH.exists()


def test_a_capture_names_a_games_starters_and_a_side_unposted_sends_out_its_orders_of_late(store):
    """WES posts its order and its pitcher; EAS names an arm nobody has seen, and no order."""
    other = STARTERS[1] if starter("WES", COUNT - 1) == STARTERS[0] else STARTERS[0]
    order = [SUB, *range(1, LINEUP)]
    rows = [
        (True, "pitcher", None, player_name("WES", other)),
        *((True, "batter", at + 1, player_name("WES", slot)) for at, slot in enumerate(order)),
        (False, "pitcher", None, "New Arm"),
        *((False, "batter", at + 1, None) for at in range(LINEUP)),
    ]
    posted = START - pd.Timedelta(hours=2)
    capture(store.lineups, posted, LAST.game_id, rows)
    sitting = pd.Series([EAS[0]])

    away, home = lineups.cards_at(HISTORY, LAST, sitting, 6.0, START)

    assert home.starter == player_id("WES", other) and home.weight.tolist() == [1.0]
    assert home.orders.tolist() == [[player_id("WES", slot) for slot in order]]
    assert (away.starter, away.starter_name) == (lineups.UNKNOWN_STARTER, "New Arm")
    # Its orders of late against the arm it faces, the newest weighing most, the bench in
    # for the batter who sits.
    faced = HISTORY.orders.query("team == 'EAS' and game_date < @LAST.date")
    against = faced[faced["arm"] == HISTORY.arms[home.starter]]
    assert 0 < len(against) < len(faced) and len(away.orders) == len(against)
    assert (away.orders[:, :-1] == [BENCH, *EAS[1:-1]]).all()
    assert set(away.orders[:, -1]) == {EAS[-1], player_id(*TWO_WAY)}
    assert away.weight[-1] == 1 and (np.diff(away.weight) > 0).all()
    assert away.weight[-2] == pytest.approx(0.5 ** (1 / 6))
    # A run before the capture, and one of another game, read no name of it.
    back = Game("MLB", "other", LAST.date, 2026, "EAS", "WES")
    for game, at in ((LAST, posted - pd.Timedelta(minutes=1)), (back, START)):
        away, home = lineups.cards_at(HISTORY, game, sitting.iloc[:0], 6.0, at)
        assert (away.starter, home.starter) == (
            lineups.UNKNOWN_STARTER,
            lineups.UNKNOWN_STARTER - 1,
        )
        assert home.starter_name == "WES starter" and len(home.orders) > 1
        assert (away.orders[:, :-1] == EAS[:-1]).all()


def scheduled(game: int, away: int, home: int, kind: str = "R", status: str = "Scheduled") -> dict:
    return {
        "game_id": game,
        "game_date": "2026-04-09",
        "game_datetime": "2026-04-09T23:05:00Z",
        "away_id": away,
        "home_id": home,
        "game_type": kind,
        "status": status,
    }


def test_the_seasons_games_are_the_gamelogs_and_the_weeks_the_league_lists(store, monkeypatch):
    week = [
        scheduled(game_number(COUNT - 1), 1, 2),
        scheduled(800001, 3, 4),
        scheduled(800002, 1, 2, "F"),
        scheduled(800003, 1, 2, "S"),
        scheduled(800004, 1, 2, status="Final"),
    ]
    codes = ("EAS", "WES", "AZ", "WSH")
    teams = {"teams": [{"id": at, "abbreviation": code} for at, code in enumerate(codes, start=1)]}
    asked = []
    monkeypatch.setattr(live.statsapi, "get", lambda *args: teams)
    monkeypatch.setattr(live.statsapi, "schedule", lambda **dates: asked.append(dates) or week)
    live._scheduled.cache_clear()

    games = live.games(store.stat_data)

    # Last season's games, spring training's and one over are left out, and a game played is
    # listed once.
    played = [str(game_number(number)) for number in range(SEASON_GAMES[0], COUNT)]
    assert [game.game_id for game in games] == [*played, "800001", "800002"]
    last, ahead, playoff = games[-3:]
    assert (last.date, last.away, last.home, last.start) == (LAST.date, "EAS", "WES", START)
    assert ahead == Game(
        "MLB", "800001", pd.Timestamp("2026-04-09"), 2026, "ARI", "WAS",
        start=pd.Timestamp("2026-04-09 23:05"),
    )  # fmt: skip
    assert playoff.playoff and not ahead.playoff
    live.games(store.stat_data)
    assert len(asked) == 1
    live._scheduled.cache_clear()


def test_the_leagues_week_gives_up_on_a_hung_host(store, monkeypatch):
    codes = {"teams": [{"id": 1, "abbreviation": "EAS"}]}
    waited, answered = [], []

    def hung(url: str, **asked):
        if "timeout" not in asked:
            pytest.fail(f"{url} was asked with no timeout: a hung host holds the run for good")
        waited.append(asked["timeout"])
        if "/teams" in url and answered:
            return SimpleNamespace(status_code=200, json=lambda: codes)
        raise requests.ReadTimeout(url)

    monkeypatch.setattr(requests, "get", hung)
    # The teams' codes hang first, then the week's schedule once those have come.
    for _ in range(2):
        live._scheduled.cache_clear()
        with pytest.raises(requests.ReadTimeout):
            live.games(store.stat_data)
        answered.append("teams")

    assert waited == [REQUEST_TIMEOUT_S] * 3


@pytest.fixture
def short_walk(store, monkeypatch):
    """The walk cut to its wiring: a few simulated games each, and one posted line."""
    monkeypatch.setattr(
        validate, "simulate_game", lambda *args, **_: simulate_game(*args, n_sims=200)
    )
    monkeypatch.setitem(walk.ALL_MARKETS, "MLB", MARKETS)
    posted = pd.DataFrame(
        {
            "Date": f"{LAST.date:%Y-%m-%d}",
            "Player": [STAR_NAME, "nobody listed"],
            "market": "total bases",
            "Line": 1.5,
            "Result": 2.0,
            "Odds": 0.5,
        }
    )
    monkeypatch.setattr(gates, "posted_lines", lambda *args: posted)
    return store


@pytest.mark.slow
def test_a_walk_sets_each_game_against_its_box_and_its_final_score(short_walk, monkeypatch):
    read = {}
    fit_tables = walk.fit_tables

    def spy(events, history, lines):
        read["through"] = history.teams["game_date"].max()
        return fit_tables(events, history, lines)

    monkeypatch.setattr(walk, "fit_tables", spy)

    frames = walk.walk(game_date(COUNT - 2), LAST.date, LOG)

    # The season is replayed on a table of the seasons before it.
    assert read == {"through": game_date(SEASON_GAMES[0] - 1)}
    (line,) = frames["posted"].to_dict("records")
    assert line["Result"] == 2.0 and 0 < line["P"] < 1
    rows = frames["players"].set_index(["game_id", "Player", "market", "segment"])["Result"]
    box = BOX[(BOX["game_id"] == LAST.game_id) & (BOX["player"] == player_id("WES", STAR))]
    bases = box["singles"] + 2 * box["doubles"] + 3 * box["triples"] + 4 * box["home runs"]
    assert rows[LAST.game_id, STAR_NAME, "total bases", "full"] == bases.sum()
    assert rows[LAST.game_id, STAR_NAME, "total bases", "first"] == bases[box["inning"] == 1].sum()
    # A starter's game: his strikeouts by inning, and what his whole game decides.
    arm = player_id("WES", starter("WES", COUNT - 1))
    name = player_name("WES", starter("WES", COUNT - 1))
    pitched = BOX[(BOX["game_id"] == LAST.game_id) & (BOX["player"] == arm)]
    assert rows[LAST.game_id, name, MARKETS[1], "full"] == pitched["pitcher strikeouts"].sum()
    opening = pitched.loc[pitched["inning"] == 1, "pitcher strikeouts"].sum()
    assert rows[LAST.game_id, name, MARKETS[1], "first"] == opening
    logged = LOG[(LOG["gameId"] == int(LAST.game_id)) & (LOG["playerId"] == arm)].iloc[0]
    outs, runs = logged["pitching outs"], logged["runs allowed"]
    fantasy = (
        5 * logged["pitcher win"]
        + 3 * logged["pitcher strikeouts"]
        - 3 * runs
        + 3 * (outs // 3)
        + 5 * (outs >= 18 and runs <= 3)
    )
    assert rows[LAST.game_id, name, MARKETS[2], "full"] == pytest.approx(fantasy)
    assert (LAST.game_id, name, MARKETS[2], "first") not in rows.index
    # A reliever's strikeouts are nobody's.
    assert not frames["players"]["Player"].str.endswith(f"P{STARTERS[1] + 1}").any()
    lines = frames["lines"].query("game_id == @LAST.game_id and segment == 'full' and run == 'own'")
    ended = GAMES.iloc[-1]
    assert lines.set_index("market")["Result"][["away", "home"]].tolist() == [
        ended["away_score"], ended["home_score"],
    ]  # fmt: skip


@pytest.mark.slow
def test_a_listed_walk_replays_each_game_on_the_orders_a_run_before_it_could_project(
    short_walk, monkeypatch
):
    asked = []
    projected_cards = walk.projected_cards

    def spy(history, game, sitting, half_life):
        cards = projected_cards(history, game, sitting, half_life)
        asked.append((game.game_id, half_life, len(cards[0].orders)))
        return cards

    monkeypatch.setattr(walk, "projected_cards", spy)

    frames = walk.walk(LAST.date, LAST.date, LOG, listed=True)

    ((game_id, half_life, orders),) = asked
    assert game_id == LAST.game_id and half_life in priors.RECENT_HALF_LIVES and orders > 1
    (line,) = frames["posted"].to_dict("records")
    assert 0 < line["P"] < 1


def test_a_finished_game_is_laid_out_off_the_store_for_a_replay(store):
    arm = player_name("WES", starter("WES", COUNT - 1))
    players = (STAR_NAME, "EAS other", "WES other", arm, player_name("WES", SUB))
    held = SimpleNamespace(history=HISTORY)

    played = walk.played(held, LAST, players)

    ended = GAMES.iloc[-1]
    assert played.score.tolist() == [ended["away_score"], ended["home_score"]]
    assert played.book is None
    assert played.appeared.tolist() == [True, False, False, True, False]
    box = BOX[BOX["game_id"] == LAST.game_id]
    assert played.box.sum(axis=0)[pl.PA] == box["plateAppearances"].sum()
    unstored = Game("MLB", "elsewhere", LAST.date, 2026, "EAS", "WES")
    assert walk.played(held, unstored, players) is None
