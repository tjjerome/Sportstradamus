"""Football's usage summary, history and game inputs, on made-up play-by-play."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from sportstradamus.collectors.weather_capture import CAPTURE_DTYPES
from sportstradamus.helpers.io import write_capture_parquet
from sportstradamus.simulation import inputs as run_inputs
from sportstradamus.simulation import roster
from sportstradamus.simulation.football import fit, live, pregame, priors, usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    TIERS,
    History,
    baselines,
    games_of,
    listed_roster,
    load_history,
    past_roster,
    tiers,
)
from sportstradamus.simulation.football.inputs import (
    PLAYER_PULLS,
    SHARES,
    TEAM_PULLS,
    League,
    build_inputs,
    position_rank,
)
from sportstradamus.simulation.football.priors import HALF_LIVES, STALE_GAMES, fit_pulls
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import PRIOR_RANGE, decayed_before, game_clock, shrunk
from sportstradamus.stats import nfl, weather_features
from tests.golden.simulation_plays import (
    UNLISTED,
    game_date,
    gamelog,
    gsis_ids,
    snap_counts,
    synthetic_pbp,
)

# The last made-up game: each team's first quarterback has sat for the two before it.
LAST = Game("NFL", "g39", game_date(39), 2026, "AWY", "HOM")
HOME_EDGE = 0.05
# A run the day before the last game, and how often a listed player then plays.
RUN = LAST.date - pd.Timedelta(hours=6)
PLAY_SHARE = {
    "listed": {"Questionable": 0.7, "Doubtful": 0.02},
    "unlisted": [0.9, 0.3, 0.1, 0.05, 0.02],
    "last_game": [0.9] * TIERS,
    "promoted": {"unlisted": [0.95, 0.6, 0.5, 0.3, 0.2], "last_game": [0.95] * TIERS},
}
REPORT = pd.DataFrame(columns=["team", "player id", "status"])
WEATHER_PULLS = {"level": 0.01, "gale": -0.02, "wet": -0.1, "frost": -0.3}


@pytest.fixture(scope="module")
def pbp():
    return synthetic_pbp()


@pytest.fixture(scope="module")
def stored(pbp):
    return usage.summarize(pbp)


@pytest.fixture(scope="module")
def took_field(pbp):
    return usage.fielded(snap_counts(pbp), gsis_ids())


@pytest.fixture(scope="module")
def history(stored, took_field):
    return load_history(*stored, took_field, gamelog())


@pytest.fixture(scope="module")
def rates(history):
    found = baselines(history)
    pulls = fit_pulls(history, found, since=game_date(10))
    return (
        found
        | pulls
        | {
            "home_edge": HOME_EDGE,
            "form_sd": pregame.FORM_START,
            "pass_lean_sd": pregame.PASS_LEAN_START,
        }
    )


@pytest.fixture(scope="module")
def league(pbp, history, rates):
    return League(history, compile_tables(fit.fit(pbp, history.positions)), rates)


@pytest.fixture(scope="module")
def inputs(league):
    listed = past_roster(league.history, LAST)
    # The away team names no starter.
    listed["starter"] &= listed["side"] == 1
    return build_inputs(league, LAST, listed)


def test_every_catch_is_credited_to_its_passer_and_its_receiver(pbp, stored):
    players, _ = stored
    by_team = players.groupby(["game_id", "team"])[
        ["completions", "receptions", "passing yards", "receiving yards"]
    ].sum()

    assert (by_team["completions"] == by_team["receptions"]).all()
    assert (by_team["passing yards"] == by_team["receiving yards"]).all()
    assert by_team["completions"].sum() == (pbp["complete_pass"] == 1).sum()


def test_a_scramble_is_a_dropback_and_a_carry_but_no_designed_run(stored):
    players, _ = stored
    dropped_back = players["attempts"] + players["sacks taken"] + players["scrambles"]

    assert players["scrambles"].sum() > 0
    assert (players["dropbacks"] == dropped_back).all()
    assert (players["carries"] >= players["designed carries"] + players["scrambles"]).all()


def test_the_quarters_points_sum_to_the_final_score(pbp, stored):
    _, teams = stored
    final = pbp.groupby("game_id")[["total_away_score", "total_home_score"]].max()
    points = teams.groupby(["game_id", "home"])["points"].sum().unstack()

    assert teams["qtr"].nunique() == 4
    assert (points[False] == final["total_away_score"]).all()
    assert (points[True] == final["total_home_score"]).all()


def test_history_keeps_an_unlisted_players_touches_in_his_teams_totals(stored, history):
    players, _ = stored
    by_team = history.players.groupby(["game_id", "team"])

    assert not history.players["player id"].str.endswith(UNLISTED).any()
    assert by_team["team targets"].first().sum() == players["targets"].sum()
    assert (by_team["team targets"].first() >= by_team["targets"].sum()).all()


def test_only_a_listed_positions_snaps_count_and_under_the_gamelogs_team_code():
    counts = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1", "g1", "g1"],
            "season": 2026,
            "team": ["LA", "LA", "LA", "LA", "SEA"],
            "position": ["HB", "G", "WR", "HB", "TE"],
            "pfr_player_id": ["back", "guard", "nobody", "back", "end"],
        }
    )
    ids = pd.Series({"back": "00-1", "guard": "00-2", "end": "00-3"})

    took_field = usage.fielded(counts, ids)

    # The guard is no skill player, nflverse knows no id for the receiver, the back is one.
    assert took_field.to_dict("records") == [
        {"game_id": "g1", "season": 2026, "team": "LAR", "player id": "00-1"},
        {"game_id": "g1", "season": 2026, "team": "SEA", "player id": "00-3"},
    ]


def test_a_game_he_took_the_field_in_without_a_touch_is_a_row_of_zeros(stored, took_field):
    # The second quarterback takes no snap before the change of passer; here he holds a kick.
    held = pd.DataFrame([{"game_id": "g5", "season": 2026, "team": "AWY", "player id": "AWY-QB2"}])

    rows = load_history(*stored, pd.concat([took_field, held]), gamelog()).players
    game = rows[rows["game_id"] == "g5"].set_index("player id")

    assert game.at["AWY-QB2", "dropbacks"] == 0 and game.at["AWY-QB2", "game_date"] == game_date(5)
    assert game.at["AWY-QB2", "team targets"] == game.at["AWY-WR", "team targets"] > 0
    assert len(rows) == len(load_history(*stored, took_field, gamelog()).players) + 1


def test_a_defense_allowed_what_the_offense_it_faced_did(history):
    teams = history.teams.set_index(["game_id", "team"])
    away, home = teams.loc[("g0", "AWY")], teams.loc[("g0", "HOM")]

    assert away["completions allowed"] == home["completions"]
    assert home["sacks taken allowed"] == away["sacks taken"]


def test_baselines_split_a_teams_targets_by_position_and_the_unlisted(history):
    share = baselines(history)["share"]["targets"]

    # The made-up plays aim 45 % of throws at the receiver, 25 % at the tight end, 20 % at
    # the back and 10 % at the fullback no gamelog lists.
    assert share["WR"] == pytest.approx(0.45, abs=0.03)
    assert share["TE"] == pytest.approx(0.25, abs=0.03)
    assert share["other"] == pytest.approx(0.10, abs=0.02)
    assert share["QB"] == 0


def test_a_past_roster_sits_a_recent_player_who_did_not_appear(history):
    listed = roster.past(history.players, LAST, games=6).set_index("player id")
    longer_gone = roster.past(history.players, LAST, games=2)

    assert listed.loc["AWY-QB", "play_chance"] == 0
    assert listed.loc["AWY-QB2", "play_chance"] == 1
    assert (listed["side"] == listed.index.str.startswith("HOM")).all()
    assert "AWY-QB" not in set(longer_gone["player id"])


def test_a_players_tier_is_the_band_of_his_touches_with_passers_in_bands_of_their_own(history):
    players = pd.DataFrame(
        {
            "position": ["WR", "WR", "RB", "RB", "TE", "QB", "QB", "QB"],
            "targets": [0, 1, 2, 6, 13, 0, 0, 0],
            "designed carries": [0, 0, 2, 20, 0, 2, 3, 0],
            "dropbacks": [0, 0, 0, 0, 0, 10, 10, 40],
        }
    )

    # A quarterback's dozen plays are a relief appearance; a back's are a full day.
    assert tiers(players).tolist() == [0, 1, 3, 6, 5, 7, 8, 9]
    assert max(tiers(players)) == TIERS - 1
    assert history.players["tier"].tolist() == tiers(history.players).tolist()


def test_a_past_roster_names_the_quarterback_who_started(history):
    listed = past_roster(history, LAST).set_index("player id")

    assert listed.index[listed["starter"]].tolist() == ["AWY-QB2", "HOM-QB2"]
    assert listed.loc["HOM-WR", ["name", "position"]].tolist() == ["HOM WR", "WR"]


def test_a_listed_roster_starts_the_latest_starter_the_report_leaves_a_chance(history):
    # Each second quarterback started the last two games; the first has been two games gone.
    def starters(*report: tuple[str, str, str]) -> list[str]:
        rows = pd.DataFrame(report, columns=["team", "player id", "status"])
        listed = listed_roster(history, LAST, rows, PLAY_SHARE)
        return listed.loc[listed["starter"], "player id"].tolist()

    listed = listed_roster(history, LAST, REPORT.iloc[:0], PLAY_SHARE).set_index("player id")

    assert listed.loc["HOM-WR", ["name", "position", "side"]].tolist() == ["HOM WR", "WR", 1]
    assert listed.loc[["AWY-QB", "AWY-QB2"], "play_chance"].tolist() == [0.1, 0.9]
    assert starters() == ["AWY-QB2", "HOM-QB2"]
    assert starters(("AWY", "AWY-QB2", "Questionable")) == ["AWY-QB2", "HOM-QB2"]
    assert starters(("AWY", "AWY-QB2", "Out")) == ["AWY-QB", "HOM-QB2"]
    assert starters(("AWY", "AWY-QB2", "Out"), ("AWY", "AWY-QB", "Out")) == ["HOM-QB2"]


def test_the_starter_is_the_quarterback_who_started_last_not_first():
    # One quarterback starts the first and fourth weeks, the other the two between.
    players = pd.DataFrame(
        {
            "game_id": [f"g{week}" for week in range(4) for _ in range(2)],
            "game_date": [game_date(week) for week in range(4) for _ in range(2)],
            "team": "HOM",
            "player id": ["opener", "reliever"] * 4,
            "starts": [1, 0, 0, 1, 0, 1, 1, 0],
            "tier": 0,
            "position": "QB",
        }
    )
    names = pd.Series({"opener": "Opener", "reliever": "Reliever"})
    history = History(players, None, names, names.map(lambda name: "QB"))

    def starter(week: int) -> list[str]:
        game = Game("NFL", f"g{week}", game_date(week), 2026, "AWY", "HOM")
        listed = listed_roster(history, game, REPORT, PLAY_SHARE)
        return listed.loc[listed["starter"], "player id"].tolist()

    assert starter(4) == ["opener"]
    # A run before the fourth week has not seen who starts it.
    assert starter(3) == ["reliever"]


@pytest.fixture
def captures(tmp_path, monkeypatch, league):
    """Three captured reports, the middle one the newest a run at ``RUN`` reads."""
    monkeypatch.setattr(run_inputs, "INJURY_CAPTURE_DIR", tmp_path)
    # The report's own code for the away team.
    monkeypatch.setitem(usage.TEAM_CODES, "AWAY", "AWY")
    for hours, rows in (
        (-30, [("AWAY", "AWY TE", "Out")]),
        (
            -2,
            [
                ("AWAY", "Awy Wr Jr.", "Out"),
                ("HOM", "AWY RB", "Out"),
                ("HOM", "HOM TE", "Doubtful"),
            ],
        ),
        (3, [("AWAY", "AWY RB", "Out")]),
    ):
        report = pd.DataFrame(rows, columns=["team", "name", "status"])
        write_capture_parquet(report, tmp_path / "NFL", RUN + pd.Timedelta(hours=hours))
    monkeypatch.setattr(weather_features, "WEATHER_CAPTURE_DIR", tmp_path / "weather")
    # A storm the run could read, then a fair day forecast only after it.
    for hours, wind, rain in ((-30, 4.0, 0.0), (-2, 21.0, 2.5), (3, 4.0, 0.0)):
        polled_at = RUN + pd.Timedelta(hours=hours)
        hour = pd.DataFrame(
            {
                "polled_at": polled_at,
                "game_id": LAST.game_id,
                "roof": "open",
                "kickoff": LAST.date + pd.Timedelta(hours=18),
                "wind_speed_10m": wind,
                "temperature_2m": 50.0,
                "precipitation": rain,
                "snowfall": 0.0,
            },
            index=[0],
        )
        typed = hour.reindex(columns=list(CAPTURE_DTYPES)).astype(CAPTURE_DTYPES)
        write_capture_parquet(typed, tmp_path / "weather" / "NFL", polled_at)
    table = league.rates | {"play_share": PLAY_SHARE, "weather": WEATHER_PULLS}
    return League(league.history, league.tables, table)


def test_live_inputs_seat_each_player_by_the_report_of_his_own_team_as_of_the_run(captures):
    built = live.inputs(captures, LAST, RUN)
    chance = dict(zip(built.players, built.play_chance, strict=False))

    # The receiver is out under the report's code for his team and its spelling of his name.
    assert chance["AWY WR"] == 0
    # The back is named by the other team's report alone, and by his own only after the run.
    assert chance["AWY RB"] == 0.9
    assert chance["AWY TE"] == 0.9
    assert chance["HOM TE"] == PLAY_SHARE["listed"]["Doubtful"]
    assert built.players[built.quarterbacks[0][0]] == "AWY QB2"


def test_inputs_carry_who_waits_on_whom_and_the_chance_he_plays_at_once_promoted(league):
    # The second quarterback started the last two games; the first has been two games gone.
    report = pd.DataFrame([("AWY", "AWY-QB2", "Out")], columns=["team", "player id", "status"])

    built = build_inputs(league, LAST, listed_roster(league.history, LAST, report, PLAY_SHARE))

    first, second = built.players.index("AWY QB"), built.players.index("AWY QB2")
    assert built.ahead.shape == (len(built.play_chance),) * 2
    assert np.argwhere(built.ahead).tolist() == [[first, second]]
    assert (built.play_chance[first], built.promoted_chance[first]) == (0.1, 0.5)
    assert (built.play_chance[second], built.promoted_chance[second]) == (0.0, 0.0)


def test_live_inputs_play_in_the_weather_the_run_could_read(captures):
    fair = dict.fromkeys(WEATHER_PULLS, 0.0)
    dry = live.inputs(
        League(captures.history, captures.tables, captures.rates | {"weather": fair}), LAST, RUN
    )

    built = live.inputs(captures, LAST, RUN)

    # Wind of 21 mph reads as 20, ten past the calm, and the game is wet.
    assert built.pass_odds == pytest.approx(dry.pass_odds * np.exp(0.01 - 0.02 * 10 - 0.1))
    assert built.pace == pytest.approx(dry.pace)


def test_the_seasons_games_are_the_schedules_rows_played_or_not():
    schedule = pd.DataFrame(
        {
            "game_id": ["2026_13_KC_BUF", "2026_19_LA_SEA"],
            "season": [2026, 2026],
            "game_type": ["REG", "WC"],
            "gameday": ["2026-12-06", "2027-01-16"],
            # A playoff game is listed before its hour is set.
            "gametime": ["13:00", None],
            "away_team": ["KC", "LAR"],
            "home_team": ["BUF", "SEA"],
        }
    )
    kickoff = pd.Timestamp("2026-12-06 18:00")

    assert live.games(SimpleNamespace(schedule=schedule)) == [
        Game(
            "NFL", "2026_13_KC_BUF", pd.Timestamp("2026-12-06"), 2026, "KC", "BUF", False, kickoff
        ),
        Game("NFL", "2026_19_LA_SEA", pd.Timestamp("2027-01-16"), 2026, "LAR", "SEA", True),
    ]


def test_a_season_no_update_fetched_is_fetched_once_as_its_games_are_read(monkeypatch):
    schedule = pl.DataFrame(
        {
            "game_id": ["2026_13_LA_SEA"],
            "season": [2026],
            "game_type": ["REG"],
            "gameday": ["2026-12-06"],
            "gametime": ["13:00"],
            "away_team": ["LA"],
            "home_team": ["SEA"],
        }
    )
    fetched = []
    monkeypatch.setattr(nfl.nflr, "load_schedules", lambda seasons: fetched.append(1) or schedule)
    # As ``reflect --skip-update`` and an off-season update leave it.
    stat_data = nfl.StatsNFL()

    first, again = live.games(stat_data), live.games(stat_data)

    assert [(game.game_id, game.away) for game in first] == [("2026_13_LA_SEA", "LAR")]
    assert again == first and len(fetched) == 1


def test_a_schedule_the_fetch_failed_on_lists_no_game(monkeypatch):
    monkeypatch.setattr(nfl.nflr, "load_schedules", lambda seasons: 1 / 0)

    assert live.games(nfl.StatsNFL()) == []


def test_a_league_as_of_a_day_holds_the_games_before_it_alone(league):
    then = live.as_of(league, game_date(38))

    assert then.history.players["game_date"].max() == game_date(37)
    assert then.history.teams["game_date"].max() == game_date(37)
    assert then.tables is league.tables and then.rates is league.rates
    assert then.history.names is league.history.names
    # The league it was cut from keeps every game.
    assert league.history.teams["game_date"].max() == LAST.date


def test_the_games_of_a_history_are_its_home_rows_in_date_order(history):
    games = games_of(history.teams)

    assert len(games) == 40 and games[-1] == LAST


def test_inputs_list_the_away_team_first_and_each_teams_other_slot_last(inputs):
    away = [name for name in inputs.players if name.startswith("AWY")]

    assert inputs.players[: len(away)] == tuple(away)
    assert away[-1] == "AWY other" and inputs.players[-1] == "HOM other"
    assert inputs.team.tolist() == [0] * len(away) + [1] * (len(inputs.players) - len(away)) + [0]


def test_the_named_starter_leads_the_quarterbacks_and_dropbacks_order_the_rest(inputs):
    away, home = ([inputs.players[index] for index in depth] for depth in inputs.quarterbacks)

    # Two games have not yet outweighed the first quarterback's thirty-seven.
    assert away == ["AWY QB", "AWY QB2"]
    assert home == ["HOM QB2", "HOM QB"]
    assert inputs.play_chance[inputs.players.index("AWY QB")] == 0


def test_shares_follow_what_each_player_did_and_the_other_slot_reads_the_leagues(inputs, rates):
    share = dict(zip(inputs.players, inputs.target_share, strict=False))

    assert share["AWY WR"] > share["AWY TE"] > share["AWY RB"] > share["AWY QB2"]
    assert share["AWY QB2"] == pytest.approx(0, abs=1e-3)
    assert share["AWY other"] == rates["share"]["targets"]["other"]


def test_a_player_with_no_game_behind_him_reads_the_league_rates_of_his_position_and_rank(league):
    listed = past_roster(league.history, LAST)
    rookie = {"player id": "new", "name": "New Back", "position": "RB", "side": 0}
    sure = {"play_chance": 1.0, "promoted_chance": 1.0, "ahead": (), "starter": False}
    listed = pd.concat([listed, pd.DataFrame([rookie | sure])], ignore_index=True)

    built = build_inputs(league, LAST, listed)

    index = built.players.index("New Back")
    # He ranks behind the back the team already has.
    assert built.carry_share[index] == pytest.approx(
        league.rates["share"]["designed carries"]["RB"][1]
    )
    assert built.rush_scale[index] == built.catch_odds[index] == 1.0


def test_a_position_rank_orders_a_teams_players_by_share_and_levels_the_tail():
    # One team's five backs, two of them unseen, and another team's one.
    events = pd.Series([6.0, 3.0, 0.0, 0.0, 1.0, 2.0])
    trials = pd.Series([10.0, 10.0, 0.0, 0.0, 10.0, 10.0])
    team = pd.Series(["x"] * 5 + ["y"])

    assert position_rank(events, trials, [team]).tolist() == [0, 1, 2, 2, 2, 0]


def test_a_listing_gives_a_recent_player_who_sat_a_row_of_zeros(history):
    listed = priors.listings(history, since=game_date(38))
    sat = listed[listed["sat"]]

    # Each first quarterback sat the last two games, having played one of his team's four
    # before them.
    assert sat.groupby("player id").size().to_dict() == {"AWY-QB": 2, "HOM-QB": 2}
    assert not sat["targets"].any() and not sat["team targets"].any()
    assert len(listed) == len(history.players) + 4


def test_inputs_pull_a_share_from_the_sums_the_fit_read(league, inputs):
    rates = league.rates
    listed = priors.listings(league.history, since=LAST.date)
    clock = game_clock(listed, "player id", ~listed["sat"], **rates["stale"])
    before = decayed_before(listed, "player id", rates["half_life"]["usage"], clock)
    seen = before[(listed["game_id"] == LAST.game_id) & (listed["player id"] == "HOM-WR")].iloc[0]

    expected = shrunk(
        seen["targets"],
        seen["team targets"],
        rates["share"]["targets"]["WR"][0],
        rates["prior"]["targets"],
    )

    assert inputs.target_share[inputs.players.index("HOM WR")] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("name", "stat", "group"),
    [
        ("target_share", "targets", "receiver_group"),
        ("carry_share", "designed carries", "rusher_group"),
    ],
)
def test_the_fit_deals_a_teams_shares_as_the_engine_does(league, inputs, name, stat, group):
    listed = past_roster(league.history, LAST)
    rows = listed.assign(
        game_id=LAST.game_id,
        team=np.take(["AWY", "HOM"], listed["side"]),
        sat=listed["play_chance"] == 0,
    )
    index = [inputs.players.index(player) for player in listed["name"]]
    n_players = len(inputs.players)

    dealt = priors.dealer(rows, stat, league.rates["share"][stat]["other"])(
        getattr(inputs, name)[index], inputs.same_position[name]
    )
    cumulative, slot = pregame._slot_shares(
        inputs,
        (name, f"red_zone_{name}"),
        inputs.play_chance[None, :n_players] == 1,
        np.ones((1, n_players)),
        getattr(inputs, group),
        0.0,
    )

    engine = np.zeros(n_players + 1)
    for side in (0, 1):
        engine[slot[side]] = np.diff(cumulative[side * 2], prepend=0.0)
    assert dealt == pytest.approx(engine[index][~rows["sat"].to_numpy()], abs=1e-6)


def test_the_home_team_plays_at_the_home_edge_and_the_away_team_at_its_negative(inputs):
    assert inputs.strength.tolist() == [-HOME_EDGE, HOME_EDGE]


def test_a_game_is_drawn_at_the_spreads_the_table_holds(league):
    spreads = {"form_sd": 0.09, "pass_lean_sd": 0.33}
    held = replace(league, rates=league.rates | spreads)

    built = build_inputs(held, LAST, past_roster(league.history, LAST))

    assert (built.form_sd, built.pass_lean_sd) == (0.09, 0.33)
    assert built.usage_focus["target_share"] == league.rates["usage_focus"]["targets"]


def test_the_engine_plays_a_game_built_from_history(inputs):
    draws = simulate(inputs, 200, np.random.default_rng(3))
    sitting = inputs.players.index("AWY QB")

    assert not draws.box[:, sitting].any()
    assert (draws.score.sum(axis=1) > 0).all()


def test_the_fit_reads_a_half_life_and_a_prior_for_every_share_and_multiplier(rates):
    assert set(rates["half_life"]) == {"usage", "skill", "team"}
    assert set(rates["half_life"].values()) <= set(HALF_LIVES)
    assert set(rates["prior"]) == {*SHARES.values(), *PLAYER_PULLS, *TEAM_PULLS}
    low, high = PRIOR_RANGE
    assert all(low * 0.999 < prior < high * 1.001 for prior in rates["prior"].values())
    assert set(rates["stale"]) == {"new_season", "new_team"}
    assert set(rates["stale"].values()) <= set(STALE_GAMES)
    assert set(rates["same_position"]) == set(SHARES.values())
    assert set(rates["usage_focus"]) == set(SHARES.values())


def test_a_shares_focus_is_read_off_its_counts_around_the_shares_dealt(history, monkeypatch):
    found, read = baselines(history), []

    def reading(events, trials, chance):
        read.append((events, trials, chance))
        return 0.02

    monkeypatch.setattr(priors, "shared_variance", reading)
    since = game_date(10)
    pulls = fit_pulls(history, found, since)

    assert pulls["usage_focus"] == dict.fromkeys(SHARES.values(), pytest.approx(49.0))
    # Read on the settings found: the counts of those who played, around the shares their
    # team's listing dealt them at the fitted prior, rates and same-group weight.
    listed = priors.listings(history, since)
    clock = game_clock(listed, "player id", ~listed["sat"], *pulls["stale"].values())
    before = decayed_before(listed, "player id", pulls["half_life"]["usage"], clock)
    late = listed["game_date"] >= since
    rows, before = listed[late], before[late]
    # Designed carries: their same-group weight runs far from where its search starts.
    stat = "designed carries"
    share = pulls["share"][stat]
    cell = [rows["game_id"], rows["team"], rows["position"]]
    rank = position_rank(before[stat], before[f"team {stat}"], cell)
    toward = np.array(
        [share[spot][place] for spot, place in zip(rows["position"], rank, strict=True)]
    )
    usual = shrunk(
        before[stat].to_numpy(), before[f"team {stat}"].to_numpy(), toward, pulls["prior"][stat]
    )
    dealt = priors.dealer(rows, stat, share["other"])(usual, pulls["same_position"][stat])
    playing = ~rows["sat"].to_numpy()
    # The settings are searched one at a time, so the reading of those found is among the
    # last search's.
    assert any(
        np.array_equal(events, rows[stat].to_numpy()[playing])
        and np.array_equal(trials, rows[f"team {stat}"].to_numpy()[playing])
        and np.allclose(chance, dealt)
        for events, trials, chance in read
    )


def test_a_tables_settings_mark_each_fitted_value_that_ran_to_an_end_of_its_search():
    low, high = PRIOR_RANGE
    rates = {
        "half_life": {"usage": HALF_LIVES[0], "skill": HALF_LIVES[-1], "team": 8.0},
        # Two inside 1 % of an end of the search, by ratio, and two just outside it.
        "prior": {"a": low * 1.009, "b": low * 1.011, "c": high / 1.009, "d": high / 1.011},
        "share": {"targets": {"other": 0.1}},
        # No game at all is a real answer for a change; the longest tried may not be.
        "stale": {"new_season": STALE_GAMES[0], "new_team": STALE_GAMES[-1]},
        "same_position": {"targets": 0.2, "red zone targets": 199.0, "designed carries": 3.0},
        "usage_focus": {"targets": 60.0, "designed carries": np.inf},
        "home_edge": 0.0,
        "form_sd": pregame.FORM_START * 2,
        "pass_lean_sd": pregame.PASS_LEAN_START * 1.5,
        "book_weight": 0.5,
        "play_share": {"listed": {"Doubtful": 0.0}, "unlisted": [0.9], "last_game": [0.9]},
        "weather": {"level": 0.0, "gale": -0.02},
    }

    settings = priors.fitted_settings(rates)

    assert list(settings.columns) == ["setting", "group", "value", "at_bound"]
    assert settings["value"].dtype == float and settings["at_bound"].dtype == bool
    assert {
        (row.setting, row.group): (row.value, row.at_bound) for row in settings.itertuples()
    } == {
        ("half_life", "usage"): (HALF_LIVES[0], True),
        ("half_life", "skill"): (HALF_LIVES[-1], True),
        ("half_life", "team"): (8.0, False),
        ("prior", "a"): (low * 1.009, True),
        ("prior", "b"): (low * 1.011, False),
        ("prior", "c"): (high / 1.009, True),
        ("prior", "d"): (high / 1.011, False),
        ("stale", "new_season"): (STALE_GAMES[0], False),
        ("stale", "new_team"): (STALE_GAMES[-1], True),
        ("same_position", "targets"): (0.2, True),
        ("same_position", "red zone targets"): (199.0, True),
        ("same_position", "designed carries"): (3.0, False),
        ("usage_focus", "targets"): (60.0, False),
        ("usage_focus", "designed carries"): (np.inf, False),
        ("home_edge", ""): (0.0, False),
        ("form_spread", ""): (pregame.FORM_START * 2, True),
        ("pass_lean", ""): (pregame.PASS_LEAN_START * 1.5, False),
        ("book_weight", ""): (0.5, False),
        ("play_share", "Doubtful"): (0.0, False),
        ("weather", "level"): (0.0, False),
        ("weather", "gale"): (-0.02, False),
    }
    for weight in (0.9992, 0.0008):
        book = priors.fitted_settings(rates | {"book_weight": weight}).set_index("setting")
        assert book.loc["book_weight", "at_bound"], weight


def test_a_fitted_share_keeps_the_unlisted_part_and_ranks_the_positions(history, rates):
    share = rates["share"]["targets"]

    assert share["other"] == baselines(history)["share"]["targets"]["other"]
    assert share["WR"][0] > share["TE"][0] > share["RB"][0] > share["QB"][0]
