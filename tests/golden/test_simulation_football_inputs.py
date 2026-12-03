"""Football's usage summary, history and game inputs, on made-up play-by-play."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import roster
from sportstradamus.simulation.football import fit, usage
from sportstradamus.simulation.football.engine import simulate
from sportstradamus.simulation.football.history import (
    baselines,
    games_of,
    load_history,
    past_roster,
)
from sportstradamus.simulation.football.inputs import (
    PLAYER_PULLS,
    SHARES,
    TEAM_PULLS,
    League,
    build_inputs,
)
from sportstradamus.simulation.football.priors import HALF_LIVES, fit_pulls
from sportstradamus.simulation.football.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import PRIOR_RANGE
from tests.golden.simulation_plays import UNLISTED, game_date, gamelog, synthetic_pbp

# The last made-up game: each team's first quarterback has sat for the two before it.
LAST = Game("NFL", "g39", game_date(39), "AWY", "HOM")
HOME_EDGE = 0.05


@pytest.fixture(scope="module")
def pbp():
    return synthetic_pbp()


@pytest.fixture(scope="module")
def stored(pbp):
    return usage.summarize(pbp)


@pytest.fixture(scope="module")
def history(stored):
    return load_history(*stored, gamelog())


@pytest.fixture(scope="module")
def rates(history):
    found = baselines(history)
    return found | fit_pulls(history, found, since=game_date(10)) | {"home_edge": HOME_EDGE}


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


def test_recent_players_leaves_out_one_who_has_since_played_elsewhere():
    first, second = game_date(0), game_date(1)
    appearances = pd.DataFrame(
        {
            "game_id": ["a", "a", "b", "b"],
            "game_date": [first, first, second, second],
            "team": ["AWY", "AWY", "AWY", "HOM"],
            "player id": ["stays", "traded", "stays", "traded"],
        }
    )

    assert roster.recent_players(appearances, "AWY", game_date(2), games=2) == ["stays"]
    assert roster.recent_players(appearances, "HOM", game_date(2), games=2) == ["traded"]
    assert roster.recent_players(appearances, "AWY", second, games=2) == ["stays", "traded"]


def test_a_past_roster_sits_a_recent_player_who_did_not_appear(history):
    listed = roster.past(history.players, LAST, games=6).set_index("player id")
    longer_gone = roster.past(history.players, LAST, games=2)

    assert listed.loc["AWY-QB", "play_chance"] == 0
    assert listed.loc["AWY-QB2", "play_chance"] == 1
    assert (listed["side"] == listed.index.str.startswith("HOM")).all()
    assert "AWY-QB" not in set(longer_gone["player id"])


def test_a_past_roster_names_the_quarterback_who_started(history):
    listed = past_roster(history, LAST).set_index("player id")

    assert listed.index[listed["starter"]].tolist() == ["AWY-QB2", "HOM-QB2"]
    assert listed.loc["HOM-WR", ["name", "position"]].tolist() == ["HOM WR", "WR"]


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
    assert sum(value for name, value in share.items() if name.startswith("HOM")) == pytest.approx(
        1.0, abs=0.03
    )


def test_a_player_with_no_game_behind_him_reads_his_positions_league_rates(league):
    listed = past_roster(league.history, LAST)
    rookie = {"player id": "new", "name": "New Back", "position": "RB", "side": 0}
    listed = pd.concat(
        [listed, pd.DataFrame([rookie | {"play_chance": 1.0, "starter": False}])], ignore_index=True
    )

    built = build_inputs(league, LAST, listed)

    index = built.players.index("New Back")
    assert built.carry_share[index] == pytest.approx(
        league.rates["share"]["designed carries"]["RB"]
    )
    assert built.rush_scale[index] == built.catch_odds[index] == 1.0


def test_the_home_team_plays_at_the_home_edge_and_the_away_team_at_its_negative(inputs):
    assert inputs.strength.tolist() == [-HOME_EDGE, HOME_EDGE]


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


def test_a_fitted_share_keeps_the_unlisted_part_and_ranks_the_positions(history, rates):
    share = rates["share"]["targets"]

    assert share["other"] == baselines(history)["share"]["targets"]["other"]
    assert share["WR"] > share["TE"] > share["RB"] > share["QB"]
