"""Basketball's history, the pulls fitted on it and one game's inputs, on a made-up league."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus.simulation import rates as shared
from sportstradamus.simulation.basketball import priors
from sportstradamus.simulation.basketball.history import (
    PLAYER_RATES,
    RECENT_GAMES,
    ROLE_PRIOR,
    TEAM_RATES,
    TIERS,
    baselines,
    expected_of_players,
    expected_of_teams,
    games_of,
    listed_roster,
    load_history,
    past_roster,
    pull,
    roles,
    tiers,
)
from sportstradamus.simulation.basketball.inputs import (
    COUNTS,
    OTHER_SECONDS,
    League,
    build_inputs,
)
from sportstradamus.simulation.basketball.plays import ON_COURT, RULES
from sportstradamus.simulation.basketball.tables import compile_tables
from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import PRIOR_RANGE
from sportstradamus.simulation.sampling import scale_odds
from tests.golden.basketball_world import (
    LISTED_MINUTES,
    POSITIONS,
    SEASON_GAMES,
    UNLISTED_SLOT,
    fitted_tables,
    game_date,
    game_id,
    player_id,
    player_name,
    season,
)

BOX, LOG = season()
HISTORY = load_history(BOX, LOG)
GAMES = sum(SEASON_GAMES)
REGULATION = RULES["NBA"].regulation_seconds
LAST = Game("NBA", game_id(GAMES - 1), game_date(GAMES - 1), 2026, "AWY", "HOM")
STAR = player_id("HOM", 0)
# Sums that forget nothing and lean on no prior: a rate read off them is the player's own.
OWN = {
    "half_life": dict.fromkeys(("usage", "seconds", "skill", "team"), 1e9),
    "prior": dict.fromkeys((*PLAYER_RATES, *TEAM_RATES, "seconds"), 1e-9),
    "stale": {"new_season": 0.0, "new_team": 0.0},
    "home_edge": 0.02,
}
PLAY_SHARE = {
    "listed": {"Day-To-Day": 0.5},
    "unlisted": [0.9, 0.5],
    "last_game": [0.8] * TIERS,
    "promoted": {"unlisted": [0.95, 0.6], "last_game": [0.9] * TIERS},
}


def league(history=HISTORY, **rates) -> League:
    return League(
        history=history,
        tables=compile_tables(fitted_tables()),
        rates=baselines(history) | OWN | rates,
    )


def test_a_teams_row_sums_everyone_in_the_box_and_a_player_has_one_only_in_the_gamelog():
    first = BOX[BOX["game_id"] == game_id(0)]
    home, away = first[first["team"] == "HOM"], first[first["team"] == "AWY"]
    team = HISTORY.teams.set_index(["game_id", "team"]).loc[(game_id(0), "HOM")]

    assert team["PTS"] == home["PTS"].sum()
    assert team["plays"] == (home["FGA"] + home["TOV"] + home["trips"]).sum()
    assert team["twos made"] == (home["FGM"] - home["FG3M"]).sum()
    assert team["PTS allowed"] == away["PTS"].sum()
    assert team["plays allowed"] == (away["FGA"] + away["TOV"] + away["trips"]).sum()
    assert team["game plays"] == team["plays"] + team["plays allowed"]
    assert team["paced seconds"] == pytest.approx(REGULATION)
    assert team["opponent"] == "AWY" and team["home"]
    # The man the gamelog never lists counts in his team's row and has none of his own.
    assert home.loc[home["player"] == player_id("HOM", UNLISTED_SLOT), "seconds"].sum() > 0
    assert len(HISTORY.players) == GAMES * 2 * len(LISTED_MINUTES)
    assert player_id("HOM", UNLISTED_SLOT) not in set(HISTORY.players["player id"])
    assert HISTORY.names[STAR] == player_name("HOM", 0)
    assert HISTORY.positions[STAR] == POSITIONS[0]
    assert HISTORY.players["game_date"].is_monotonic_increasing
    assert (
        HISTORY.teams["season"].tolist()
        == [2025] * 2 * SEASON_GAMES[0] + [2026] * 2 * SEASON_GAMES[1]
    )


def test_what_happened_while_a_player_was_on_the_court_is_his_share_of_his_teams_game():
    first = BOX[BOX["game_id"] == game_id(0)]
    home, away = first[first["team"] == "HOM"], first[first["team"] == "AWY"]
    star = HISTORY.players.set_index(["game_id", "player id"]).loc[(game_id(0), STAR)]
    his = home[home["player"] == STAR]
    share = LISTED_MINUTES[0] * 60 / REGULATION

    assert star["seconds"] == pytest.approx(LISTED_MINUTES[0] * 60)
    assert star["regulation seconds"] == pytest.approx(LISTED_MINUTES[0] * 60)
    assert star["early seconds"] == pytest.approx(LISTED_MINUTES[0] * 60)
    assert star["tier"] == TIERS - 1
    assert star["plays"] == (his["FGA"] + his["TOV"] + his["trips"]).sum()
    assert star["court plays"] == pytest.approx(
        share * (home["FGA"] + home["TOV"] + home["trips"]).sum()
    )
    # An assist is of a teammate's make, and every make of his own fell while he was on.
    assert star["court makes"] == pytest.approx(share * home["FGM"].sum() - his["FGM"].sum())
    assert star["court own boards"] == pytest.approx(
        share * (home["OREB"].sum() + away["DREB"].sum())
    )
    assert star["court their boards"] == pytest.approx(
        share * (away["OREB"].sum() + home["DREB"].sum())
    )
    assert star["court turnovers"] == pytest.approx(share * away["TOV"].sum())
    assert star["court misses"] == pytest.approx(share * (away["FGA"] - away["FGM"]).sum())
    assert star["court their plays"] == pytest.approx(
        share * (away["FGA"] + away["TOV"] + away["trips"]).sum()
    )
    assert star["court technical throws"] == pytest.approx(share * home["technical throws"].sum())


def test_an_overtime_game_is_scaled_to_regulation_and_its_early_seconds_left_alone():
    first = BOX[BOX["game_id"] == game_id(0)]
    # Five more minutes, played by each team's first five.
    extra = first[(first["period"] == 1) & first["player"].mod(100).lt(ON_COURT)].assign(
        period=5, seconds=300.0
    )
    history = load_history(pd.concat([BOX, extra], ignore_index=True), LOG)

    players = history.players.set_index(["game_id", "player id"])
    star, sixth = players.loc[(game_id(0), STAR)], players.loc[(game_id(0), player_id("HOM", 5))]
    assert star["seconds"] == pytest.approx(41 * 60)
    assert star["regulation seconds"] == pytest.approx(41 / 53 * REGULATION)
    assert sixth["regulation seconds"] == pytest.approx(LISTED_MINUTES[5] / 53 * REGULATION)
    assert star["early seconds"] == pytest.approx(LISTED_MINUTES[0] * 60)
    team = history.teams.set_index(["game_id", "team"]).loc[(game_id(0), "HOM")]
    assert team["paced seconds"] == pytest.approx(53 * 60)
    # The league's usual court time is of a regulation game too.
    assert baselines(history)["seconds"] == pytest.approx(
        history.players["regulation seconds"].mean()
    )
    assert history.players["seconds"].mean() > history.players["regulation seconds"].mean() + 1


def test_a_player_on_only_in_the_last_period_has_no_early_seconds():
    sixth = player_id("HOM", 5)
    early = (BOX["game_id"] == game_id(0)) & (BOX["player"] == sixth) & (BOX["period"] < 4)

    players = load_history(BOX[~early], LOG).players.set_index(["game_id", "player id"])

    assert players.loc[(game_id(0), sixth), "early seconds"] == 0.0


def test_a_players_name_and_position_are_his_latest_in_the_gamelog():
    latest = LOG.index[LOG["PLAYER_ID"] == STAR][-1]
    moved = LOG.copy()
    moved.loc[latest, ["POS", "PLAYER_NAME"]] = [POSITIONS[1], "Renamed Star"]

    history = load_history(BOX, moved)

    assert POSITIONS[1] != POSITIONS[0]
    assert history.positions[STAR] == POSITIONS[1] and history.names[STAR] == "Renamed Star"


def test_the_history_is_in_the_order_its_games_were_played_whatever_their_ids():
    renamed = {game_id(0): "zzz"}
    box = BOX.assign(game_id=BOX["game_id"].replace(renamed))
    log = LOG.assign(GAME_ID=LOG["GAME_ID"].replace(renamed))

    history = load_history(box, log)

    for frame in (history.players, history.teams):
        assert frame["game_id"].iloc[0] == "zzz" and frame["game_date"].is_monotonic_increasing


def test_a_night_cut_short_in_the_last_period_still_reads_whole_before_it():
    box = BOX.copy()
    sat = (box["game_id"] == game_id(0)) & (box["player"] == STAR) & (box["period"] == 4)
    box.loc[sat, "seconds"] = 0.0

    star = (
        load_history(box, LOG).players.set_index(["game_id", "player id"]).loc[(game_id(0), STAR)]
    )

    assert star["seconds"] == pytest.approx(LISTED_MINUTES[0] * 45)
    assert star["early seconds"] == pytest.approx(LISTED_MINUTES[0] * 60)


def test_a_game_on_neutral_ground_takes_its_later_code_as_the_home_team():
    neutral = LOG["GAME_ID"] == game_id(3)

    teams = load_history(BOX, LOG.assign(HOME=LOG["HOME"] & ~neutral)).teams

    third = teams[teams["game_id"] == game_id(3)].set_index("team")["home"]
    assert third.to_dict() == {"AWY": False, "HOM": True}
    assert teams.groupby("game_id")["home"].sum().eq(1).all()
    # A game with a home team keeps it, whatever its code.
    swapped = load_history(BOX, LOG.assign(HOME=LOG["HOME"] ^ neutral)).teams
    assert swapped[swapped["game_id"] == game_id(3)].set_index("team")["home"].to_dict() == {
        "AWY": True,
        "HOM": False,
    }


def test_a_reserve_who_outscores_his_share_of_the_team_has_no_teammates_makes_against_him():
    box = BOX.copy()
    deep = player_id("HOM", 8)
    hot = (box["game_id"] == game_id(0)) & (box["player"] == deep) & (box["period"] == 1)
    box.loc[hot, ["FGM", "FGA"]] = 30

    players = load_history(box, LOG).players.set_index(["game_id", "player id"])

    assert players.at[(game_id(0), deep), "court makes"] == 0.0
    assert players.at[(game_id(0), STAR), "court makes"] > 0


def test_a_tier_begins_at_its_minute():
    minutes = np.array([0, 4.99, 5, 11.99, 12, 20, 28, 33.99, 34, 48])
    assert tiers(minutes * 60).tolist() == [0, 0, 1, 1, 2, 3, 4, 4, 5, 5]


def test_the_games_are_listed_once_each_away_team_first():
    games = games_of(HISTORY.teams)

    assert len(games) == GAMES
    assert games[-1] == LAST
    assert games[0].season == 2025 and games[0].date == game_date(0)


def test_the_leagues_rates_are_by_role_each_pulled_toward_its_positions():
    rate = baselines(HISTORY)["rate"]
    players, teams = HISTORY.players, HISTORY.teams
    centers = players[players["position"] == "C"]
    # The starting center plays 30 minutes, the fourth tier; no center plays under five.
    starting = centers[centers["tier"] == 4]
    whole = centers["plays"].sum() / centers["court plays"].sum()

    assert set(rate) == {*PLAYER_RATES, *TEAM_RATES}
    assert set(rate["usage"]) == {
        f"{position} {tier}" for position in (*POSITIONS, "other") for tier in range(TIERS)
    }
    assert 0 < len(starting) < len(centers)
    assert rate["usage"]["C 4"] == pytest.approx(
        (starting["plays"].sum() + ROLE_PRIOR * whole)
        / (starting["court plays"].sum() + ROLE_PRIOR)
    )
    assert rate["usage"]["C 4"] != pytest.approx(whole, rel=1e-3)
    assert rate["usage"]["C 0"] == pytest.approx(whole)
    # A player of no known position is read beside everyone of his tier.
    top, everyone = players[players["tier"] == TIERS - 1], players
    assert rate["make_three"][f"other {TIERS - 1}"] == pytest.approx(
        (top["FG3M"].sum() + ROLE_PRIOR * everyone["FG3M"].sum() / everyone["FG3A"].sum())
        / (top["FG3A"].sum() + ROLE_PRIOR)
    )
    assert rate["pace"] == pytest.approx(teams["game plays"].sum() / teams["paced seconds"].sum())
    assert rate["threes_made_allowed"] == pytest.approx(
        teams["FG3M allowed"].sum() / teams["FG3A allowed"].sum()
    )
    assert baselines(HISTORY)["seconds"] == pytest.approx(players["regulation seconds"].mean())


def test_a_night_counts_at_the_role_of_its_players_other_games_of_the_season():
    players = HISTORY.players
    centers = players["position"] == "C"
    whole = players.loc[centers, "plays"].sum() / players.loc[centers, "court plays"].sum()

    def cell(nights: pd.Series) -> float:
        rows = players[nights]
        return (rows["plays"].sum() + ROLE_PRIOR * whole) / (rows["court plays"].sum() + ROLE_PRIOR)

    # One night of a starting center's cut to fifteen minutes, as a cold one is: it stays a
    # starter's night, and his other nights a starter's.
    starter = (
        players["player id"] == players.loc[centers & (players["tier"] == 4), "player id"].iloc[0]
    )
    cut = players.copy()
    cut.loc[starter.idxmax(), "regulation seconds"] = 900.0
    assert baselines(replace(HISTORY, players=cut))["rate"] == baselines(HISTORY)["rate"]

    # A season of ten-minute nights is a reserve's, whatever his next season holds.
    early = starter & (players["season"] == 2025)
    moved = players.copy()
    moved.loc[early, "regulation seconds"] = 600.0
    rate = baselines(replace(HISTORY, players=moved))["rate"]["usage"]
    assert rate["C 1"] == pytest.approx(cell(early | (centers & (players["tier"] == 1))))
    assert rate["C 4"] == pytest.approx(cell(centers & (players["tier"] == 4) & ~early))

    # His only game of a season says nothing of a player's role: it counts at the league's
    # usual court time.
    lone = players[starter].iloc[[0]].assign(**{"player id": 999, "regulation seconds": 60.0})
    held = pd.concat([players, lone], ignore_index=True)
    usual = tiers(pd.Series([held["regulation seconds"].mean()]))[0]
    rate = baselines(replace(HISTORY, players=held))["rate"]["usage"]
    centers = held[held["position"] == "C"]
    assert rate["C 0"] == pytest.approx(centers["plays"].sum() / centers["court plays"].sum())
    assert rate[f"C {usual}"] != pytest.approx(baselines(HISTORY)["rate"]["usage"][f"C {usual}"])


def test_a_past_roster_names_who_appeared():
    listed = past_roster(HISTORY, LAST)

    assert len(listed) == 2 * len(LISTED_MINUTES) and (listed["play_chance"] == 1).all()
    star = listed.set_index("player id").loc[STAR]
    assert star["name"] == player_name("HOM", 0) and star["position"] == POSITIONS[0]
    assert star["side"] == 1


def test_a_listed_roster_has_anyone_named_on_the_team_stand_ahead_whatever_his_position():
    report = pd.DataFrame({"team": ["HOM"], "player id": [STAR], "status": ["Day-To-Day"]})

    listed = listed_roster(HISTORY, LAST, report, PLAY_SHARE).set_index("player id")

    center, away = listed.loc[player_id("HOM", 4)], listed.loc[player_id("AWY", 4)]
    assert listed.at[STAR, "play_chance"] == 0.5
    assert center["position"] == "C" and listed.at[STAR, "position"] == "B"
    assert center["ahead"] == (STAR,) and center["promoted_chance"] == 0.9
    assert center["play_chance"] == 0.8
    assert away["ahead"] == () and center["name"] == player_name("HOM", 4)


def test_a_players_spot_numbers_his_position_and_each_other_slot_stands_alone():
    inputs = build_inputs(league(), LAST, past_roster(HISTORY, LAST))

    spot = dict(zip(inputs.players, inputs.spot, strict=True))
    guard = spot[player_name("HOM", 0)]
    assert POSITIONS[0] == POSITIONS[5] != POSITIONS[1]
    assert guard == spot[player_name("HOM", 5)] == spot[player_name("AWY", 0)]
    assert guard != spot[player_name("HOM", 1)]
    listed = {spot[name] for name in inputs.players if not name.endswith(" other")}
    assert spot["HOM other"] not in listed and spot["AWY other"] not in listed


def test_inputs_list_the_away_team_first_and_each_teams_other_slot_last():
    inputs = build_inputs(league(), LAST, past_roster(HISTORY, LAST))

    size = len(LISTED_MINUTES) + 1
    assert inputs.league == "NBA" and inputs.rules is RULES["NBA"]
    assert inputs.teams == ("AWY", "HOM")
    assert inputs.team.tolist() == [0] * size + [1] * size
    assert inputs.other.tolist() == [size - 1, 2 * size - 1]
    assert inputs.players[size - 1] == "AWY other" and inputs.players[-1] == "HOM other"
    assert inputs.players[size] == player_name("HOM", 0)
    assert inputs.seconds[inputs.other].tolist() == [OTHER_SECONDS] * 2
    assert inputs.tier[inputs.other].tolist() == [0, 0]
    assert inputs.play_chance[inputs.other].tolist() == [1.0, 1.0]
    assert inputs.promoted_chance[inputs.other].tolist() == [1.0, 1.0]
    assert not inputs.ahead.any()
    assert inputs.strength.tolist() == [-0.02, 0.02]
    # A slot nobody has seen plays at the league's rates for a player of no position and
    # the league's usual court time.
    rates = league().rates
    unseen = f"other {tiers(np.array([rates['seconds']]))[0]}"
    assert inputs.usage[-1] == pytest.approx(rates["rate"]["usage"][unseen])
    assert inputs.make[-1].tolist() == pytest.approx(
        [rates["rate"]["make_two"][unseen], rates["rate"]["make_three"][unseen]]
    )


def test_a_players_rates_are_his_own_before_the_game_where_no_prior_pulls_them():
    inputs = build_inputs(league(), LAST, past_roster(HISTORY, LAST))

    star = inputs.players.index(player_name("HOM", 0))
    before = HISTORY.players[
        (HISTORY.players["player id"] == STAR) & (HISTORY.players["game_date"] < LAST.date)
    ].sum(numeric_only=True)
    own = {
        "usage": before["plays"] / before["court plays"],
        "turnover": before["TOV"] / before["plays"],
        "trip": before["trips"] / before["plays"],
        "three": before["FG3A"] / before["FGA"],
        "free_throw": before["FTM"] / before["FTA"],
        "assist": before["AST"] / before["court makes"],
        "offensive_board": before["OREB"] / before["court own boards"],
        "defensive_board": before["DREB"] / before["court their boards"],
        "steal": before["STL"] / before["court turnovers"],
        "block": before["BLK"] / before["court misses"],
        "foul": before["PF"] / before["court their plays"],
        "technical": before["technical throws"] / before["court technical throws"],
    }
    assert own["technical"] > 0
    for name, rate in own.items():
        assert getattr(inputs, name)[star] == pytest.approx(rate, rel=1e-4), name
    assert inputs.make[star].tolist() == pytest.approx(
        [before["twos made"] / before["twos"], before["FG3M"] / before["FG3A"]], rel=1e-4
    )
    # His made twos are fouled at his own rate, held as odds beside the league's.
    fouled, of_league = before["fouled twos"] / before["twos made"], inputs.tables.and_one[0]
    assert inputs.and_one[star] == pytest.approx(
        fouled / (1 - fouled) / (of_league / (1 - of_league)), rel=1e-4
    )
    assert inputs.seconds[star] == pytest.approx(LISTED_MINUTES[0] * 60, rel=1e-4)
    assert inputs.tier[star] == TIERS - 1
    # He ends half again the plays of the other team's first man.
    assert inputs.usage[star] > 1.25 * inputs.usage[0]


def test_a_prior_pulls_a_rate_toward_the_leagues_for_his_role():
    held = league()
    pulled = league(prior=OWN["prior"] | {"usage": 1e9, "make_two": 1e9, "seconds": 1e9})

    inputs = build_inputs(pulled, LAST, past_roster(HISTORY, LAST))

    star = inputs.players.index(player_name("HOM", 0))
    rate = held.rates["rate"]
    # His role is his position at the court time his own games show, whatever his usual
    # seconds are pulled to.
    role = f"{POSITIONS[0]} {TIERS - 1}"
    assert inputs.usage[star] == pytest.approx(rate["usage"][role], rel=1e-4)
    assert inputs.make[star, 0] == pytest.approx(rate["make_two"][role], rel=1e-4)
    assert inputs.seconds[star] == pytest.approx(held.rates["seconds"], rel=1e-4)
    own = build_inputs(held, LAST, past_roster(HISTORY, LAST))
    assert inputs.turnover[star] == own.turnover[star]


def test_a_role_is_a_position_at_the_court_time_the_sums_hold():
    position = pd.Series(["C", "other", "W"], index=[7, 8, 9])
    sums = pd.DataFrame(
        {"regulation seconds": [3 * 30 * 60.0, 2 * 4 * 60.0, 0.0], "games": [3.0, 2.0, 0.0]},
        index=[7, 8, 9],
    )

    role = roles(position, sums, {"seconds": 22 * 60.0})

    # Thirty minutes a game, four, and nobody's yet: the league's usual twenty-two.
    assert role.to_dict() == {7: "C 4", 8: "other 0", 9: "W 3"}


def test_usage_is_read_at_the_role_of_late_and_a_skill_at_the_role_of_the_long_run():
    # The star's last three games before this one were nine minutes each.
    cut = BOX["game_id"].isin([game_id(number) for number in range(GAMES - 4, GAMES - 1)])
    box = BOX.assign(seconds=BOX["seconds"].where(~(cut & (BOX["player"] == STAR)), 135.0))
    history = load_history(box, LOG)
    lives = OWN["half_life"] | {"usage": 1.5}
    pulled = league(history, half_life=lives, prior=OWN["prior"] | {"usage": 1e9, "make_two": 1e9})
    # No night of the store is a fifteen-minute player's, so that role's rate is set apart.
    rate = pulled.rates["rate"]
    rate["usage"][f"{POSITIONS[0]} 2"] = 0.5 * rate["usage"][f"{POSITIONS[0]} 4"]

    inputs = build_inputs(pulled, LAST, past_roster(history, LAST))

    # Remembered a game and a half, his court time reads some fifteen minutes; over every
    # game, some thirty. Usage's role is by its own sums, whatever court time's clock reads.
    star = inputs.players.index(player_name("HOM", 0))
    assert inputs.tier[star] == 4
    assert inputs.usage[star] == pytest.approx(rate["usage"][f"{POSITIONS[0]} 2"], rel=1e-4)
    assert inputs.make[star, 0] == pytest.approx(rate["make_two"][f"{POSITIONS[0]} 4"], rel=1e-4)


def test_a_new_season_ages_a_players_usage_and_court_time_and_none_of_his_skill():
    # Last season the star sat half his minutes; this season he plays them all.
    box = BOX.copy()
    last_season = box["game_id"].isin([game_id(number) for number in range(SEASON_GAMES[0])])
    box.loc[last_season & (box["player"] == STAR), "seconds"] /= 2
    history = load_history(box, LOG)
    lives = OWN["half_life"] | {"usage": 3.0, "seconds": 3.0}
    roster = past_roster(history, LAST)

    fresh, stale = (
        build_inputs(
            league(history, half_life=lives, stale={"new_season": games, "new_team": 0.0}),
            LAST,
            roster,
        )
        for games in (0.0, 50.0)
    )

    star = fresh.players.index(player_name("HOM", 0))
    assert stale.seconds[star] == pytest.approx(LISTED_MINUTES[0] * 60, rel=1e-3)
    assert fresh.seconds[star] < stale.seconds[star] - 20
    assert stale.usage[star] != fresh.usage[star]
    assert stale.turnover[star] == fresh.turnover[star]
    assert np.array_equal(stale.make, fresh.make)


def test_a_skill_is_remembered_by_its_own_half_life_and_not_by_usages():
    roster = past_roster(HISTORY, LAST)
    lives = OWN["half_life"] | {"skill": 1.5}

    own = build_inputs(league(), LAST, roster)
    recent = build_inputs(league(half_life=lives), LAST, roster)

    assert np.allclose(recent.usage, own.usage) and np.allclose(recent.seconds, own.seconds)
    assert not np.allclose(recent.make, own.make)
    assert not np.allclose(recent.free_throw, own.free_throw)


def test_court_time_is_remembered_by_its_own_half_life_and_not_by_usages():
    # The star's last three games before this one were nine minutes each.
    cut = BOX["game_id"].isin([game_id(number) for number in range(GAMES - 4, GAMES - 1)])
    box = BOX.assign(seconds=BOX["seconds"].where(~(cut & (BOX["player"] == STAR)), 135.0))
    history = load_history(box, LOG)
    roster = past_roster(history, LAST)

    own = build_inputs(league(history), LAST, roster)
    recent, by_usage = (
        build_inputs(league(history, half_life=OWN["half_life"] | {family: 1.5}), LAST, roster)
        for family in ("seconds", "usage")
    )

    star = own.players.index(player_name("HOM", 0))
    assert recent.seconds[star] < own.seconds[star] - 600
    assert np.allclose(recent.usage, own.usage) and np.array_equal(recent.make, own.make)
    # Usage's half-life moves his usage and none of his court time.
    assert np.allclose(by_usage.seconds, own.seconds)
    assert by_usage.usage[star] != pytest.approx(own.usage[star], rel=1e-3)


def test_a_player_who_stayed_with_his_team_is_aged_by_no_change_of_one():
    roster = past_roster(HISTORY, LAST)
    pulled = {
        "half_life": OWN["half_life"] | {"usage": 6.0},
        "prior": OWN["prior"] | {"usage": 20.0},
    }

    stayed, moved = (
        build_inputs(league(**pulled, stale={"new_season": 0.0, "new_team": games}), LAST, roster)
        for games in (0.0, 20.0)
    )

    # Nobody of either team changed it, so what a change is worth moves nobody's usage.
    assert np.allclose(stayed.usage, moved.usage, rtol=1e-9)
    assert not np.allclose(stayed.usage, build_inputs(league(), LAST, roster).usage)


def test_a_team_with_no_game_before_this_one_plays_as_the_league_does():
    first = Game("NBA", game_id(0), game_date(0), 2025, "AWY", "HOM")

    inputs = build_inputs(league(), first, past_roster(HISTORY, first))

    assert inputs.pace.tolist() == [1.0, 1.0]
    assert inputs.turnovers_forced.tolist() == inputs.trips_allowed.tolist() == [1.0, 1.0]
    assert inputs.makes_allowed.tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_a_game_reads_nothing_of_its_own_day_or_later():
    game = Game("NBA", game_id(12), game_date(12), 2026, "AWY", "HOM")
    roster = past_roster(HISTORY, game)
    earlier = replace(
        HISTORY,
        players=HISTORY.players[HISTORY.players["game_date"] < game.date],
        teams=HISTORY.teams[HISTORY.teams["game_date"] < game.date],
    )

    whole, cut = (
        build_inputs(league(history, **baselines(HISTORY)), game, roster)
        for history in (HISTORY, earlier)
    )

    for name in ("usage", "make", "seconds", "foul", "pace", "turnovers_forced", "makes_allowed"):
        assert np.array_equal(getattr(whole, name), getattr(cut, name)), name
    later = build_inputs(league(), LAST, past_roster(HISTORY, LAST))
    assert not np.array_equal(whole.usage, later.usage)


def test_a_player_new_to_the_league_plays_at_its_rates_for_his_position_and_its_usual_time():
    rookie = pd.DataFrame(
        {
            "player id": [999],
            "name": ["AWY rookie"],
            "position": ["C"],
            "side": [0],
            "play_chance": [1.0],
            "promoted_chance": [1.0],
            "ahead": [()],
        }
    )
    roster = pd.concat([past_roster(HISTORY, LAST), rookie], ignore_index=True)
    held = league(prior=dict.fromkeys(OWN["prior"], 5.0))

    inputs = build_inputs(held, LAST, roster)

    new = inputs.players.index("AWY rookie")
    rate = held.rates["rate"]
    assert inputs.team[new] == 0 and new < inputs.other[0]
    role = f"C {tiers(np.array([held.rates['seconds']]))[0]}"
    assert inputs.usage[new] == pytest.approx(rate["usage"][role])
    assert inputs.make[new].tolist() == pytest.approx(
        [rate["make_two"][role], rate["make_three"][role]]
    )
    assert inputs.seconds[new] == pytest.approx(held.rates["seconds"])
    assert inputs.tier[new] == tiers(np.array([held.rates["seconds"]]))[0]


def test_a_team_is_read_beside_the_league_its_pace_as_the_seconds_a_play_takes():
    held = league()
    slow = league(rate=held.rates["rate"] | {"pace": held.rates["rate"]["pace"] / 2})

    inputs = build_inputs(slow, LAST, past_roster(HISTORY, LAST))

    before = HISTORY.teams[HISTORY.teams["game_date"] < LAST.date]
    away = before[before["team"] == "AWY"].sum(numeric_only=True)
    rate = held.rates["rate"]
    # Twice the league's plays a second is half its seconds a play.
    plays_a_second = away["game plays"] / away["paced seconds"]
    assert inputs.pace.tolist() == pytest.approx([rate["pace"] / 2 / plays_a_second] * 2, rel=1e-4)
    assert inputs.pace[0] == pytest.approx(0.5, rel=0.01)
    assert inputs.turnovers_forced[0] == pytest.approx(
        away["TOV allowed"] / away["plays allowed"] / rate["turnovers_forced"], rel=1e-4
    )
    assert inputs.trips_allowed[0] == pytest.approx(
        away["trips allowed"] / away["plays allowed"] / rate["trips_allowed"], rel=1e-4
    )

    def odds(chance: float) -> float:
        return chance / (1 - chance)

    assert inputs.threes_allowed[0] == pytest.approx(
        odds(away["FG3A allowed"] / away["FGA allowed"]) / odds(rate["threes_allowed"]), rel=1e-4
    )
    assert inputs.makes_allowed[0].tolist() == pytest.approx(
        [
            odds(away["twos made allowed"] / away["twos allowed"])
            / odds(rate["twos_made_allowed"]),
            odds(away["FG3M allowed"] / away["FG3A allowed"]) / odds(rate["threes_made_allowed"]),
        ],
        rel=1e-4,
    )
    assert inputs.turnovers_forced[0] != pytest.approx(inputs.turnovers_forced[1], rel=1e-3)


# Every night's court share sits this far under the usual one in log odds, whatever the lift.
NIGHT_OFFSET = -0.3


def court_nights(
    stretch: dict[int, float], noise: float, seed: int = 0, cover: dict[int, float] | None = None
) -> tuple:
    """Nights of teams one man short, each player moved by his tier's stretch of the lift.

    Three players in ten cover for a teammate who sits, and move by their tier's ``cover``
    as well where one is given.

    Returns:
        ``priors.court_time``'s ``usual`` and ``played``.
    """
    rng, covering = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    usual_minutes = np.array([36.0, 34, 32, 30, 26, 24, 20, 16, 10, 8, 4])
    usual, played = [], []
    for night in range(400):
        sat = night % len(usual_minutes)
        here = np.delete(usual_minutes, sat) * 60
        level = logit(here / REGULATION)
        lift = 0.0
        for _ in range(50):
            share = expit(level + lift)
            lift += (ON_COURT - share.sum()) / (share * (1 - share)).sum()
        by_tier = np.array([stretch[tier] for tier in tiers(here)])
        moved = level + NIGHT_OFFSET + by_tier * lift + rng.normal(0, noise, len(here))
        covers = covering.random(len(here)) < 0.3
        if cover is not None:
            moved += covers * np.array([cover[tier] for tier in tiers(here)])
        usual.append(here)
        played.append(
            pd.DataFrame(
                {
                    "game_id": f"g{night}",
                    "team": "HOM",
                    "early seconds": expit(moved) * REGULATION,
                    "covers": covers,
                }
            )
        )
    played = pd.concat(played, ignore_index=True)
    return pd.Series(np.concatenate(usual), played.index), played


def test_court_time_reads_each_tiers_stretch_of_a_short_teams_lift_and_its_spread():
    planted = {0: 2.0, 1: 1.6, 2: 1.2, 3: 1.0, 4: 0.6, 5: 0.3}

    fitted = priors.court_time(*court_nights(planted, noise=0.2), REGULATION)

    assert fitted["minutes_stretch"] == pytest.approx(list(planted.values()), abs=0.25)
    assert fitted["minutes_spread"] == pytest.approx([0.2] * TIERS, rel=0.25)
    quiet = priors.court_time(*court_nights(planted, noise=0.0), REGULATION)
    assert quiet["minutes_stretch"] == pytest.approx(list(planted.values()), abs=1e-6)
    assert quiet["minutes_spread"] == pytest.approx([0.0] * TIERS, abs=1e-6)


def test_court_time_floors_a_stretch_at_none_and_reads_an_empty_tier_as_the_whole():
    usual, played = court_nights({0: 2.0, 1: 1.6, 2: 1.2, 3: 1.0, 4: 0.6, 5: -0.5}, noise=0.1)
    kept = tiers(usual) != 2

    fitted = priors.court_time(usual[kept], played[kept], REGULATION)

    assert fitted["minutes_stretch"][5] == 0.0
    assert fitted["minutes_stretch"][2] == 1.0
    assert (
        min(fitted["minutes_spread"])
        <= fitted["minutes_spread"][2]
        <= max(fitted["minutes_spread"])
    )
    assert fitted["minutes_spread"][2] > 0


def test_court_time_reads_each_tiers_cover_beside_its_stretch():
    stretch = {0: 2.0, 1: 1.6, 2: 1.2, 3: 1.0, 4: 0.6, 5: 0.3}
    cover = {0: 0.5, 1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1, 5: 0.0}

    quiet = priors.court_time(*court_nights(stretch, noise=0.0, cover=cover), REGULATION)

    assert quiet["minutes_cover"] == pytest.approx(list(cover.values()), abs=1e-6)
    assert quiet["minutes_stretch"] == pytest.approx(list(stretch.values()), abs=1e-6)
    assert quiet["minutes_spread"] == pytest.approx([0.0] * TIERS, abs=1e-6)
    noisy = priors.court_time(*court_nights(stretch, noise=0.2, cover=cover), REGULATION)
    assert noisy["minutes_cover"] == pytest.approx(list(cover.values()), abs=0.1)


def test_court_time_floors_a_cover_at_none_and_reads_none_where_nobody_covered():
    stretch = {0: 2.0, 1: 1.6, 2: 1.2, 3: 1.0, 4: 0.6, 5: 0.3}
    cover = {0: 0.5, 1: 0.4, 2: 0.3, 3: 0.2, 4: -0.4, 5: 0.0}
    usual, played = court_nights(stretch, noise=0.1, cover=cover)
    played.loc[tiers(usual) == 1, "covers"] = False
    kept = tiers(usual) != 2

    fitted = priors.court_time(usual[kept], played[kept], REGULATION)

    assert fitted["minutes_cover"][4] == 0.0
    assert fitted["minutes_cover"][2] == 0.0
    assert fitted["minutes_cover"][1] == 0.0
    assert fitted["minutes_cover"][3] == pytest.approx(cover[3], abs=0.1)


def test_a_player_covers_where_a_top_five_teammate_of_his_position_sat_the_game():
    # Five starters, then a reserve guard, a reserve wing and a reserve center.
    spots = dict(enumerate("BWFPCBWC", start=1))
    seconds = dict(enumerate([2000, 1900, 1800, 1700, 1600, 900, 800, 700], start=1))
    rows = []
    for game in range(11):
        # The guard sits the second game and the reserve wing the third; the starting
        # center plays the first game alone.
        out = {1: {1}, 2: {7}}.get(game, set()) | ({5} if game else set())
        rows += [("HOM", game, player) for player in spots if player not in out]
        rows += [("AWY", game, 10 + player) for player in spots]
    players = pd.DataFrame(rows, columns=["team", "game", "player id"])
    players["game_id"] = "g" + players["game"].astype(str).str.zfill(2)
    players["game_date"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(players["game"], "D")
    slot = players["player id"] % 10
    players["position"] = slot.map(spots)

    covers = priors.covering(players, slot.map(seconds).astype(float))

    home = players["team"] == "HOM"
    for_guard = home & (players["game"] == 1) & (players["player id"] == 6)
    # The center is of the team's listed players for its next eight games, and no longer.
    for_center = home & players["game"].between(1, RECENT_GAMES) & (players["player id"] == 8)
    assert covers.index.equals(players.index)
    assert covers[for_guard].all() and covers[for_center].all() and for_center.sum() == 8
    assert not covers[~(for_guard | for_center)].any()


def test_a_night_nobody_played_before_the_last_period_is_read_as_the_least_of_a_game():
    planted = {0: 2.0, 1: 1.6, 2: 1.2, 3: 1.0, 4: 0.6, 5: 0.3}
    usual, played = court_nights(planted, noise=0.2)
    sat = played.index[tiers(usual) == 0][0]
    played.loc[sat, "early seconds"] = 0.0

    fitted = priors.court_time(usual, played, REGULATION)

    assert fitted["minutes_stretch"] == pytest.approx(list(planted.values()), abs=0.3)
    assert np.isfinite(fitted["minutes_spread"]).all()


def test_the_usage_spread_is_one_players_lean_behind_a_nights_share_of_the_plays():
    rng = np.random.default_rng(3)
    court = pd.Series(rng.integers(20, 90, 100_000).astype(float))
    usual = pd.Series(rng.uniform(0.1, 0.3, len(court)))
    # A night's share moves by 0.2 in log odds: one player's lean and his four teammates'.
    night = scale_odds(usual, np.exp(0.2 * rng.standard_normal(len(court))))
    game = pd.DataFrame({"plays": rng.binomial(court.astype(int), night), "court plays": court})

    spread = priors.usage_spread(game, usual * court)

    assert spread == pytest.approx(0.2 / np.sqrt(1.25), rel=0.04)


def test_a_games_halves_are_its_plays_of_regulation_two_periods_each():
    box = pd.DataFrame(
        {
            "game_id": ["a"] * 6 + ["b"],
            "period": [1, 2, 3, 4, 5, 2, 1],
            "FGA": [10, 11, 12, 13, 99, 1, 7],
            "TOV": [1, 1, 1, 1, 99, 0, 0],
            "trips": [2, 0, 0, 3, 99, 0, 1],
        }
    )

    halves = priors.half_plays(box, RULES["NBA"])

    # The overtime's plays count in neither half.
    assert halves.loc["a"].to_dict() == {"first": 13 + 12 + 1, "second": 13 + 17}
    assert halves.at["b", "first"] == 8 and np.isnan(halves.at["b", "second"])


def test_the_pace_spread_is_what_a_games_plays_miss_by_beyond_what_its_halves_differ_by():
    rng = np.random.default_rng(5)
    games = 40_000
    foretold = rng.uniform(190.0, 230.0, games)
    pace = np.exp(0.05 * rng.standard_normal(games))
    halves = pd.DataFrame(
        {half: rng.poisson(foretold * pace / 2) for half in ("first", "second")},
        index=[f"g{number}" for number in range(games)],
    )
    plays = pd.DataFrame({"played": halves.sum(axis=1), "foretold": foretold})

    assert priors.pace_spread(plays, halves) == pytest.approx(0.05, rel=0.05)
    # The halves of games that are not among those read are left out.
    others = pd.DataFrame({"first": [1.0, 400.0], "second": [400.0, 1.0]}, index=["x", "y"])
    assert priors.pace_spread(plays, pd.concat([others, halves])) == pytest.approx(0.05, rel=0.05)
    # Games at the pace foretold miss by their count's noise alone.
    level = pd.DataFrame(
        {half: rng.poisson(foretold / 2) for half in ("first", "second")}, index=halves.index
    )
    even = pd.DataFrame({"played": level.sum(axis=1), "foretold": foretold})
    assert priors.pace_spread(even, level) < 0.01
    # One game says nothing of a spread.
    assert priors.pace_spread(plays.iloc[:1], halves) == 0.0


def test_usage_and_court_time_each_take_their_best_half_life_on_the_one_clock_found_for_both(
    monkeypatch,
):
    # Six players' court time halves for the last dozen games: a short memory foretells
    # it best, while their share of the plays, unmoved, is best read off a longer one.
    late = BOX["game_id"].isin([game_id(number) for number in range(GAMES - 12, GAMES)])
    cut = late & BOX["player"].isin(
        [player_id(team, slot) for team in ("HOM", "AWY") for slot in range(3)]
    )
    history = load_history(BOX.assign(seconds=BOX["seconds"].where(~cut, BOX["seconds"] / 2)), LOG)
    league_rates = baselines(history)
    since = game_date(SEASON_GAMES[0])
    every_clock = tuple(product(priors.STALE_GAMES, priors.STALE_GAMES))
    searches, clocks, sums_asked, court = [], [], [], []
    found = iter([6.0, 6.0, (10.0, 5.0)])

    def choosing(options, fits_at):
        by_option = {option: fits_at(option) for option in options}
        searches.append((options, by_option))
        return (pick := next(found)), by_option[pick]

    def clock_at(rows, entity, played, new_season, new_team):
        clocks.append((new_season, new_team))
        return shared.game_clock(rows, entity, played, new_season, new_team)

    def sums_at(rows, entity, half_life, age=None):
        sums_asked.append((entity, age is not None))
        return shared.decayed_before(rows, entity, half_life, age)

    monkeypatch.setattr(priors, "best_setting", choosing)
    monkeypatch.setattr(priors, "game_clock", clock_at)
    monkeypatch.setattr(priors, "decayed_before", sums_at)
    monkeypatch.setattr(
        priors, "court_time", lambda *args: court.append(args) or {"minutes_spread": []}
    )
    spreads = []
    monkeypatch.setattr(priors, "usage_spread", lambda *args: spreads.append(args) or 0.1)

    pulls = priors.fit_pulls(history, league_rates, since, RULES["NBA"])

    # Skill and team over the half-lives; then every clock, each with every half-life.
    assert [options for options, _ in searches] == [priors.HALF_LIVES] * 2 + [every_clock]
    assert pulls["stale"] == {"new_season": 10.0, "new_team": 5.0}
    assert sorted(clocks[: len(every_clock)]) == sorted(every_clock) and clocks[-1] == (10.0, 5.0)
    # A usage sum is aged by its clock, a skill's by the games alone.
    by_clock = [aged for entity, aged in sums_asked if entity == "player id"]
    assert by_clock.count(False) == len(priors.HALF_LIVES)
    # Then once each on the clock found: court time's sums, and usage's for its spread.
    assert sum(by_clock) == len(every_clock) * len(priors.HALF_LIVES) + 2
    skills, on_clock = searches[0][1][6.0], searches[-1][1]
    assert "usage" not in skills and all(
        set(fits) == {"usage", "seconds"} for fits in on_clock.values()
    )

    players = history.players
    rows, scored = players[["player id", "season", "team", *COUNTS]], players["game_date"] >= since
    everyone = pd.Series(True, rows.index)

    def foretold(stale: tuple[float, float], half_life: float) -> pd.DataFrame:
        clock = shared.game_clock(rows, "player id", everyone, *stale)
        return shared.decayed_before(rows, "player id", half_life, clock)[scored]

    def usual_at(before: pd.DataFrame, prior: float) -> pd.Series:
        return shared.shrunk(
            before["regulation seconds"], before["games"], league_rates["seconds"], prior
        )

    # Court time's miss is its squared distance from a night's; usage's, its pull's error.
    def seconds_missed(before: pd.DataFrame, prior: float) -> float:
        return ((players.loc[scored, "regulation seconds"] - usual_at(before, prior)) ** 2).sum()

    def usage_missed(before: pd.DataFrame, prior: float) -> float:
        role = roles(players.loc[scored, "position"], before, league_rates)
        return shared.pull_error(
            expected_of_players(before, role, league_rates),
            expected_of_players(rows[scored], role, league_rates),
            pull(PLAYER_RATES, "usage"),
            prior,
        )

    def best_on(stale: tuple[float, float], missed) -> tuple[float, float, float]:
        fits = {
            games: shared.best_prior(
                lambda prior, games=games: missed(foretold(stale, games), prior)
            )
            for games in priors.HALF_LIVES
        }
        games = min(fits, key=lambda games: fits[games][1])
        return games, *fits[games]

    # On every clock each takes the half-life it is best foretold at, whatever the other's.
    for stale in ((0.0, 0.0), (10.0, 5.0), (20.0, 20.0)):
        assert on_clock[stale]["usage"] == pytest.approx(best_on(stale, usage_missed))
        assert on_clock[stale]["seconds"] == pytest.approx(best_on(stale, seconds_missed))
    usage, seconds = on_clock[(10.0, 5.0)]["usage"], on_clock[(10.0, 5.0)]["seconds"]
    assert usage[0] != seconds[0]
    assert pulls["half_life"] == {
        "skill": 6.0,
        "team": 6.0,
        "usage": usage[0],
        "seconds": seconds[0],
    }
    assert pulls["prior"]["usage"] == usage[1] and pulls["prior"]["seconds"] == seconds[1]
    assert pulls["prior"]["turnover"] == skills["turnover"][0]
    # Court time is foretold from the date on, at its own half-life, clock and prior.
    (usual, played, _) = court[0]
    assert played["game_date"].min() == since
    assert np.allclose(usual, usual_at(foretold((10.0, 5.0), seconds[0]), seconds[1]))
    assert not np.allclose(usual, usual_at(foretold((0.0, 0.0), seconds[0]), seconds[1]))
    assert not np.allclose(usual, usual_at(foretold((10.0, 5.0), usage[0]), seconds[1]))
    # Usage's spread is read around its own half-life's forecast, on the same clock.
    ((_, told),) = spreads
    before = foretold((10.0, 5.0), usage[0])
    role = roles(players.loc[scored, "position"], before, league_rates)
    lean = shared.multiplier(
        expected_of_players(before, role, league_rates), pull(PLAYER_RATES, "usage"), usage[1]
    )
    night = expected_of_players(rows[scored], role, league_rates)
    pd.testing.assert_series_equal(told, lean * night["expected plays"])


def test_the_spreads_are_read_around_what_the_best_settings_foretold(monkeypatch):
    rates, since = baselines(HISTORY), game_date(SEASON_GAMES[0])
    usage_read, pace_read = [], []
    monkeypatch.setattr(priors, "usage_spread", lambda *args: usage_read.append(args) or 0.11)
    monkeypatch.setattr(priors, "pace_spread", lambda *args: pace_read.append(args) or 0.03)
    # A skill's half-life and a team's found apart, so each sum shows whose it was read at.
    apart = iter([priors.HALF_LIVES[:1], priors.HALF_LIVES[-1:]])
    monkeypatch.setattr(
        priors,
        "best_setting",
        lambda options, fits_at: shared.best_setting(next(apart, options), fits_at),
    )

    pulls = priors.fit_pulls(HISTORY, rates, since, RULES["NBA"])

    assert pulls["half_life"]["skill"] != pulls["half_life"]["team"]

    assert pulls["usage_sd"] == 0.11 and pulls["pace_sd"] == 0.03
    players, teams = HISTORY.players, HISTORY.teams
    rows, scored = players[["player id", "season", "team", *COUNTS]], players["game_date"] >= since
    # A player's plays as his usage's half-life, clock and prior foretold them.
    clock = shared.game_clock(
        rows, "player id", pd.Series(True, rows.index), *pulls["stale"].values()
    )
    sums = shared.decayed_before(rows, "player id", pulls["half_life"]["usage"], clock)[scored]
    role = roles(players.loc[scored, "position"], sums, rates)
    lean = shared.multiplier(
        expected_of_players(sums, role, rates), pull(PLAYER_RATES, "usage"), pulls["prior"]["usage"]
    )
    (game, foretold), expected = usage_read[0], expected_of_players(rows[scored], role, rates)
    pd.testing.assert_series_equal(foretold, lean * expected["expected plays"])
    pd.testing.assert_frame_equal(
        game[["plays", "court plays"]], expected[["plays", "court plays"]]
    )
    # A game's plays as its two teams' pace foretold them, beside its halves'.
    of_since = teams["game_date"] >= since
    before = expected_of_teams(
        shared.decayed_before(teams, "team", pulls["half_life"]["team"])[of_since], rates
    )
    pace = shared.multiplier(before, pull(TEAM_RATES, "pace"), pulls["prior"]["pace"])
    own = expected_of_teams(teams[of_since], rates).assign(pace=pace).set_index("game_id")
    (plays, halves), last = pace_read[0], own.loc[LAST.game_id]
    assert plays.index.tolist() == list(dict.fromkeys(own.index))
    assert plays.at[LAST.game_id, "played"] == last["game plays"].iloc[0]
    assert plays.at[LAST.game_id, "foretold"] == pytest.approx(
        last["pace"].prod() * last["expected game plays"].iloc[0]
    )
    pd.testing.assert_frame_equal(halves, priors.half_plays(HISTORY.periods, RULES["NBA"]))


def test_a_game_is_expected_at_the_role_the_games_before_it_show(monkeypatch):
    # The star's last three games before the last were nine minutes each: a reserve's
    # nights by their own court time, a starter's by the games behind them.
    cut = BOX["game_id"].isin([game_id(number) for number in range(GAMES - 4, GAMES - 1)])
    box = BOX.assign(seconds=BOX["seconds"].where(~(cut & (BOX["player"] == STAR)), 135.0))
    history = load_history(box, LOG)
    rates, since = baselines(history), game_date(SEASON_GAMES[0])
    rates["rate"]["turnover"][f"{POSITIONS[0]} 1"] *= 2
    errors = []
    monkeypatch.setattr(
        priors, "best_prior", lambda error: errors.append(error(3.0)) or shared.best_prior(error)
    )

    priors.fit_pulls(history, rates, since, RULES["NBA"])

    players = history.players
    rows, scored = players[["player id", "season", "team", *COUNTS]], players["game_date"] >= since
    before = shared.decayed_before(rows, "player id", priors.HALF_LIVES[0])[scored]
    role = roles(players.loc[scored, "position"], before, rates)
    # No game's sums show the role his three short nights would each be by their own time.
    short = tiers(players.loc[scored, "regulation seconds"]) == 1
    assert (short & (players.loc[scored, "player id"] == STAR)).sum() == 3
    assert not (role == f"{POSITIONS[0]} 1").any()
    missed = shared.pull_error(
        expected_of_players(before, role, rates),
        expected_of_players(rows[scored], role, rates),
        pull(PLAYER_RATES, "turnover"),
        3.0,
    )
    assert any(error == pytest.approx(missed) for error in errors)


def test_the_pulls_name_every_rate_and_foretell_only_the_games_from_the_date_given():
    rates = baselines(HISTORY)
    since = game_date(SEASON_GAMES[0])

    pulls = priors.fit_pulls(HISTORY, rates, since, RULES["NBA"])

    assert set(pulls) == {
        "half_life", "prior", "stale", "minutes_spread", "minutes_stretch", "minutes_cover",
        "usage_sd", "pace_sd",
    }  # fmt: skip
    assert pulls["usage_sd"] >= 0 and pulls["pace_sd"] >= 0
    assert set(pulls["half_life"]) == {"usage", "seconds", "skill", "team"}
    assert set(pulls["half_life"].values()) <= set(priors.HALF_LIVES)
    assert set(pulls["prior"]) == {*PLAYER_RATES, *TEAM_RATES, "seconds"}
    assert all(PRIOR_RANGE[0] <= prior <= PRIOR_RANGE[1] for prior in pulls["prior"].values())
    assert set(pulls["stale"]) == {"new_season", "new_team"}
    assert set(pulls["stale"].values()) <= set(priors.STALE_GAMES)
    assert len(pulls["minutes_spread"]) == len(pulls["minutes_stretch"]) == TIERS
    assert len(pulls["minutes_cover"]) == TIERS
    # Everyone's minutes are his own every night, so a night says all of the next one's.
    assert pulls["prior"]["seconds"] == pytest.approx(PRIOR_RANGE[0], rel=1e-3)
    # The games before the date only warm the sums: a first season of other results moves
    # the fit, while one cut off leaves nothing to warm it.
    other_box, _ = season(seed=1)
    second = BOX["game_id"].isin([game_id(number) for number in range(SEASON_GAMES[0], GAMES)])
    mixed = load_history(pd.concat([other_box[~second], BOX[second]], ignore_index=True), LOG)
    again = priors.fit_pulls(mixed, rates, since, RULES["NBA"])
    assert again["prior"] != pulls["prior"]


def test_the_settings_record_names_each_play_share_by_its_status_and_lead():
    rates = {
        "half_life": {
            "usage": min(priors.HALF_LIVES),
            "skill": 25.0,
            "team": max(priors.HALF_LIVES),
        },
        "prior": {"usage": PRIOR_RANGE[0], "seconds": 3.0},
        "stale": {"new_season": max(priors.STALE_GAMES), "new_team": 0.0},
        "home_edge": 0.02,
        "book_weight": 1.0,
        "play_share": {
            "lead_hours": [0.0, 3.0],
            "by_lead": [{"listed": {"Day-To-Day": 0.4}}, {"listed": {"Day-To-Day": 0.6}}],
        },
    }

    start, (low, high) = priors.FORM_START, priors.FORM_RANGE
    plays = {"usage_sd": 0.1, "pace_sd": 0.02, "form_sd": 0.9 * start}

    settings = priors.fitted_settings(rates, plays).set_index(["setting", "group"])

    assert settings.loc["spread", "value"].to_dict() == {"usage": 0.1, "pace": 0.02}
    assert not settings.loc["spread", "at_bound"].any()
    assert settings.loc["form_spread"].to_dict("records") == [
        {"value": 0.9 * start, "at_bound": False}
    ]
    for end in (low, high):
        ended = priors.fitted_settings(rates, plays | {"form_sd": end * start})
        assert ended.set_index("setting").at["form_spread", "at_bound"]

    assert settings.at[("play_share", "Day-To-Day, 0 h"), "value"] == 0.4
    assert settings.at[("play_share", "Day-To-Day, 3 h"), "value"] == 0.6
    assert not settings.loc["play_share", "at_bound"].any()
    assert settings.loc["half_life", "at_bound"].to_dict() == {
        "usage": True,
        "skill": False,
        "team": True,
    }
    assert settings.loc["prior", "at_bound"].to_dict() == {"usage": True, "seconds": False}
    assert settings.loc["stale", "at_bound"].to_dict() == {"new_season": True, "new_team": False}
    assert settings.at[("book_weight", ""), "at_bound"]
    assert not settings.at[("home_edge", ""), "at_bound"]
