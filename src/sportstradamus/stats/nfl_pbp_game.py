"""One game's play-by-play read as a team's or a player's stat line.

``StatsNFL.parse_pbp`` slices the season's plays to a game and hands them here with the
week's Next Gen Stats and PFR tables; these functions only compute.
"""

import numpy as np

# A play gaining more than this many yards counts as explosive.
_EXPLOSIVE_YARDS: int = 15


def _ratio(num, den):
    return num / den if den > 0 else np.nan


def _ngs_week(ngs, playerName, wk, col):
    return ngs.loc[(ngs["player_display_name"] == playerName) & (ngs["week"] == wk), col].mean()


def _pfr_week(pfr, playerName, wk, col):
    return pfr.loc[(pfr["pfr_player_name"] == playerName) & (pfr["week"] == wk), col].mean()


def team_pbp_stats(pbp, pbp_off, pbp_def, home, team, *, pfr, ngs):
    pr = pbp_off["pass"].mean()
    proe = pbp_off["pass"].mean() - pbp_off["xpass"].mean()
    proe110 = (
        pbp_off.loc[(pbp_off["down"] == 1) & (pbp_off["ydstogo"] == 10), "pass"].mean()
        - pbp_off.loc[(pbp_off["down"] == 1) & (pbp_off["ydstogo"] == 10), "xpass"].mean()
    )
    pr_against = pbp_def["pass"].mean()
    proe_against = pbp_def["pass"].mean() - pbp_def["xpass"].mean()
    off_rush_sr = (pbp_off.loc[pbp_off["rush"], "epa"] > 0).mean()
    off_pass_sr = (pbp_off.loc[pbp_off["pass"], "epa"] > 0).mean()
    off_rz_sr = (pbp_off.loc[pbp_off["redzone"], "epa"] > 0).mean()
    off_fr_sr = (pbp_off.loc[(pbp_off["pass"]) & (pbp_off["read_thrown"] == "1"), "epa"] > 0).mean()
    off_mid_sr = (
        pbp_off.loc[(pbp_off["pass"]) & (pbp_off["pass_location"] == "middle"), "epa"] > 0
    ).mean()
    def_rush_sr = (pbp_def.loc[pbp_def["rush"], "epa"] > 0).mean()
    def_pass_sr = (pbp_def.loc[pbp_def["pass"], "epa"] > 0).mean()
    def_rz_sr = (pbp_def.loc[pbp_def["redzone"], "epa"] > 0).mean()
    def_fr_sr = (pbp_def.loc[(pbp_def["pass"]) & (pbp_def["read_thrown"] == "1"), "epa"] > 0).mean()
    def_mid_sr = (
        pbp_def.loc[(pbp_def["pass"]) & (pbp_def["pass_location"] == "middle"), "epa"] > 0
    ).mean()
    off_rush_epa = pbp_off.loc[pbp_off["rush"], "epa"].mean()
    off_pass_epa = pbp_off.loc[pbp_off["pass"], "epa"].mean()
    off_rz_epa = pbp_off.loc[pbp_off["redzone"], "epa"].mean()
    off_fr_epa = pbp_off.loc[(pbp_off["pass"]) & (pbp_off["read_thrown"] == "1"), "epa"].mean()
    off_mid_epa = pbp_off.loc[
        (pbp_off["pass"]) & (pbp_off["pass_location"] == "middle"), "epa"
    ].mean()
    def_rush_epa = pbp_def.loc[pbp_def["rush"], "epa"].mean()
    def_pass_epa = pbp_def.loc[pbp_def["pass"], "epa"].mean()
    def_rz_epa = pbp_def.loc[pbp_def["redzone"], "epa"].mean()
    def_fr_epa = pbp_def.loc[(pbp_def["pass"]) & (pbp_def["read_thrown"] == "1"), "epa"].mean()
    def_mid_epa = pbp_def.loc[
        (pbp_def["pass"]) & (pbp_def["pass_location"] == "middle"), "epa"
    ].mean()
    off_rush_ypa = pbp_off.loc[pbp_off["rush"], "yards_gained"].mean()
    off_pass_ypa = pbp_off.loc[pbp_off["pass"], "yards_gained"].mean()
    def_rush_ypa = pbp_def.loc[pbp_def["rush"], "yards_gained"].mean()
    def_pass_ypa = pbp_def.loc[pbp_def["pass"], "yards_gained"].mean()
    off_rush_exp = (pbp_off.loc[pbp_off["rush"], "yards_gained"] > _EXPLOSIVE_YARDS).mean()
    off_pass_exp = (pbp_off.loc[pbp_off["pass"], "yards_gained"] > _EXPLOSIVE_YARDS).mean()
    def_rush_exp = (pbp_def.loc[pbp_def["rush"], "yards_gained"] > _EXPLOSIVE_YARDS).mean()
    def_pass_exp = (pbp_def.loc[pbp_def["pass"], "yards_gained"] > _EXPLOSIVE_YARDS).mean()
    def_cpoe = pbp_def.loc[pbp_def["pass"], "cpoe"].mean() / 100
    def_cp = pbp_def.loc[pbp_def["pass"], "complete_pass"].mean()
    def_press = pfr.loc[
        (pfr["week"] == pbp.week.max()) & (pfr["opponent"] == team),
        "times_pressured",
    ].sum() / len(pbp_def.loc[pbp_def["qb_dropback"]])
    def_stuff = (pbp_def.loc[pbp_def["rush"], "yards_gained"] <= 0).mean()
    off_press = pfr.loc[
        (pfr["week"] == pbp.week.max()) & (pfr["team"] == team), "times_pressured"
    ].sum() / len(pbp_off.loc[pbp_off["qb_dropback"]])
    off_stuff = (pbp_off.loc[pbp_off["rush"], "yards_gained"] <= 0).mean()
    rush_ngs = ngs.loc[
        (ngs["player_position"] == "RB")
        & (ngs["team_abbr"] == team)
        & (ngs["week"] == pbp.week.max()),
        ["expected_rush_yards", "rush_attempts"],
    ].sum()
    off_rush_xya = rush_ngs.iloc[0] / rush_ngs.iloc[1]
    blitz_rate = pbp_def.loc[
        pbp_def["pass"] & (pbp_def["n_blitzers"] > 0), "n_blitzers"
    ].count() / len(pbp_def.loc[pbp_def["qb_dropback"]])
    off_blitz_epa = pbp_off.loc[pbp_off["qb_dropback"] & (pbp_off["n_blitzers"] > 0), "epa"].mean()
    def_blitz_epa = pbp_def.loc[pbp_def["qb_dropback"] & (pbp_def["n_blitzers"] > 0), "epa"].mean()
    plays = len(pbp_off)
    time_of_possession = pbp_off["play_time"].sum() / pbp["play_time"].sum()
    time_per_play = pbp_off["play_time"].mean()
    points = pbp["home_score"].iloc[-1] if home else pbp["away_score"].iloc[-1]
    pointsAgainst = pbp["away_score"].iloc[-1] if home else pbp["home_score"].iloc[-1]
    win = "W" if points > pointsAgainst else "L"

    return {
        "pass_rate": pr,
        "pass_rate_over_expected": proe,
        "pass_rate_over_expected_110": proe110,
        "pass_rate_against": pr_against,
        "pass_rate_over_expected_against": proe_against,
        "rush_success_rate": off_rush_sr,
        "pass_success_rate": off_pass_sr,
        "redzone_success_rate": off_rz_sr,
        "first_read_success_rate": off_fr_sr,
        "midfield_success_rate": off_mid_sr,
        "rush_success_rate_allowed": def_rush_sr,
        "pass_success_rate_allowed": def_pass_sr,
        "redzone_success_rate_allowed": def_rz_sr,
        "first_read_success_rate_allowed": def_fr_sr,
        "midfield_success_rate_allowed": def_mid_sr,
        "epa_per_rush": off_rush_epa,
        "epa_per_pass": off_pass_epa,
        "redzone_epa": off_rz_epa,
        "first_read_epa": off_fr_epa,
        "midfield_epa": off_mid_epa,
        "epa_allowed_per_rush": def_rush_epa,
        "epa_allowed_per_pass": def_pass_epa,
        "redzone_epa_allowed": def_rz_epa,
        "first_read_epa_allowed": def_fr_epa,
        "midfield_epa_allowed": def_mid_epa,
        "exp_per_rush": off_rush_exp,
        "exp_per_pass": off_pass_exp,
        "exp_allowed_per_rush": def_rush_exp,
        "exp_allowed_per_pass": def_pass_exp,
        "yards_per_rush": off_rush_ypa,
        "yards_per_pass": off_pass_ypa,
        "yards_allowed_per_rush": def_rush_ypa,
        "yards_allowed_per_pass": def_pass_ypa,
        "completion_percentage_allowed": def_cp,
        "cpoe_allowed": def_cpoe,
        "pressure_per_pass": def_press,
        "stuffs_per_rush": def_stuff,
        "pressure_allowed_per_pass": off_press,
        "stuffs_allowed_per_rush": off_stuff,
        "expected_yards_per_rush": off_rush_xya,
        "blitz_rate": blitz_rate,
        "epa_per_blitz": off_blitz_epa,
        "epa_allowed_per_blitz": def_blitz_epa,
        "plays_per_game": plays,
        "time_of_possession": time_of_possession,
        "time_per_play": time_per_play,
        "points": points,
        "WL": win,
    }


def empty_player_pbp_stats():
    return {
        "completion_percentage_over_expected": 0,
        "completion_percentage": 0,
        "passer_rating": 0,
        "passer_adot": 0,
        "passer_adot_differential": 0,
        "time_to_throw": 0,
        "aggressiveness": 0,
        "pass_yards_per_attempt": 0,
        "receiver_drops": 0,
        "midfield_target_rate": 0,
        "rushing_yards_over_expected": 0,
        "rushing_success_rate": 0,
        "breakaway_yards": 0,
        "broken_tackles": 0,
        "drop_rate": 0,
        "yac_over_expected": 0,
        "separation_created": 0,
        "targets_per_route_run": 0,
        "first_read_targets_per_route_run": 0,
        "route_participation": 0,
        "yards_per_route_run": 0,
        "yards_per_carry": 0,
        "midfield_tprr": 0,
        "average_depth_of_target": 0,
        "receiver_cp_over_expected": 0,
        "first_read_target_share": 0,
        "redzone_target_share": 0,
        "redzone_carry_share": 0,
        "carry_share": 0,
        "longest_completion": 0,
        "longest_rush": 0,
        "longest_reception": 0,
        "sacks_taken": 0,
        "passing_first_downs": 0,
        "first_downs": 0,
    }


def player_pbp_stats(pbp, pbp_off, week, year, playerName, *, ngs, pfr, ids, gamelog):
    wk = pbp.week.max()
    cpoe = _ngs_week(ngs, playerName, wk, "completion_percentage_above_expectation")
    cp = _ngs_week(ngs, playerName, wk, "completion_percentage")
    qbr = _ngs_week(ngs, playerName, wk, "passer_rating")
    pass_adot = _ngs_week(ngs, playerName, wk, "avg_intended_air_yards")
    pass_adot_diff = _ngs_week(ngs, playerName, wk, "avg_air_yards_differential")
    time_to_throw = _ngs_week(ngs, playerName, wk, "avg_time_to_throw")
    aggressiveness = _ngs_week(ngs, playerName, wk, "aggressiveness")
    ryoe = _ngs_week(ngs, playerName, wk, "rush_yards_over_expected")
    rush_sr = _ngs_week(ngs, playerName, wk, "rush_pct_over_expected")
    yacoe = _ngs_week(ngs, playerName, wk, "avg_yac_above_expectation")
    sep = _ngs_week(ngs, playerName, wk, "avg_separation") - _ngs_week(
        ngs, playerName, wk, "avg_cushion"
    )
    broken_tackles = (
        pfr.loc[
            (pfr["pfr_player_name"] == playerName) & (pfr["week"] == wk),
            ["rushing_broken_tackles", "receiving_broken_tackles"],
        ]
        .sum(axis=1)
        .mean()
    )
    breakaway_yards = _pfr_week(pfr, playerName, wk, "rushing_yards_after_contact_avg")
    drop_pct = _pfr_week(pfr, playerName, wk, "receiving_drop_pct")
    pass_drop_pct = _pfr_week(pfr, playerName, wk, "passing_drop_pct")
    pass_ypa = (
        pbp_off.loc[pbp_off["passer_player_id"] == ids.get(playerName), "yards_gained"]
        .fillna(0)
        .infer_objects(copy=False)
        .mean()
    )
    ypc = (
        pbp_off.loc[pbp_off["rusher_player_id"] == ids.get(playerName), "yards_gained"]
        .fillna(0)
        .infer_objects(copy=False)
        .mean()
    )
    routes_run = int(
        pbp_off["pass"].sum()
        * gamelog.loc[
            (gamelog.season == year)
            & (gamelog.week == week)
            & (gamelog["player display name"] == playerName),
            "snap pct",
        ].mean()
    )
    targets = len(pbp_off.loc[pbp_off["receiver_player_id"] == ids.get(playerName)])
    fr_targets = len(
        pbp_off.loc[
            (pbp_off["receiver_player_id"] == ids.get(playerName)) & (pbp_off["read_thrown"] == "1")
        ]
    )
    pass_attempts = len(pbp_off.loc[pbp_off["pass"]])
    fr_pass_attempts = len(pbp_off.loc[(pbp_off["pass"]) & (pbp_off["read_thrown"] == "1")])
    mid_target_rate = _ratio(
        len(
            pbp_off.loc[
                (pbp_off["passer_player_id"] == ids.get(playerName))
                & (pbp_off["pass_location"] == "middle")
            ]
        ),
        pass_attempts,
    )
    mid_targets = _ratio(
        len(
            pbp_off.loc[
                (pbp_off["receiver_player_id"] == ids.get(playerName))
                & (pbp_off["pass_location"] == "middle")
            ]
        ),
        routes_run,
    )
    tprr = _ratio(targets, routes_run)
    frtprr = _ratio(fr_targets, routes_run)
    frt_pct = _ratio(fr_targets, fr_pass_attempts)
    route_participation = _ratio(routes_run, pass_attempts)
    yprr = _ratio(
        pbp_off.loc[pbp_off["receiver_player_id"] == ids.get(playerName), "yards_gained"].sum(),
        routes_run,
    )
    adot = pbp_off.loc[pbp_off["receiver_player_id"] == ids.get(playerName), "air_yards"].mean()
    rec_cpoe = pbp_off.loc[pbp_off["receiver_player_id"] == ids.get(playerName), "cpoe"].mean()
    rz_passes = len(pbp_off.loc[pbp_off["pass_attempt"] & pbp_off["redzone"]])
    rz_target_pct = _ratio(
        len(
            pbp_off.loc[(pbp_off["receiver_player_id"] == ids.get(playerName)) & pbp_off["redzone"]]
        ),
        rz_passes,
    )
    rz_rushes = len(pbp_off.loc[pbp_off["rush"] & pbp_off["redzone"]])
    rz_attempt_pct = _ratio(
        len(pbp_off.loc[(pbp_off["rusher_player_id"] == ids.get(playerName)) & pbp_off["redzone"]]),
        rz_rushes,
    )
    rushes = len(pbp_off.loc[pbp_off["rush"]])
    attempt_pct = _ratio(
        len(pbp_off.loc[pbp_off["rusher_player_id"] == ids.get(playerName)]), rushes
    )

    sacks_taken = pbp_off.loc[pbp_off["passer_player_id"] == ids.get(playerName), "sack"].sum()
    longest_completion = pbp_off.loc[
        pbp_off["passer_player_id"] == ids.get(playerName), "passing_yards"
    ].max()
    longest_rush = pbp_off.loc[
        pbp_off["rusher_player_id"] == ids.get(playerName), "rushing_yards"
    ].max()
    longest_reception = pbp_off.loc[
        pbp_off["receiver_player_id"] == ids.get(playerName), "receiving_yards"
    ].max()
    passing_first_downs = len(
        pbp_off.loc[
            (pbp_off["passer_player_id"] == ids.get(playerName))
            & (pbp_off["yards_gained"] > pbp_off["ydstogo"])
        ]
    )
    first_downs = len(
        pbp_off.loc[
            (
                (pbp_off["rusher_player_id"] == ids.get(playerName))
                | (pbp_off["receiver_player_id"] == ids.get(playerName))
            )
            & (pbp_off["yards_gained"] > pbp_off["ydstogo"])
        ]
    )

    return {
        "completion_percentage_over_expected": cpoe,
        "completion_percentage": cp,
        "passer_rating": qbr,
        "passer_adot": pass_adot,
        "passer_adot_differential": pass_adot_diff,
        "time_to_throw": time_to_throw,
        "aggressiveness": aggressiveness,
        "pass_yards_per_attempt": pass_ypa,
        "receiver_drops": pass_drop_pct,
        "midfield_target_rate": mid_target_rate,
        "rushing_yards_over_expected": ryoe,
        "rushing_success_rate": rush_sr,
        "breakaway_yards": breakaway_yards,
        "broken_tackles": broken_tackles,
        "drop_rate": drop_pct,
        "yac_over_expected": yacoe,
        "separation_created": sep,
        "targets_per_route_run": tprr,
        "first_read_targets_per_route_run": frtprr,
        "route_participation": route_participation,
        "yards_per_route_run": yprr,
        "midfield_tprr": mid_targets,
        "average_depth_of_target": adot,
        "receiver_cp_over_expected": rec_cpoe,
        "first_read_target_share": frt_pct,
        "redzone_target_share": rz_target_pct,
        "redzone_carry_share": rz_attempt_pct,
        "carry_share": attempt_pct,
        "yards_per_carry": ypc,
        "longest_completion": longest_completion,
        "longest_rush": longest_rush,
        "longest_reception": longest_reception,
        "sacks_taken": sacks_taken,
        "passing_first_downs": passing_first_downs,
        "first_downs": first_downs,
    }
