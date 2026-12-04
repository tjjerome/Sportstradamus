"""Fit football's play tables from nflverse play-by-play.

Every table is a count of real plays in the cells of ``situation``, with a sparse cell pulled
toward a coarser one, so nothing here is hand-set. ``fit`` returns plain arrays; ``tables``
turns them into what the engine draws from.
"""

import numpy as np
import pandas as pd

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.fit_clock import closing_table, seconds_table
from sportstradamus.simulation.football.fit_plays import (
    RATE_PRIOR,
    YARDAGE_PRIOR,
    dropback_tables,
    run_tables,
)
from sportstradamus.simulation.rates import pooled, pulled, tally

# Play-by-play columns the fit reads.
COLUMNS = [
    "game_id", "season", "game_half", "half_seconds_remaining", "play_type", "down", "ydstogo",
    "yardline_100", "score_differential", "posteam", "defteam", "yards_gained", "air_yards",
    "yards_after_catch", "complete_pass", "interception", "sack", "fumble_lost", "touchdown",
    "td_team", "return_yards", "field_goal_result", "penalty_yards", "penalty_team",
    "first_down_penalty", "qb_scramble", "two_point_attempt", "two_point_conv_result",
    "extra_point_result", "passer_player_id", "receiver_player_id", "rusher_player_id",
]  # fmt: skip
SNAP_TYPES = ("pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play")

# Field-goal distances the make curve is tabled for.
KICK_SIZE = 120
# Plays a sparse call cell is worth before its own frequencies outweigh the coarser cell's.
CALL_PRIOR = 10.0
# A kickoff table needs this many kicks; the rules changed in 2024 and 2025, so the newest
# season that has them is used alone.
KICKOFF_MIN_ROWS = 500
# Newton steps of the field-goal curve's fit, and the distance it is centered on so its two
# columns are near orthogonal.
KICK_FIT_STEPS = 25
KICK_FIT_CENTER = 40.0


def fit(pbp: pd.DataFrame, positions: pd.Series) -> dict[str, np.ndarray]:
    """League play tables from seasons of play-by-play.

    Args:
        pbp: nflverse play-by-play in play order, at least ``COLUMNS``.
        positions: Position by player id (``QB``, ``RB``, ``WR``, ``TE``).

    Returns:
        Arrays by table name: probabilities, or distributions on their last axis.
    """
    plays = with_next_snap(pbp[COLUMNS])
    snaps = plays[plays["is_snap"]].copy()
    for column in ("down", "ydstogo", "yardline_100", "score_differential"):
        snaps[column] = snaps[column].astype(int)
    snaps["half"] = snaps["game_half"].map({"Half1": 1, "Half2": 2, "Overtime": 3})
    snaps["clock"] = sit.clock_bucket(
        snaps["half"].to_numpy(), snaps["half_seconds_remaining"].to_numpy().astype(int)
    )
    snaps["call"] = snap_calls(snaps)
    lost = snaps[snaps["fumble_lost"] == 1]
    scooped = (lost["touchdown"] == 1) & (lost["td_team"] == lost["defteam"])
    return {
        **_call_tables(snaps),
        **dropback_tables(snaps[snaps["call"] == sit.PASS], positions),
        **run_tables(snaps[snaps["call"] == sit.RUN], positions),
        **_kick_tables(plays, snaps),
        "seconds": seconds_table(snaps),
        "closing_seconds": closing_table(snaps),
        "fumble_return": np.array(scooped.mean()),
    }


def with_next_snap(pbp: pd.DataFrame) -> pd.DataFrame:
    """``pbp`` with each play's following snap in the same half: its offense, spot and clock.

    Adds ``is_snap`` and the ``next_posteam``, ``next_yardline_100`` and
    ``next_half_seconds_remaining`` of the snap that follows, null where the half ends first.
    """
    plays = pbp.reset_index(drop=True)
    voided = (plays["play_type"] == "no_play") & plays["penalty_yards"].isna()
    plays["is_snap"] = plays["down"].notna() & plays["play_type"].isin(SNAP_TYPES) & ~voided
    half = plays["game_id"] + plays["game_half"]
    same_half = half.where(plays["is_snap"]).shift(-1).bfill() == half
    for column in ("posteam", "yardline_100", "half_seconds_remaining"):
        following = plays[column].where(plays["is_snap"]).shift(-1).bfill()
        plays[f"next_{column}"] = following.where(same_half)
    return plays


def snap_calls(snaps: pd.DataFrame) -> np.ndarray:
    """Call per snap; a penalty that wiped the play out reads ``PENALTY``."""
    kind = snaps["play_type"]
    scramble = (kind == "run") & (snaps["qb_scramble"] == 1)
    return np.select(
        [
            kind.isin(["pass", "qb_spike"]) | scramble,
            kind == "run",
            kind == "punt",
            kind == "field_goal",
            kind == "qb_kneel",
        ],
        [sit.PASS, sit.RUN, sit.PUNT, sit.FIELD_GOAL, sit.KNEEL],
        default=sit.PENALTY,
    )


def _call_tables(snaps: pd.DataFrame) -> dict[str, np.ndarray]:
    """The play call by situation, and how often a flag wipes the snap out."""
    played = snaps[snaps["call"] != sit.PENALTY]
    down, togo, to_goal = (played[c].to_numpy() for c in ("down", "ydstogo", "yardline_100"))
    margin, clock, call = (played[c].to_numpy() for c in ("score_differential", "clock", "call"))
    fine = tally(
        sit.call_cell(down, togo, to_goal, margin, clock), call, (*sit.CALL_SHAPE, sit.N_CALLS)
    )
    coarse_index = (
        down - 1,
        sit.COARSE_TOGO[np.digitize(togo, sit.TOGO_EDGES)],
        sit.COARSE_ZONE[np.digitize(to_goal, sit.ZONE_EDGES)],
        sit.margin_bucket(margin),
        clock,
    )
    coarse = tally(
        np.ravel_multi_index(coarse_index, sit.COARSE_SHAPE),
        call,
        (*sit.COARSE_SHAPE, sit.N_CALLS),
    )
    coarse = _call_fallback(coarse)[:, sit.COARSE_TOGO][:, :, sit.COARSE_ZONE]

    flagged = snaps[snaps["call"] == sit.PENALTY]
    on_defense = (flagged["penalty_team"] != flagged["posteam"]).to_numpy()
    yards = tally(
        on_defense.astype(int),
        sit.yard_index(flagged["penalty_yards"].to_numpy()),
        (2, sit.YARD_SIZE),
    )
    short = flagged[on_defense & (flagged["penalty_yards"] < flagged["ydstogo"]).to_numpy()]
    return {
        "call": pulled(fine, coarse, CALL_PRIOR),
        "penalty_rate": np.array(len(flagged) / len(snaps)),
        "penalty_on_defense": np.array(on_defense.mean()),
        "penalty_yards": yards / yards.sum(axis=1, keepdims=True),
        "penalty_first_down": np.array(short["first_down_penalty"].mean()),
    }


def _call_fallback(coarse: np.ndarray) -> np.ndarray:
    """The call on the coarse grid, each sparse cell pulled toward one that knows a bit less.

    The chain drops one piece of the situation at a time, the least telling first: the size
    of the margin (keeping who leads), then the margin, then the clock, then the field and
    distance. A last-play cell with three snaps in it therefore still reads as a last play,
    where falling straight back on the unscripted call would have it run or punt.

    Args:
        coarse: Counts on ``COARSE_SHAPE`` plus the call axis.
    """
    lead = sit.MARGIN_SIGN
    by_lead = np.stack([coarse[:, :, :, lead == sign].sum(axis=3) for sign in range(3)], axis=3)
    by_clock = by_lead.sum(axis=3)
    unscripted = by_clock.sum(axis=3)
    by_down = unscripted.sum(axis=(1, 2))
    call = by_down / by_down.sum(axis=-1, keepdims=True)
    call = pulled(unscripted, call[:, None, None], CALL_PRIOR)
    call = pulled(by_clock, call[:, :, :, None], CALL_PRIOR)
    call = pulled(by_lead, call[:, :, :, None], CALL_PRIOR)
    return pulled(coarse, call[:, :, :, sit.MARGIN_SIGN], CALL_PRIOR)


def _kick_tables(plays: pd.DataFrame, snaps: pd.DataFrame) -> dict[str, np.ndarray]:
    """Punts, field goals, kickoffs and the try after a touchdown."""
    punts = snaps[snaps["call"] == sit.PUNT].copy()
    returned = (punts["touchdown"] == 1) & (punts["td_team"] == punts["defteam"])
    punts["net"] = punts["yardline_100"] - (100 - punts["next_yardline_100"])
    punts.loc[returned, "net"] = punts["yardline_100"] - 100
    punts = punts[returned | (punts["next_posteam"] == punts["defteam"])].dropna(subset="net")
    punt_net = tally(
        sit.punt_cell(punts["yardline_100"].to_numpy()),
        sit.yard_index(punts["net"].to_numpy()),
        (len(sit.PUNT_EDGES) + 1, sit.YARD_SIZE),
    )
    kicks = snaps[snaps["call"] == sit.FIELD_GOAL]

    kickoffs = plays[plays["play_type"] == "kickoff"].dropna(subset="next_yardline_100")
    by_season = kickoffs.groupby("season").size()
    kickoffs = kickoffs[kickoffs["season"] == by_season[by_season >= KICKOFF_MIN_ROWS].index.max()]
    start = kickoffs["next_yardline_100"].where(
        kickoffs["next_posteam"] == kickoffs["posteam"], 100 - kickoffs["next_yardline_100"]
    )
    run_back = (kickoffs["touchdown"] == 1) & (kickoffs["td_team"] == kickoffs["posteam"])
    kickoff = np.bincount(start.mask(run_back, 0).to_numpy().astype(int), minlength=100)

    tries = plays[(plays["play_type"] == "extra_point") | (plays["two_point_attempt"] == 1)]
    for_two = (tries["two_point_attempt"] == 1).to_numpy()
    lead = tries["score_differential"].to_numpy().astype(int)
    lead = np.clip(lead, -sit.TRY_MARGIN, sit.TRY_MARGIN) + sit.TRY_MARGIN
    by_lead = tally(lead, for_two.astype(int), (2 * sit.TRY_MARGIN + 1, 2))
    return {
        "punt_net": pooled(punt_net, 0, YARDAGE_PRIOR),
        "field_goal": _kick_curve(
            kicks["yardline_100"].to_numpy() + sit.KICK_DEPTH,
            (kicks["field_goal_result"] == "made").to_numpy(),
        ),
        "kickoff": kickoff / kickoff.sum(),
        "extra_point": np.array((tries.loc[~for_two, "extra_point_result"] == "good").mean()),
        "two_point_rate": pooled(by_lead, 0, RATE_PRIOR)[..., 1],
        "two_point_good": np.array(
            (tries.loc[for_two, "two_point_conv_result"] == "success").mean()
        ),
    }


def _kick_curve(distance: np.ndarray, made: np.ndarray) -> np.ndarray:
    """Chance a field goal is good by distance 0..``KICK_SIZE - 1``: a logistic fit in yards.

    Newton steps on the two-parameter log-likelihood.
    """
    design = np.column_stack([np.ones(distance.size), distance - KICK_FIT_CENTER])
    beta = np.zeros(2)
    for _ in range(KICK_FIT_STEPS):
        prob = 1.0 / (1.0 + np.exp(-design @ beta))
        hessian = (design * (prob * (1 - prob))[:, None]).T @ design
        beta += np.linalg.solve(hessian, design.T @ (made - prob))
    return 1.0 / (1.0 + np.exp(-(beta[0] + beta[1] * (np.arange(KICK_SIZE) - KICK_FIT_CENTER))))
