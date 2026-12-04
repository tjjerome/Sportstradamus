"""Football's scrimmage tables: what a dropback, a throw and a designed run are worth."""

import numpy as np
import pandas as pd

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.rates import pooled, pulled, tally, uncensored

# Plays a sparse cell is worth before its own frequencies outweigh the pooled cells'.
YARDAGE_PRIOR = 50.0
RATE_PRIOR = 30.0

_FIELD_YARDS = (sit.N_FIELDS, sit.YARD_SIZE)


def dropback_tables(dropbacks: pd.DataFrame, positions: pd.Series) -> dict[str, np.ndarray]:
    """Sack, scramble or throw, and what each is worth.

    Args:
        dropbacks: Snaps called as a pass, scrambles among them.
        positions: Position by player id.
    """
    sack = dropbacks["sack"] == 1
    scramble = dropbacks["play_type"] == "run"
    cell = sit.dropback_cell(
        dropbacks["down"].to_numpy(),
        dropbacks["ydstogo"].to_numpy(),
        dropbacks["yardline_100"].to_numpy(),
    )
    split = tally(cell, np.select([sack, scramble], [0, 1], default=2), (12, 3))
    sack_yards = tally(
        sit.field_cell(dropbacks.loc[sack, "yardline_100"].to_numpy()),
        sit.yard_index(dropbacks.loc[sack, "yards_gained"].to_numpy()),
        _FIELD_YARDS,
    )
    scrambles = dropbacks[scramble]
    scramble_yards = uncensored(
        sit.field_cell(scrambles["yardline_100"].to_numpy()),
        sit.yard_index(scrambles["yards_gained"].to_numpy()),
        _reached_goal(scrambles),
        _FIELD_YARDS,
    )
    picked_off = dropbacks[dropbacks["interception"] == 1]
    # A return for a score ran out of field: it was worth the yards it covered, or more.
    run_in = (picked_off["touchdown"] == 1) & (picked_off["td_team"] == picked_off["defteam"])
    returns = uncensored(
        np.zeros(len(picked_off), dtype=int),
        sit.yard_index(picked_off["return_yards"].fillna(0).to_numpy()),
        run_in.to_numpy(),
        (1, sit.YARD_SIZE),
    )[0]
    throws = dropbacks[~sack & ~scramble]
    return {
        "dropback": split / split.sum(axis=1, keepdims=True),
        "sack_yards": pooled(sack_yards, 0, YARDAGE_PRIOR),
        "sack_fumble": np.array(dropbacks.loc[sack, "fumble_lost"].mean()),
        "scramble_yards": pooled(scramble_yards, 0, YARDAGE_PRIOR),
        "throwaway": np.array(throws["receiver_player_id"].isna().mean()),
        "interception_return": returns / returns.sum(),
        "relief": relief_table(dropbacks),
        **_throw_tables(throws, positions),
    }


def relief_table(dropbacks: pd.DataFrame) -> np.ndarray:
    """How often a dropback is the starting quarterback's last with more of his team's to come.

    A dropback's quarterback is its passer, or the runner of a scramble. The starter is
    whoever takes a team's first dropback of a game. He is relieved at his last one where
    another takes a later one: hurt, benched, or rested with the game decided, which is why
    the rate is cut by ``situation.relief_cell``. A trick play's passer, with the starter
    back after it, relieves nobody.

    Args:
        dropbacks: Snaps called as a pass, in play order, with ``clock``.
    """
    quarterback = dropbacks["passer_player_id"].fillna(dropbacks["rusher_player_id"])
    known = dropbacks[quarterback.notna()]
    of_team = [known["game_id"], known["posteam"]]
    quarterback = quarterback[known.index]
    by_starter = quarterback == quarterback.groupby(of_team).transform("first")
    turn = known.groupby(["game_id", "posteam"]).cumcount()
    last = turn.where(by_starter).groupby(of_team).transform("max")
    relieved = (turn == last) & (last < turn.groupby(of_team).transform("max"))
    cell = sit.relief_cell(known["clock"].to_numpy(), known["score_differential"].to_numpy())
    counts = tally(
        cell[by_starter], relieved[by_starter].to_numpy().astype(int), (*sit.RELIEF_SHAPE, 2)
    )
    return pooled(counts, 0, RATE_PRIOR)[..., 1]


def _throw_tables(throws: pd.DataFrame, positions: pd.Series) -> dict[str, np.ndarray]:
    """Where an aimed throw goes, whether it is caught or picked off, and the run after."""
    aimed = throws[throws["receiver_player_id"].notna() & throws["air_yards"].notna()]
    group = aimed["receiver_player_id"].map(positions).map(sit.RECEIVER_GROUP).fillna(0)
    group = group.to_numpy().astype(int)
    to_goal = aimed["yardline_100"].to_numpy()
    air = sit.yard_index(aimed["air_yards"].to_numpy())
    depth = sit.air_bucket(air + sit.YARD_FLOOR)
    cell = sit.catch_cell(group, sit.room_cell(to_goal, air + sit.YARD_FLOOR), depth)
    caught = aimed["complete_pass"].to_numpy().astype(int)

    # The play-by-play stops a throw's air yards at the goal line: one into the end zone
    # went at least that far.
    in_end_zone = air + sit.YARD_FLOOR >= to_goal
    air_yards = uncensored(
        sit.yardage_cell(group, aimed["ydstogo"].to_numpy(), to_goal),
        air,
        in_end_zone,
        (*sit.YARDAGE_SHAPE, sit.YARD_SIZE),
    )
    completion = tally(cell, caught, (*sit.CATCH_SHAPE, 2))
    missed = caught == 0
    picked = tally(
        depth[missed], aimed.loc[missed, "interception"].to_numpy().astype(int), (sit.N_AIR, 2)
    )
    ran = ((caught == 1) & aimed["yards_after_catch"].notna()).to_numpy()
    # A catch in the end zone ran nowhere, and is counted so: the goal line cut short only
    # the run after a catch made in front of it.
    after_catch = uncensored(
        cell[ran],
        sit.yard_index(aimed.loc[ran, "yards_after_catch"].to_numpy()),
        _reached_goal(aimed[ran]) & ~in_end_zone[ran],
        (*sit.CATCH_SHAPE, sit.YARD_SIZE),
    )
    return {
        "air_yards": _by_field(air_yards),
        "completion": _by_room(completion, RATE_PRIOR)[..., 1],
        "interception": pooled(picked, 0, RATE_PRIOR)[..., 1],
        "after_catch": _by_room(after_catch, YARDAGE_PRIOR),
        "catch_fumble": np.array(aimed.loc[caught == 1, "fumble_lost"].mean()),
    }


def run_tables(runs: pd.DataFrame, positions: pd.Series) -> dict[str, np.ndarray]:
    """Yards a designed run gains by who carries it and where, and how often it is fumbled."""
    group = runs["rusher_player_id"].map(positions).map(sit.RUSHER_GROUP).fillna(0)
    group = group.to_numpy().astype(int)
    yards = uncensored(
        sit.yardage_cell(group, runs["ydstogo"].to_numpy(), runs["yardline_100"].to_numpy()),
        sit.yard_index(runs["yards_gained"].to_numpy()),
        _reached_goal(runs),
        (*sit.YARDAGE_SHAPE, sit.YARD_SIZE),
    )
    fumbles = tally(group, runs["fumble_lost"].to_numpy().astype(int), (sit.N_GROUPS, 2))
    return {
        "run_yards": _by_field(yards),
        "run_fumble": pooled(fumbles, 0, RATE_PRIOR)[..., 1],
    }


def _by_field(counts: np.ndarray) -> np.ndarray:
    """A yardage table's counts (``situation.YARDAGE_SHAPE``), each sparse cell pulled toward plays like it.

    Toward its group's plays from the same field at any distance, and those toward every
    group's from there: a receiver's run from the 2 is rare, a run from the 2 is not.
    """
    any_distance = pooled(counts.sum(axis=2), 0, YARDAGE_PRIOR)
    return pulled(counts, any_distance[:, :, None], YARDAGE_PRIOR)


def _by_room(counts: np.ndarray, prior: float) -> np.ndarray:
    """A catch table's counts (``situation.CATCH_SHAPE``), each sparse cell pulled toward throws like it.

    Toward every group's throws with its room and depth, and those toward every throw with
    its room: near the goal line the room left says more of a throw than its depth does.
    """
    any_group = pooled(counts.sum(axis=0), 1, prior)
    return pulled(counts, any_group, prior)


def _reached_goal(plays: pd.DataFrame) -> np.ndarray:
    """Whether each play gained all the yards there were to the goal."""
    return (plays["yards_gained"] >= plays["yardline_100"]).to_numpy()
