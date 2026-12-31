"""Hockey's fitted tables in the form the engine draws from."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HockeyTables:
    """League tables compiled for drawing; ``fit.fit`` names what each one counts."""

    rate: np.ndarray  # (plays.KINDS, SITUATIONS): events a second of a league-average side
    by_slice: np.ndarray  # (KINDS, SLICES): scale on it by the stretch of regulation
    by_lead: np.ndarray  # (KINDS, STAGES, LEADS): scale on it by the stage and the side's lead
    conversion: np.ndarray  # (2,): a shot on a goalie scores, even and a man up
    lean: np.ndarray  # (UNITS, roles): scale on a skater's part in a unit's shots and assists
    assisted: np.ndarray  # (SITUATIONS, 2): a goal has no assist, and at most one
    draw_odds: np.ndarray  # (SITUATIONS,): odds a side wins a faceoff between equals
    penalty_kind: np.ndarray  # (PENALTIES,): cumulative share of each kind
    pull: np.ndarray  # (MOST_LEAD, PULL_BINS): a trailing side pulls its goalie, a second
    relief: np.ndarray  # (MOST_ALLOWED, PERIODS): a goalie is changed after a goal
    ice_spread: np.ndarray  # (tiers,): spread of a game's ice time, log scale
    shot_sd: float  # spread of a night's lean on a skater's shots, log scale
    block_sd: float  # the same on his blocks
    hit_sd: float  # and on his hits
    flow_sd: float  # spread of a side's saved shots, log scale
    save_load: float  # log rate of saved shots a unit of strength adds; a goal's is 1


_DRAWN = ("ice_spread", "shot_sd", "block_sd", "hit_sd", "flow_sd", "save_load")
# The fields the compiled loop reads, in their order there.
PLAYED = tuple(name for name in HockeyTables.__dataclass_fields__ if name not in _DRAWN)


def compile_tables(fitted: dict[str, np.ndarray]) -> HockeyTables:
    """``fit.fit``'s arrays as a ``HockeyTables``."""
    return HockeyTables(
        **{
            name: np.ascontiguousarray(values, dtype=np.float64)
            if np.ndim(values)
            else float(values)
            for name, values in fitted.items()
        }
    )
