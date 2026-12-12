"""Basketball's fitted tables in the form the engine draws from."""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.sampling import quantile_rows


@dataclass(frozen=True)
class BasketballTables:
    """League tables compiled for drawing; ``fit.fit`` names what each one counts.

    A pair is a two-point shot's value, then a three's.
    """

    seconds: np.ndarray  # (plays.BEGAN, columns): a play's seconds by how it began
    began_make: np.ndarray  # (plays.BEGAN, pair): scale on a shot's odds by how its play began
    lead_pull: float  # log odds a shot loses per point its team leads by
    and_one: np.ndarray  # pair: a made shot is fouled, for a shooter fouled as the league is
    three_shots: float  # a trip without a shot is for three throws
    assisted: np.ndarray  # pair: scale on the chance a made shot is assisted
    blocked: np.ndarray  # pair: scale on the chance a missed shot was blocked
    charge: float  # a turnover nobody stole is an offensive foul
    loose_foul: float  # a play without free throws carries a foul on the defense
    technical: float  # a play has its offense shoot a technical free throw first
    free_throw_board: float  # scale on the offense's part of a missed free throw's rebound
    team_board: np.ndarray  # (2,): weight of the rebound no player is credited, by end
    bench_margins: np.ndarray  # (bands - 1,): the margins the last period's bands part at
    bench: np.ndarray  # (bands, tiers): scale on a player's court share in the last period
    late: np.ndarray  # (``plays.LATE_STAGES``, 5): how a game's last seconds are played
    minutes_spread: np.ndarray  # (tiers,): spread of a game's court share, in log odds
    minutes_stretch: np.ndarray  # (tiers,): how far a short-handed team's lift moves it
    minutes_cover: np.ndarray  # (tiers,): its lift where a top-five teammate of his position sits
    usage_sd: float  # spread of a night's lean on a player's share of the plays, log scale
    pace_sd: float  # spread of a game's pace, log scale: both teams share it
    form_sd: float  # spread of a team's form, in the log odds of a made shot


_ARRAYS = (
    "began_make", "and_one", "assisted", "blocked", "team_board", "bench_margins", "bench",
    "late",
    "minutes_spread", "minutes_stretch", "minutes_cover",
)  # fmt: skip


def compile_tables(fitted: dict[str, np.ndarray]) -> BasketballTables:
    """``fit.fit``'s arrays as a ``BasketballTables``."""
    plain = {name: fitted[name].astype(np.float32) for name in _ARRAYS}
    return BasketballTables(
        seconds=quantile_rows(fitted["seconds"]),
        lead_pull=float(fitted["lead_pull"]),
        three_shots=float(fitted["three_shots"]),
        charge=float(fitted["charge"]),
        loose_foul=float(fitted["loose_foul"]),
        technical=float(fitted["technical"]),
        free_throw_board=float(fitted["free_throw_board"]),
        usage_sd=float(fitted["usage_sd"]),
        pace_sd=float(fitted["pace_sd"]),
        form_sd=float(fitted["form_sd"]),
        **plain,
    )
