"""Football's fitted tables in the form the engine draws from."""

from dataclasses import dataclass

import numpy as np

from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.sampling import cumulative_rows, quantile_rows


@dataclass(frozen=True)
class FootballTables:
    """League tables compiled for drawing; ``fit.fit`` names what each one counts.

    A yardage table is quantile rows of yards, one row per cell. A rate is a probability, an
    array of them where it depends on the situation.
    """

    call_cumulative: np.ndarray  # (cells, 4): a scrimmage play, punt, field goal, kneel
    pass_share: np.ndarray  # (cells,): dropbacks among scrimmage plays
    penalty_rate: float
    penalty_on_defense: float
    penalty_yards: np.ndarray  # (2,): on the offense, on the defense
    penalty_first_down: float
    sack_rate: np.ndarray
    scramble_rate: np.ndarray
    relief: np.ndarray  # (cells,): a dropback is the starting quarterback's last
    sack_yards: np.ndarray
    sack_fumble: float
    scramble_yards: np.ndarray
    throwaway: float
    air_yards: np.ndarray
    completion: np.ndarray
    interception: np.ndarray
    interception_return: np.ndarray
    after_catch: np.ndarray
    catch_fumble: float
    run_yards: np.ndarray
    run_fumble: np.ndarray
    fumble_return: float
    punt_net: np.ndarray
    field_goal: np.ndarray
    kickoff: np.ndarray
    extra_point: float
    two_point_rate: np.ndarray
    two_point_good: float
    seconds: np.ndarray
    closing_seconds: np.ndarray


def compile_tables(fitted: dict[str, np.ndarray]) -> FootballTables:
    """``fit.fit``'s arrays as a ``FootballTables``."""
    call = fitted["call"].reshape(-1, sit.N_CALLS)
    scrimmage = call[:, sit.PASS] + call[:, sit.RUN]
    return FootballTables(
        call_cumulative=cumulative_rows(
            np.column_stack([scrimmage, call[:, sit.PUNT :]]),
        ),
        pass_share=(call[:, sit.PASS] / np.maximum(scrimmage, 1e-12)).astype(np.float32),
        penalty_rate=float(fitted["penalty_rate"]),
        penalty_on_defense=float(fitted["penalty_on_defense"]),
        penalty_yards=_yard_rows(fitted["penalty_yards"]),
        penalty_first_down=float(fitted["penalty_first_down"]),
        sack_rate=fitted["dropback"][:, 0].astype(np.float32),
        scramble_rate=fitted["dropback"][:, 1].astype(np.float32),
        relief=fitted["relief"].reshape(-1).astype(np.float32),
        sack_yards=_yard_rows(fitted["sack_yards"]),
        sack_fumble=float(fitted["sack_fumble"]),
        scramble_yards=_yard_rows(fitted["scramble_yards"]),
        throwaway=float(fitted["throwaway"]),
        air_yards=_yard_rows(fitted["air_yards"]),
        completion=fitted["completion"].reshape(-1).astype(np.float32),
        interception=fitted["interception"].astype(np.float32),
        interception_return=_yard_rows(fitted["interception_return"][None]),
        after_catch=_yard_rows(fitted["after_catch"]),
        catch_fumble=float(fitted["catch_fumble"]),
        run_yards=_yard_rows(fitted["run_yards"]),
        run_fumble=fitted["run_fumble"].astype(np.float32),
        fumble_return=float(fitted["fumble_return"]),
        punt_net=_yard_rows(fitted["punt_net"]),
        field_goal=fitted["field_goal"].astype(np.float32),
        kickoff=quantile_rows(fitted["kickoff"][None]),
        extra_point=float(fitted["extra_point"]),
        two_point_rate=fitted["two_point_rate"].astype(np.float32),
        two_point_good=float(fitted["two_point_good"]),
        seconds=quantile_rows(fitted["seconds"].reshape(-1, fitted["seconds"].shape[-1])),
        closing_seconds=quantile_rows(fitted["closing_seconds"]),
    )


def _yard_rows(distribution: np.ndarray) -> np.ndarray:
    """Quantile rows in yards, one row per cell of ``distribution``'s leading axes."""
    flat = distribution.reshape(-1, distribution.shape[-1])
    return quantile_rows(flat) + np.int16(sit.YARD_FLOOR)
