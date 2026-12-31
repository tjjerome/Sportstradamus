"""Group keys for the group-conditional CDF engine.

Group codes are discovered from the training data at fit time, not frozen here.
"""

from __future__ import annotations

import numpy as np

from sportstradamus.training.group_conditional_cdf._contracts import ROLE_VALUES


def discover_codes(position: np.ndarray) -> tuple[int, ...]:
    """Recover the sorted integer group codes present in the training column."""
    raw = np.asarray(position, dtype=float)
    if raw.ndim != 1 or raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("position must be a nonempty finite one-dimensional array")
    integer = raw.astype(int)
    if not np.array_equal(raw, integer):
        raise ValueError("position must contain integer league roster codes")
    return tuple(int(code) for code in np.unique(integer))


def positive_groups(
    position_codes: tuple[int, ...], grouping: str = "role_by_position"
) -> tuple[str, ...]:
    """Positive-map group keys at the chosen granularity.

    ``role_by_position`` crosses the fixed role axis with the discovered codes into
    ``role_posN`` keys; ``role_only`` collapses the position axis to one dense map
    per role (the fallback for cells too thin to estimate a map per position).
    """
    if grouping == "role_only":
        return ROLE_VALUES
    return tuple(f"{role_name}_pos{code}" for role_name in ROLE_VALUES for code in position_codes)
