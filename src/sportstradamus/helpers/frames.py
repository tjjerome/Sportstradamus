"""Frame operations whose result must not move when pandas changes a default."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

# dtype kinds with no missing value: a blank column stacked on one keeps pandas' own upcast.
_NO_NA_KINDS = "biu"


def concat_rows(frames: Sequence[pd.DataFrame], *, ignore_index: bool = False) -> pd.DataFrame:
    """Stack frames by row, a blank column taking the dtype of the frames that hold values in it.

    A column that is all-NA in one frame (``None`` on fresh rows, ``NaT`` where nothing was
    quoted) says nothing about its type. pandas 2 leaves such a column out when it picks the
    stacked dtype and warns that pandas 3 will count it, which would turn a float column
    stacked on ``None`` to object and a timestamp column to the blank side's unit. Casting the
    blank columns first keeps today's dtypes under either rule.
    """
    dtypes = pd.concat([frame.dtypes for frame in frames], axis=1)
    # Only a column typed two ways can move; the rest skip the scan for blanks.
    mixed = dtypes.index[dtypes.nunique(axis=1) > 1]
    blanks = [frame[frame.columns.intersection(mixed)].isna().all() for frame in frames]
    held: dict[Hashable, np.dtype | ExtensionDtype] = {}
    for frame, blank in zip(frames, blanks, strict=True):
        for column in blank.index[~blank]:
            held.setdefault(column, frame[column].dtype)
    typed = []
    for frame, blank in zip(frames, blanks, strict=True):
        casts = {
            column: held[column]
            for column in blank.index[blank]
            if column in held and held[column].kind not in _NO_NA_KINDS
        }
        typed.append(frame.astype(casts) if casts else frame)
    return pd.concat(typed, ignore_index=ignore_index)
