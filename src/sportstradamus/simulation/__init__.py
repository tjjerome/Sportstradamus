"""Pillar 3: the game simulation's price of each offer, ``Sim Prob``.

``Sim Prob`` is the simulation's chance that the side ``Bet`` names wins, at the offer's own
line (the side convention of ``Win Prob`` and ``Book Prob``); NaN where it did not simulate
the game. The EV fit weighs it beside the books and the model (``blend.live_fit``).

What the simulation keeps to:

- It runs inside prophecize's budget, 15 minutes at most on a heavy day: it simulates each
  game once a run and reads every offer of that game off the same draws.
- Anything it fits recurs inside ``reflect`` (nightly) or ``meditate`` (weekly), never as a
  manual step; a meditate output it reads on prod goes into ``scripts/sync_to_prod.sh``.
- A distribution it produces for the dashboard's deep dive lands as a snapshot column or file
  through ``prediction/persist.py``; the dashboard never computes it.
"""

import numpy as np
import pandas as pd

# What a scoring run stamps on each offer.
COLS: list[str] = ["Sim Prob"]


def stamp(offers: pd.DataFrame, scored_at: pd.Timestamp) -> pd.DataFrame:
    """``COLS`` for one scoring run's offers, on ``offers``' index.

    ``offers`` are a platform's scored records as ``blend.ev_stamp`` holds them, under
    history's column names; ``scored_at`` is the run's stamp. No game is simulated yet, so
    every offer reads NaN.
    """
    return pd.DataFrame(np.nan, index=offers.index, columns=COLS)
