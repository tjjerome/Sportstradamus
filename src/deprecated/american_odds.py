# ARCHIVED 2026-11-28 from src/sportstradamus/helpers/distributions.py
# Reason: American-odds conversions with no caller. no_vig_odds used odds_to_prob for any
#         price of 100 or more, which misread long decimal prices; every caller holds
#         decimal prices, so it now reads them as such. prob_to_odds had no caller before.
# Last live SHA: a0ff9581
# Original imports (now unresolved here):
#   import numpy as np


def odds_to_prob(odds):
    """Convert American odds to an implied probability."""
    if odds > 0:
        return 100 / (odds + 100)
    odds = -odds
    return odds / (odds + 100)


def prob_to_odds(p):
    """Convert a probability to American odds (integer-rounded)."""
    if p < 0.5:
        return int(np.round((1 - p) / p * 100))
    return int(np.round((p / (1 - p)) * -100))
