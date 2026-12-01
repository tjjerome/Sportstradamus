"""Prediction package: distributional scoring and parlay construction."""

from sportstradamus.prediction.cli import main
from sportstradamus.prediction.correlation import find_correlation
from sportstradamus.prediction.parlay import beam_search_parlays
from sportstradamus.prediction.persist import write_current_offers
from sportstradamus.prediction.scoring import process_offers

__all__ = [
    "beam_search_parlays",
    "find_correlation",
    "main",
    "process_offers",
    "write_current_offers",
]
