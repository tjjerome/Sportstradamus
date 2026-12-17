"""Score predicates shared by game offers, predictions, and settlement."""

from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import pandas as pd

GAME_FIELDS = {
    "game_id": "Game ID",
    "game_market": "Game Market",
    "game_window": "Game Window",
    "game_outcome": "Game Outcome",
    "game_tie": "Game Tie",
    "game_option_id": "Game Option ID",
    "commence": "Commence",
}

GAME_QUOTE_COLS = [
    "Platform Game ID",
    "Game Fair Prob",
    "Game Cost",
    "Game Return",
    "Game Quote At",
]
WINDOW_LABELS = {
    "full": "Full game",
    "1h": "First half",
    "1p": "First period",
    "1i": "First inning",
    "f5": "First five innings",
}
WINDOW_PREFIX = {"full": "", "1h": "First ", "1p": "First ", "1i": "First ", "f5": "F5 "}
EARLY_WINDOWS = {
    "NFL": {"1h"},
    "NBA": {"1h"},
    "WNBA": {"1h"},
    "NHL": {"1p"},
    "MLB": {"1i", "f5"},
}
LOSS, PUSH, WIN = -1, 0, 1
RESULT_NAMES = {LOSS: "loss", PUSH: "push", WIN: "win"}
_RESULT_CODES = {**{name: code for code, name in RESULT_NAMES.items()}, "half": PUSH}


def first_game_start(offers: pd.DataFrame) -> pd.Series:
    """First known kickoff of each league slate, indexed by league and date."""
    starts = pd.to_datetime(offers.reindex(columns=["Commence"])["Commence"], utc=True)
    return starts.groupby([offers["League"], offers["Date"]]).min()


def game_results(offer: Mapping, away_scores, home_scores) -> np.ndarray:
    """Return loss, push, or win for each pair of scores under the selection's rules."""
    away, home = np.asarray(away_scores), np.asarray(home_scores)
    market, side = offer["Game Market"], offer["Game Outcome"]
    margin = home - away
    if market == "moneyline" and side == "draw":
        return np.where(margin == 0, WIN, LOSS)
    if market == "moneyline" and side == "not_draw":
        return np.where(margin != 0, WIN, LOSS)

    if market == "total":
        delta = home + away - offer["Line"]
    elif market == "spread":
        delta = margin + offer["Line"]
    else:
        delta = margin
    if side in {"under", "away", "not_home"}:
        delta = -delta
    equality = _RESULT_CODES[offer["Game Tie"]]
    return np.select([delta > 0, delta < 0], [WIN, LOSS], default=equality)


def contract_ev(
    probability: float, push: float, cost: Decimal, proceeds: Decimal, tie: str
) -> Decimal:
    """Expected gross return per dollar using the non-push win probability."""
    return _expected_proceeds(probability, push, cost, proceeds, tie) / cost


def contract_edge(
    probability: float, push: float, cost: Decimal, proceeds: Decimal, tie: str
) -> Decimal:
    """Expected profit as a share of the winning payout."""
    return (_expected_proceeds(probability, push, cost, proceeds, tie) - cost) / proceeds


def _expected_proceeds(
    probability: float, push: float, cost: Decimal, proceeds: Decimal, tie: str
) -> Decimal:
    void = Decimal(str(push))
    refund = proceeds / Decimal(2) if tie == "half" else cost
    return (1 - void) * Decimal(str(probability)) * proceeds + void * refund


def contract_profit(cost: Decimal, proceeds: Decimal, outcome: str) -> Decimal:
    """Settled profit per unit paid for a game selection."""
    gross = {
        "win": proceeds,
        "loss": Decimal(0),
        "half": proceeds / Decimal(2),
        "push": cost,
    }
    return (gross[outcome] - cost) / cost
