"""Game-selection records in the shape the apps post them."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from math import isfinite, nan

from sportstradamus.game_lines import EARLY_WINDOWS
from sportstradamus.helpers.text import team_code

# An app's posted price is perishable: it is usable for the board run that read it.
GAME_QUOTE_MAX_AGE = timedelta(minutes=15)
_QUOTE_FIELDS = (
    "League",
    "Team",
    "Opponent",
    "Date",
    "Commence",
    "Game Market",
    "Game Window",
    "Game Outcome",
    "Game Tie",
    "Line",
    "Platform Game ID",
    "Game Option ID",
)
_OUTCOMES = {
    "total": {"over", "under"},
    "spread": {"home", "away"},
    "moneyline": {"home", "away", "draw", "not_home", "not_away", "not_draw"},
}


def game_offer(selection: Mapping) -> dict:
    """A game's posted outcome, in the shared scoring record's raw-offer shape."""
    league = selection["League"]
    home = team_code(league, selection["Team"])
    away = team_code(league, selection["Opponent"])
    market = selection["Game Market"]
    window = selection["Game Window"]
    line = float(selection["Line"])
    outcome = selection["Game Outcome"]
    tie = selection["Game Tie"]
    if not all(
        (
            home,
            away,
            home != away,
            window in EARLY_WINDOWS[league] | {"full"},
            outcome in _OUTCOMES[market],
            tie in {"win", "loss", "push", "half"},
            isfinite(line),
            not (market == "moneyline" and line != 0),
        )
    ):
        raise ValueError("Unavailable game selection")
    return {
        **{column: selection[column] for column in _QUOTE_FIELDS},
        "Market": f"{window} {market} {outcome} {tie}",
        "Market Level": market_level(market),
        "Player": home,
        "Team": home,
        "Opponent": away,
        "Commence": _instant(selection["Commence"]).isoformat(),
        "Line": line,
        "Game Fair Prob": selection.get("Game Fair Prob", nan),
        "Game Combinable": selection.get("Game Combinable", True),
        "Boost_Over": 0.0,
        "Boost_Under": 0.0,
    }


def market_level(game_market: str) -> str:
    """A total backs neither team (a game line); a spread or moneyline backs one (a matchup)."""
    return "game" if game_market == "total" else "matchup"


def _instant(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("Start times require a UTC offset")
    return instant.astimezone(UTC)
