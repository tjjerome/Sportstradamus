"""Pregame Prediction Picks outcomes in Underdog's lobby."""

from math import nan

from sportstradamus.books.game_quotes import game_offer
from sportstradamus.game_lines import EARLY_WINDOWS

_FULL = {"moneyline": "moneyline", "spread": "spread", "points": "total"}
_WINDOWS = {
    "NFL": {"period_1_2": "1h"},
    "NBA": {"nba_1h": "1h", "nba_1st_half": "1h", "period_1_2": "1h"},
    "WNBA": {"1h": "1h", "wnba_1h": "1h", "wnba_1st_half": "1h", "period_1_2": "1h"},
    "NHL": {"nhl_1p": "1p", "period_1": "1p"},
    "MLB": {"mlb_first_1_inning": "1i", "mlb_first_5_inning": "f5"},
}
_PARTIAL_MARKETS = {**_FULL, "total": "total"}
_FIRST_INNING_RUNS = {"first_inning_runs", "mlb_first_inning_runs"}
_CHOICES = {
    "home": "home",
    "away": "away",
    "draw": "draw",
    "higher": "over",
    "lower": "under",
    "yes": "over",
    "no": "under",
}
_PROVIDERS = {"udx", "kalshi", "nadex"}


def _market(league: str, slug: str) -> tuple[str, str] | None:
    if slug in _FULL:
        return "full", _FULL[slug]
    if league == "MLB" and slug in _FIRST_INNING_RUNS:
        return "1i", "total"
    if league == "WNBA" and slug == "1h_total_points":
        return "1h", "total"
    prefix, _, kind = slug.rpartition("_")
    if prefix in _WINDOWS[league] and kind in _PARTIAL_MARKETS:
        return _WINDOWS[league][prefix], _PARTIAL_MARKETS[kind]
    return None


def _tie_rule(base: dict, outcomes: set[str]) -> str:
    if base["Game Market"] != "moneyline":
        return "push"
    if "draw" in outcomes or base["League"] not in {"NBA", "NFL", "WNBA"}:
        return "loss"
    window = base["Game Window"]
    return "half" if window == "1h" or (base["League"] == "NFL" and window == "full") else "loss"


def _fair_prices(options: list[dict], outcomes: set[str]) -> dict[str, float]:
    raw = {
        _CHOICES[option["choice"]]: float(option["raw_probability"])
        for option in options
        if option["choice"] in _CHOICES
        and option.get("status", "active") == "active"
        and option.get("raw_probability")
    }
    complete = {"home", "away"} if "home" in outcomes else {"over", "under"}
    if "draw" in outcomes:
        complete.add("draw")
    if raw.keys() != complete or any(not 0 < price < 1 for price in raw.values()):
        return {}
    total = sum(raw.values())
    return {side: price / total for side, price in raw.items()}


def _selections(base: dict, options: list[dict]) -> list[dict]:
    allowed = {"over", "under"} if base["Game Market"] == "total" else {"home", "away", "draw"}
    outcomes = {_CHOICES.get(option["choice"]) for option in options}
    if not outcomes <= allowed:
        return []
    fair = _fair_prices(options, outcomes)
    tie = _tie_rule(base, outcomes)
    return [
        game_offer(
            {
                **base,
                "Game Outcome": _CHOICES[option["choice"]],
                "Game Tie": tie,
                "Game Option ID": option["id"],
                "Game Fair Prob": fair.get(_CHOICES[option["choice"]], nan),
                "Game Combinable": option.get("rfq_combinable", True),
            }
        )
        | {"Game Display Payout": option.get("decimal_price")}
        for option in options
        if option.get("status", "active") == "active"
    ]


def game_contracts(line: dict, game: dict, appearance: dict, slug: str) -> list[dict] | None:
    """Recognize a match contract, preserving every available outcome and its identity."""
    league = game["League"]
    if not all(
        (
            appearance["type"] == "Match",
            league in EARLY_WINDOWS,
            line.get("provider_id") in _PROVIDERS,
        )
    ):
        return None
    display = line["over_under"]["appearance_stat"]["display_stat"].casefold()
    first_inning_runs = league == "MLB" and display == "runs 1st inning"
    contract = ("1i", "total") if first_inning_runs else _market(league, slug)
    if not all((contract, game["Home"], game["Away"])):
        return []
    window, market = contract
    value = line["stat_value"]
    if market == "moneyline":
        value = 0
    elif (value, window, market) == (None, "1i", "total"):
        value = 0.5
    if value is None:
        return []
    return _selections(
        {
            "League": league,
            "Team": game["Home"],
            "Opponent": game["Away"],
            "Date": game["Date"],
            "Commence": game["Commence"],
            "Game Market": market,
            "Game Window": window,
            "Line": value,
            "Platform Game ID": str(appearance["match_id"]),
        },
        line["options"],
    )


def alternate_game_contracts(base: dict, projection: dict) -> list[dict]:
    """Each posted side of a game total or spread at an alternate threshold."""
    return _selections({**base, "Line": projection["stat_value"]}, projection["options"])
