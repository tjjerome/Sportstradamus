"""De-vigged two- and three-way game selections from The Odds API."""

from collections import defaultdict

from sportstradamus.game_lines import EARLY_WINDOWS
from sportstradamus.helpers.archive import Archive
from sportstradamus.helpers.distributions import no_vig_odds

FULL_GAME_MARKETS = ("h2h", "totals", "spreads")
_MARKETS = {"h2h": "moneyline", "totals": "total", "spreads": "spread"}
_WINDOWS = {"": "full", "h1": "1h", "p1": "1p", "1st_1_innings": "1i", "1st_5_innings": "f5"}


def event_game_markets(league: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Per-event extras in priority order, starting with each engine's early window."""
    from sportstradamus.simulation import LEAGUES

    alternate = ("alternate_totals", "alternate_spreads")
    periods = [
        suffix
        for suffix, window in _WINDOWS.items()
        if league in LEAGUES and window in EARLY_WINDOWS[league]
    ]
    early = tuple(
        f"{key}_{period}" for period in periods for key in (*FULL_GAME_MARKETS, "h2h_3_way")
    )
    return early, (*alternate, *(f"{key}_{period}" for period in periods for key in alternate))


def game_market_key(key: str) -> tuple[str, str, bool] | None:
    """Market, game window, and whether a draw is one of the market's outcomes."""
    key = key.removeprefix("alternate_")
    three_way = key.startswith("h2h_3_way")
    if three_way:
        key = key.replace("h2h_3_way", "h2h", 1)
    kind, _, part = key.partition("_")
    if kind in _MARKETS and part in _WINDOWS:
        return _MARKETS[kind], _WINDOWS[part], three_way
    return None


def _outcome_prices(
    market: dict, kind: str, sides: dict[str, str]
) -> dict[float, dict[str, float]]:
    by_line = defaultdict(dict)
    for option in market["outcomes"]:
        side = sides.get(option["name"])
        if side is None or option["price"] <= 1:
            continue
        point = 0 if kind == "moneyline" else option["point"]
        line = -point if kind == "spread" and side == "away" else point
        by_line[line][side] = float(option["price"])
    return by_line


def _prices(
    market: dict, kind: str, three_way: bool, game: dict
) -> dict[tuple[str, str], list[tuple[float, float]]]:
    sides = (
        {"Over": "over", "Under": "under"}
        if kind == "total"
        else {
            game["home_team"]: "home",
            game["away_team"]: "away",
        }
    )
    if three_way:
        sides["Draw"] = "draw"
    expected = tuple(sides.values())
    result = defaultdict(list)
    for line, posted in _outcome_prices(market, kind, sides).items():
        if posted.keys() != set(expected):
            continue
        rule = "loss" if three_way else "push"
        if three_way:
            raw = {side: 1 / price for side, price in posted.items()}
            total = sum(raw.values())
            for side, share in raw.items():
                result[side, rule].append((line, share / total))
                result[f"not_{side}", "win" if side != "draw" else "loss"].append(
                    (line, 1 - share / total)
                )
        else:
            for side, probability in zip(
                expected, no_vig_odds(*(posted[s] for s in expected)), strict=True
            ):
                result[side, rule].append((line, probability))
    return result


def archive_game_quotes(
    archive: Archive,
    game: dict,
    league: str,
    day: str,
    home: str,
    away: str,
    observed_at=None,
) -> None:
    """Write every complete book rung at the posted line and settlement window."""
    for book in game["bookmakers"]:
        for market in book["markets"]:
            spec = game_market_key(market["key"])
            if spec is None:
                continue
            kind, window, three_way = spec
            for (side, tie), rungs in _prices(market, kind, three_way, game).items():
                archive.add_game_ladder(
                    league,
                    kind,
                    window,
                    side,
                    tie,
                    day,
                    home,
                    away,
                    game["commence_time"],
                    book["key"],
                    rungs,
                    observed_at,
                )
