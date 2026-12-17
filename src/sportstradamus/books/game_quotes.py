"""Game-selection records and quotes captured from the apps' order previews."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import chain
from math import isfinite, nan
from pathlib import Path

import pandas as pd

from sportstradamus.game_lines import EARLY_WINDOWS, first_game_start
from sportstradamus.helpers.io import _atomic_write_json, _read_json
from sportstradamus.helpers.locks import file_lock
from sportstradamus.helpers.text import team_code
from sportstradamus.history_schema import HISTORY_RETENTION_DAYS

# An app order preview is a perishable price. It is usable for the immediate board run.
GAME_QUOTE_MAX_AGE = timedelta(minutes=15)
# A several-second dashboard retry can outlast a competing atomic write.
_QUOTE_LOCK_WAIT_S = 5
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
        "Market Level": "game" if market == "total" else "matchup",
        "Player": home,
        "Team": home,
        "Opponent": away,
        "Commence": _instant(selection["Commence"]).isoformat(),
        "Line": line,
        "Game Fair Prob": selection.get("Game Fair Prob", nan),
        "Game Combinable": selection.get("Game Combinable", True),
        "Game Cost": nan,
        "Game Return": nan,
        "Boost_Over": 0.0,
        "Boost_Under": 0.0,
    }


def _quote_key(offer: Mapping) -> tuple:
    return tuple(offer[field] for field in _QUOTE_FIELDS)


def _instant(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("Quote and start times require a UTC offset")
    return instant.astimezone(UTC)


def write_game_quote(
    path: Path,
    platform: str,
    selection: Mapping,
    *,
    cost: Decimal,
    payout: Decimal,
    quoted_at: datetime,
) -> None:
    """Store a verified all-in price and winning settlement for a posted app selection."""
    offer = game_offer(selection)
    quote_time = _instant(quoted_at.isoformat())
    if (
        not all(
            (
                platform in {"Underdog", "Sleeper"},
                offer["Game Option ID"],
                offer["Platform Game ID"],
                cost.is_finite(),
                payout.is_finite(),
                quote_time < _instant(offer["Commence"]),
            )
        )
        or min(cost, payout) <= 0
    ):
        raise ValueError("Invalid game quote")
    row = {field: offer[field] for field in _QUOTE_FIELDS}
    row.update(
        Platform=platform, Cost=str(cost), Return=str(payout), QuotedAt=quote_time.isoformat()
    )
    fair = offer["Game Fair Prob"]
    if isfinite(fair):
        if not 0 < fair < 1:
            raise ValueError("A fair probability must be between zero and one")
        row["Game Fair Prob"] = fair
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(
        str(path.with_suffix(".lock")),
        timeout_s=_QUOTE_LOCK_WAIT_S,
        label="game quotes",
        contention_hint="Save the preview again after the other write completes.",
    ):
        old = _read_json(path, [])
        key = _quote_key(row)
        cutoff = quote_time - timedelta(days=HISTORY_RETENTION_DAYS)
        retained = [
            quote
            for quote in old
            if _instant(quote["Commence"]) > cutoff
            and (quote["Platform"], _quote_key(quote), quote["QuotedAt"])
            != (platform, key, row["QuotedAt"])
        ]
        _atomic_write_json([*retained, row], path)


def attach_history_quotes(
    history: pd.DataFrame, path: Path, *, slate_starts: pd.Series | None = None
) -> pd.DataFrame:
    """Match forecasts to previews before the effective starts indexed by league and date."""
    if "Game Market" not in history:
        return history
    quotes = _read_json(path, [])
    if not quotes:
        return history

    captured = defaultdict(list)
    for quote in quotes:
        captured[quote["Platform"], *_quote_key(quote)].append(quote)
    starts = slate_starts
    if starts is None:
        starts = first_game_start(history.loc[history["Game Market"].notna()])
    posted = history["Game Option ID"].isin({quote["Game Option ID"] for quote in quotes})
    updates = {}
    for index, row in history.loc[posted & history["Commence"].fillna("").ne("")].iterrows():
        offer = row.to_dict()
        offer["Commence"] = _instant(offer["Commence"]).isoformat()
        start = starts.loc[offer["League"], offer["Date"]]
        prior = pd.Timestamp(pd.to_datetime(offer["Game Quote At"], utc=True))
        published_at = pd.Timestamp(pd.to_datetime(offer["Game Published At"], utc=True))
        candidates = (
            (_instant(quote["QuotedAt"]), quote)
            for quote in captured.get((offer["Platform"], *_quote_key(offer)), ())
        )
        latest = max(
            (pair for pair in candidates if published_at <= pair[0] < start),
            key=lambda pair: pair[0],
            default=None,
        )
        if latest is None:
            continue
        quoted_at, quote = latest
        if quoted_at <= prior < start:
            continue
        _apply_preview(offer, quote, quoted_at)
        updates[index] = {
            "Game Fair Prob": offer["Game Fair Prob"],
            "Game Quote At": offer["Game Quote At"],
            "Game Cost": str(offer["Game Cost"]),
            "Game Return": str(offer["Game Return"]),
            "Boost": offer["Boost_Over"],
            "Payout Over": offer["Boost_Over"],
        }
    if not updates:
        return history
    attached = pd.DataFrame.from_dict(updates, orient="index")
    result = history.astype(dict.fromkeys(("Game Cost", "Game Return", "Game Quote At"), object))
    result.loc[attached.index, attached.columns] = attached
    return result


def merge_game_quotes(
    offers: dict, platform: str, path: Path, scored_at: datetime | None = None
) -> dict:
    """Attach a recent preview to its exact offer and include manually captured selections."""
    at = scored_at or datetime.now(UTC)
    at = at.replace(tzinfo=at.tzinfo or UTC)
    posted = {
        _quote_key(offer): offer
        for markets in offers.values()
        for offer in chain.from_iterable(markets.values())
        if "Game Option ID" in offer
    }
    for key, (as_of, quote) in _open_quotes(path, platform, at).items():
        captured_offer = game_offer(quote)
        offer = posted.get(key)
        if offer is None:
            # Underdog publishes its available options. An earlier preview cannot revive a
            # line it has since suspended, repriced, or withdrawn.
            if platform == "Underdog":
                continue
            offer = captured_offer
            offers.setdefault(offer["League"], {}).setdefault(offer["Market"], []).append(offer)
        if at - as_of <= GAME_QUOTE_MAX_AGE:
            _apply_preview(offer, quote, as_of)
    return offers


def _open_quotes(path: Path, platform: str, at: datetime) -> dict[tuple, tuple[datetime, dict]]:
    latest = {}
    for quote in _read_json(path, []):
        if quote["Platform"] != platform:
            continue
        instant = _instant(quote["QuotedAt"])
        if instant <= at < _instant(quote["Commence"]):
            key = _quote_key(quote)
            if key not in latest or instant > latest[key][0]:
                latest[key] = (instant, quote)
    return latest


def _apply_preview(offer, quote, as_of):
    cost, payout = Decimal(quote["Cost"]), Decimal(quote["Return"])
    fair = quote.get("Game Fair Prob", offer["Game Fair Prob"])
    if not isfinite(fair) and cost < payout:
        fair = float(cost / payout)
    offer.update(
        {
            "Game Cost": cost,
            "Game Return": payout,
            "Game Quote At": as_of.isoformat(),
            "Game Fair Prob": fair,
            "Boost_Over": float(payout / cost),
        }
    )
