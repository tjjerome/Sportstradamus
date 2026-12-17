"""App-independent forecast scores and pooled weekly return replays."""

from datetime import date
from decimal import Decimal
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import t

from sportstradamus.blend.game_validation import game_replay_windows
from sportstradamus.blend.pillar_scores import PILLARS
from sportstradamus.game_lines import contract_edge, contract_profit
from sportstradamus.helpers import archive_market
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION

_MARKET = ["League", "Date", "Subject", "Window", "Market"]
_EVENT = [*_MARKET, "Line", "Side"]
# Each priced market counts once toward the decile, even with no positive edge.
_DECILES = 10
# The shorter replay requires weaker evidence of positive returns.
_ROI_TARGET = {"14d": 0.60, "3mo": 0.90}
# Reuse the release replay's date draws so paired forecasts have comparable 90% intervals.
_REPLAY_SEED = 20261217
_BOOTSTRAPS = 5000
_BRIER_BOUNDS = (0.05, 0.95)
# Alternating short and long horizons generally share date counts across adjacent markets.
_DATE_CACHE = 4
SCORE_COLS = [
    "Platform",
    "League",
    "Window",
    "Market",
    "Price Source",
    "Pillar",
    "Horizon",
    "First Date",
    "Last Date",
    "Slates",
    "Lines",
    "Dates",
    "Brier",
    "Brier Low",
    "Brier High",
    "Priced Lines",
    "Priced Markets",
    "Wagers",
    "Wager Dates",
    "Wager Weeks",
    "Pending",
    "ROI",
    "ROI Low",
    "ROI High",
    "ROI Confidence",
    "ROI Target",
]


def prop_price_scorecard(settled: pd.DataFrame, as_of: date | pd.Timestamp) -> pd.DataFrame:
    """Replay posted player sides from realized.settled_offers at its full decimal payouts.

    As in pillar_scores, player forecasts are conditional on decisive outcomes.
    Freeze the first scored probability for each posted side across platforms.
    """
    pillars = {
        pillar: PILLARS[pillar][0]
        for pillar in ("Model", "Simulation")
        if PILLARS[pillar][0] in settled
    }
    if not pillars or settled.empty:
        return pd.DataFrame(columns=SCORE_COLS)
    in_window = pd.to_datetime(settled["Date"]).between(
        *game_replay_windows(as_of)["3mo"], inclusive="left"
    )
    if "Game Market" in settled:
        in_window &= settled["Game Market"].isna()
    props = settled.loc[in_window]
    if props.empty:
        return pd.DataFrame(columns=SCORE_COLS)
    if "Scored At" in props:
        props = props.sort_values("Scored At", kind="stable")
    props = props.rename(columns={"Player": "Subject", "Bet": "Side"})
    props["Market"] = list(map(archive_market, props["League"], props["Market"]))
    props = props.assign(
        Window="full",
        Option=props["Subject"].str.cat(props[["Market", "Line", "Side"]].astype(str), sep="|"),
        Cost=Decimal(1),
        Proceeds=props["Payout"].astype("string").map(Decimal, na_action="ignore"),
        Push=0.0,
        Tie="push",
        Settlement=np.where(props["Hit"], "win", "loss"),
    )
    if "Model" in pillars:
        props.loc[props["Model Version"].eq(BOOK_FALLBACK_VERSION), pillars["Model"]] = np.nan
    board = props.melt(
        id_vars=[
            *_EVENT,
            "Hit",
            "Platform",
            "Option",
            "Cost",
            "Proceeds",
            "Push",
            "Tie",
            "Settlement",
        ],
        value_vars=pillars.values(),
        var_name="Pillar",
        value_name="Probability",
    ).dropna(subset=["Probability"])
    board["Pillar"] = board["Pillar"].map({col: pillar for pillar, col in pillars.items()})
    board["Probability"] = board.groupby(["Pillar", *_EVENT])["Probability"].transform("first")
    return replay_scorecard(board, board, as_of)


def replay_scorecard(
    forecasts: pd.DataFrame, prices: pd.DataFrame, as_of: date | pd.Timestamp
) -> pd.DataFrame:
    """Replay a pregame board, keeping each sporting side's first forecast across apps.

    Both tables carry League, Date, Subject (game ID or player), Window, Market, Pillar
    and Probability. Forecasts carry Line, Side, Hit and the outright win probability.
    Prices carry Platform, Option, Cost and Proceeds (Decimal), Tie, Push, Settlement
    and the contract's conditional probability. A missing settlement keeps its selected
    week pending. An empty prices table grades accuracy alone.

    Brier bounds are central 90% intervals from 5,000 whole-date resamples. ROI
    bounds are one-sided at each horizon's target, clustered by wager date.
    """
    windows = game_replay_windows(as_of)
    scores = []
    for board, source in ((forecasts, "Published forecast"), (prices, "Pooled prices")):
        if board.empty:
            continue
        board = board.dropna(subset=["Probability"])
        if source == "Published forecast":
            board = board.drop_duplicates(["Pillar", *_EVENT])
        else:
            board = _price_edges(board)
        board = board.assign(_date=pd.to_datetime(board["Date"]))
        for group, rows in _score_groups(board):
            for horizon, dates in windows.items():
                sample = rows.loc[rows["_date"].between(*dates, inclusive="left")]
                if sample.empty:
                    continue
                metrics = (
                    _brier(sample) if source == "Published forecast" else _roi(sample, horizon)
                )
                scores.append(
                    group
                    | {
                        "Price Source": source,
                        "Horizon": horizon,
                        "First Date": sample["Date"].min(),
                        "Last Date": sample["Date"].max(),
                        "Slates": sample["_date"].nunique(),
                    }
                    | metrics
                )
    return pd.DataFrame(scores, columns=SCORE_COLS).assign(Platform="All apps")


def _score_groups(board):
    # Preserve the original market identity when ranking pooled windows or leagues.
    pool = board["Pool"].fillna(board["League"]) if "Pool" in board else board["League"]
    for (pillar, league), rows in board.groupby(["Pillar", pool]):
        windows = list(rows.groupby("Window"))
        if len(windows) > 1:
            windows.append(("all", rows))
        for window, part in windows:
            group = {"League": league, "Pillar": pillar, "Window": window}
            yield group | {"Market": "all"}, part
            for market, offers in part.groupby("Market"):
                yield group | {"Market": market}, offers


@lru_cache(maxsize=_DATE_CACHE)
def _date_draws(days):
    # Multiplicities avoid rebuilding the entire board on every draw.
    rng = np.random.default_rng(_REPLAY_SEED)
    return rng.multinomial(days, np.full(days, 1 / days), size=_BOOTSTRAPS)


def _brier(rows):
    binary = rows.dropna(subset=["Hit"])
    loss = binary["Probability"].sub(binary["Hit"].astype(float)).pow(2)
    daily = loss.groupby(binary["_date"]).agg(["sum", "count"])
    low, high = np.nan, np.nan
    if len(daily) > 1:
        totals = _date_draws(len(daily)) @ daily.to_numpy()
        low, high = np.quantile(totals[:, 0] / totals[:, 1], _BRIER_BOUNDS)
    return {
        "Lines": len(binary),
        "Dates": len(daily),
        "Brier": loss.mean(),
        "Brier Low": low,
        "Brier High": high,
    }


def _price_edges(prices):
    priced = prices.dropna(subset=["Push", "Cost", "Proceeds"])
    fields = ["Probability", "Push", "Cost", "Proceeds", "Tie"]
    return priced.assign(
        Edge=[
            contract_edge(*contract)
            for contract in priced[fields].itertuples(index=False, name=None)
        ]
    )


def weekly_edges(prices: pd.DataFrame) -> pd.DataFrame:
    """Rank a single pillar's board by Edge across apps, sides and alternate lines.

    Each League, Date, Subject, Window and Market gets one slot before cutting the
    weekly top decile. Option and Platform break ties deterministically.
    """
    priced = (
        prices.dropna(subset=["Edge"])
        .sort_values(["Edge", "Option", "Platform"], ascending=[False, True, True], kind="stable")
        .drop_duplicates(_MARKET)
    )
    priced["Week"] = pd.to_datetime(priced["Date"]).dt.to_period("W-SUN").dt.start_time
    weekly = priced.groupby("Week", sort=False)
    # A zero-based rank keeps the last spot when the board size isn't divisible by ten.
    selected = weekly.cumcount() * _DECILES < weekly["Edge"].transform("size")
    return priced.loc[selected & priced["Edge"].gt(0)]


def _roi(rows, horizon):
    bets = weekly_edges(rows)
    complete = bets["Settlement"].notna().groupby(bets["Week"]).transform("all")
    resolved = bets.loc[complete]
    returns = [
        contract_profit(*contract)
        for contract in resolved[["Cost", "Proceeds", "Settlement"]].itertuples(
            index=False, name=None
        )
    ]
    low, high, confidence = _return_evidence(
        np.asarray(returns, dtype=float), resolved["_date"].to_numpy(), horizon
    )
    return {
        "Priced Lines": len(rows),
        "Priced Markets": len(rows.drop_duplicates(_MARKET)),
        "Wagers": len(resolved),
        "Wager Dates": resolved["_date"].nunique(),
        "Wager Weeks": resolved["Week"].nunique(),
        "Pending": len(bets) - len(resolved),
        "ROI": float(sum(returns) / len(returns)) if returns else float("nan"),
        "ROI Low": low,
        "ROI High": high,
        "ROI Confidence": confidence,
        "ROI Target": _ROI_TARGET[horizon],
    }


def _return_evidence(
    returns: np.ndarray, dates: np.ndarray, horizon: str
) -> tuple[float, float, float]:
    """Return one-sided t bounds and confidence of positive ROI, clustered by game date."""
    codes, active = pd.factorize(dates)
    n_dates = len(active)
    if n_dates < 2:
        return np.nan, np.nan, np.nan
    mean = returns.mean()
    # Each date contributes the sum of its residuals to preserve equal wager weights.
    residuals = np.bincount(codes, weights=returns - mean)
    error = np.linalg.norm(residuals) * np.sqrt(n_dates / (n_dates - 1)) / len(returns)
    if np.isclose(error, 0):
        return np.nan, np.nan, np.nan
    radius = t.ppf(_ROI_TARGET[horizon], n_dates - 1) * error
    confidence = t.cdf(mean / error, n_dates - 1)
    return float(mean - radius), float(mean + radius), float(confidence)
