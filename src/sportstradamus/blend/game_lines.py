"""Read sportsbook, model, and coherent fitted prices for game selections."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

from sportstradamus import simulation
from sportstradamus.blend import live_fit
from sportstradamus.game_lines import (
    EARLY_WINDOWS,
    PUSH,
    WIN,
    WINDOW_PREFIX,
    contract_ev,
    game_results,
)
from sportstradamus.helpers.plain_log import logger
from sportstradamus.model.game_line_model import ScoreDistribution, model_distributions
from sportstradamus.simulation import snapshot
from sportstradamus.simulation.anchor import even_line, weighed_counts
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_scores import lineup_games

_GAME_KEYS = ["League", "Game ID"]
# Mild shrinkage avoids replacing the underlying score shape to meet conflicting app targets.
_TILT_PRIOR = 0.01
# Five standardized features suffice to move total, margin, spread, and tie mass.
_TILT_LIMIT = 2.0
_SCORE_COLS = [*live_fit.SCORE_COLS, "Fit Mean", "Fit Median", "Push Prob"]
SIM_PUSH_COL = "Game Sim Push Prob"
FORECAST_COLS = [
    *snapshot.COLUMNS,
    "Commence",
    "Game ID",
    "Sim Available",
    "Forecast Source",
    "Spread",
    "First Spread",
    "F5 Spread",
    "F5 Away Score",
    "F5 Home Score",
    "F5 Home Win",
    "F5 Tie",
    "F5 Total",
    *(f"F5 {line} {part}" for line in snapshot.LINES for part in ("Values", "Mass")),
]


@dataclass
class _Run:
    models: dict[tuple[str, str], tuple[str, ScoreDistribution]] = field(default_factory=dict)
    forecasts: list[dict] = field(default_factory=list)


@lru_cache(maxsize=1)
def _run(scored_at: pd.Timestamp) -> _Run:
    return _Run()


def model_prices(
    offers: pd.DataFrame, stats: Mapping[str, Stats], scored_at: pd.Timestamp
) -> pd.DataFrame:
    """Independent full-game model probabilities used by the same EV fit as player offers."""
    prices = pd.DataFrame(
        {
            "Win Prob": np.nan,
            "Model Version": None,
            "Projection": np.nan,
            "Game Model Push Prob": np.nan,
        },
        index=offers.index,
    )
    state = _run(scored_at)
    for league, rows in offers.groupby("League"):
        if league not in stats:
            continue
        _remember_models(scored_at, stats[league], rows)
        for index, row in rows[rows["Game Window"].eq("full")].iterrows():
            fitted = state.models.get((league, row["Game ID"]))
            if fitted is not None:
                version, dist = fitted
                dist = (dist.by_market or {}).get(row["Game Market"], dist)
                prob, push = _chances(row, dist.scores, dist.weights)
                prices.loc[index] = (prob, version, dist.weights @ _values(row, dist.scores), push)
    return prices


def _remember_models(scored_at: pd.Timestamp, stats: Stats, rows: pd.DataFrame) -> None:
    models = _run(scored_at).models
    league = stats.league
    schedule = (
        rows.reindex(columns=["Date", "Game ID", "Team", "Opponent", "Commence"])
        .drop_duplicates("Game ID")
        .rename(columns={"Date": "date", "Game ID": "game_id", "Team": "home", "Opponent": "away"})
    )
    schedule["date"] = pd.to_datetime(schedule["date"]).dt.as_unit("ns").dt.normalize()
    unseen = schedule[~schedule["game_id"].map(lambda game: (league, game) in models)]
    if not unseen.empty:
        version, predictions = model_distributions(stats, unseen, scored_at)
        models.update({(league, key): (version, dist) for key, dist in predictions.items()})


def _unposted_games(
    stats: Mapping[str, Stats], scored_at: pd.Timestamp, posted: set[tuple[str, str]]
) -> list[dict]:
    forecasts = []
    for league, league_stats in stats.items():
        fixtures = _unposted_fixtures(league_stats, scored_at, posted)
        if not fixtures:
            continue
        _remember_models(scored_at, league_stats, pd.DataFrame(fixtures))
        for row in fixtures:
            simulated = simulation.game_draws(scored_at, league, row["Game ID"])
            model = _run(scored_at).models.get((league, row["Game ID"]))
            if simulated is not None or model is not None:
                scores, weights = _read_scores(row, simulated, model)
                forecasts.append(_forecast_row(row, scores, weights, simulated))
    return forecasts


def _unposted_fixtures(stats, scored_at, posted):
    league = stats.league
    fixtures = []
    for (day, home, away), games in lineup_games(stats).items():
        for game_id, commence in games:
            if (league, game_id) in posted or (league, f"{day}/{away}@{home}") in posted:
                continue
            if commence and pd.to_datetime(commence, utc=True).tz_localize(None) <= scored_at:
                continue
            if not commence and day < str(simulation.game_day(scored_at).date()):
                continue
            fixtures.append(
                {
                    "League": league,
                    "Date": day,
                    "Team": home,
                    "Opponent": away,
                    "Game ID": game_id,
                    "Commence": commence,
                }
            )
    return fixtures


def _read_scores(row, simulated, model) -> tuple[dict, np.ndarray]:
    if simulated is None:
        return {"full": model[1].scores}, model[1].weights
    draws = simulated.draws
    scores = {}
    for window in sorted({"full", *EARLY_WINDOWS[row["League"]]}):
        score = draws.scores(window)
        if score is not None:
            scores[window] = score if draws.teams[1] == row["Team"] else score[:, ::-1]
    return scores, simulated.weights


def _values(row, scores: np.ndarray) -> np.ndarray:
    return scores.sum(axis=1) if row["Game Market"] == "total" else scores[:, 1] - scores[:, 0]


def _chances(row, scores: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    result = game_results(row, *scores.T)
    push = weights @ (result == PUSH)
    won = weights @ (result == WIN)
    return (np.nan if push >= 1 else float(won / (1 - push))), float(push)


def _tilt(scores: np.ndarray, weights: np.ndarray, offers: pd.DataFrame) -> np.ndarray:
    if offers.empty:
        return weights
    total = scores.sum(axis=1)
    margin = scores[:, 1] - scores[:, 0]
    values = np.column_stack((total, margin, total**2, margin**2, margin == 0))
    centered = values - weights @ values
    scale = np.sqrt(weights @ centered**2)
    features = centered[:, scale > 0] / scale[scale > 0]
    if not features.size:
        return weights
    results = np.stack([game_results(row, *scores.T) for row in offers.to_dict("records")])
    targets = offers["Offer Fit Prob"].to_numpy(float)
    # Exact constraints are often incompatible across alternate lines; minimize squared residuals.
    residuals = (results == WIN) - targets[:, None] * (results != PUSH)
    base = np.log(weights, where=weights > 0, out=np.full_like(weights, -np.inf))

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        mass = softmax(base + features @ coef)
        gap = residuals @ mass
        gradient = residuals @ (mass[:, None] * (features - mass @ features))
        loss = np.mean(gap**2) + _TILT_PRIOR * np.sum(coef**2)
        return loss, 2 * (gap @ gradient / len(gap) + _TILT_PRIOR * coef)

    fitted = minimize(
        objective,
        np.zeros(features.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-_TILT_LIMIT, _TILT_LIMIT)] * features.shape[1],
    )
    if not fitted.success:
        game = offers.iloc[0]
        logger.warning(
            f"{game['League']} {game['Game ID']}: game-line tilt failed ({fitted.message}); "
            "pricing off the untilted scores"
        )
        return weights
    return softmax(base + features @ fitted.x)


def _forecast_row(row, score_by_window, weights, simulated) -> dict:
    game = {
        "League": row["League"],
        "Date": row["Date"],
        "Game": "/".join(sorted((row["Team"], row["Opponent"]))),
        "Away": row["Opponent"],
        "Home": row["Team"],
        "Game ID": row["Game ID"],
        "Commence": row.get("Commence"),
        "Sim Available": simulated is not None,
        "Forecast Source": "Fitted forecast" if simulated is not None else "Full-game forecast",
    }
    if simulated is not None and simulated.book is not None:
        book = simulated.book if simulated.draws.teams[1] == row["Team"] else simulated.book[::-1]
        game.update(zip(("Book Away", "Book Home"), book, strict=True))
    for window, scores in score_by_window.items():
        prefix = WINDOW_PREFIX[window]
        margin = scores[:, 1] - scores[:, 0]
        game.update(
            {
                f"{prefix}Away Score": weights @ scores[:, 0],
                f"{prefix}Home Score": weights @ scores[:, 1],
                f"{prefix}Home Win": weights @ (margin > 0),
                f"{prefix}Tie": weights @ (margin == 0),
                f"{prefix}Total": even_line(scores.sum(axis=1), weights),
                f"{prefix}Spread": -even_line(margin, weights),
            }
        )
        for line, opposing_scores in snapshot.LINES.items():
            values, mass = weighed_counts(scores @ opposing_scores, weights)
            game.update({f"{prefix}{line} Values": values, f"{prefix}{line} Mass": mass})
    return game


def _book_forecast(rows: pd.DataFrame) -> dict | None:
    quotes = rows[rows["Game Window"].eq("full")].dropna(subset=["Book Prob"])
    if quotes.empty:
        return None
    line = quotes.loc[(quotes["Book Prob"] - 0.5).abs().sort_values().index]
    numbers = line.drop_duplicates("Game Market").set_index("Game Market")["Line"]
    money = line.loc[line["Game Market"].eq("moneyline") & line["Game Outcome"].eq("home")]
    first = rows.iloc[0]
    home, away = first["Team"], first["Opponent"]
    return {
        "League": first["League"],
        "Date": first["Date"],
        "Game": "/".join(sorted((home, away))),
        "Away": away,
        "Home": home,
        "Game ID": first["Game ID"],
        "Commence": first.get("Commence"),
        "Sim Available": False,
        "Forecast Source": "Sportsbook consensus",
        "Total": numbers.get("total", np.nan),
        "Spread": numbers.get("spread", np.nan),
        "Home Win": money["Book Prob"].iloc[0] if not money.empty else np.nan,
    }


def reprice(
    offers: pd.DataFrame,
    table: pd.DataFrame,
    scored_at: pd.Timestamp,
    *,
    stats: Mapping[str, Stats] | None = None,
) -> pd.DataFrame:
    """Reconcile each game's prices and publish fair lines for known scheduled games."""
    # style: allow-complexity — the game pass reconciles offered and unposted forecasts.
    state = _run(scored_at)
    priced = pd.DataFrame(np.nan, index=offers.index, columns=[*_SCORE_COLS, SIM_PUSH_COL])
    priced["Game Validated"] = False
    if offers.empty:
        state.forecasts = _unposted_games(stats or {}, scored_at, set())
        return priced

    eligible = pd.Series(False, index=offers.index)
    validated = eligible.copy()
    for mask, fitted in live_fit.strata(offers, table):
        combined = [fitted.w_book, fitted.w_model, fitted.w_sim]
        eligible.loc[mask] = np.any(np.isfinite(combined))
        validated.loc[mask] = fitted.game_validated == 1
    grouped = offers.groupby(_GAME_KEYS)
    forecast_rows = _unposted_games(stats or {}, scored_at, set(grouped.groups))
    for (league, game_id), rows in grouped:
        simulated = simulation.game_draws(scored_at, league, game_id)
        model = state.models.get((league, game_id))
        if simulated is None and model is None:
            priced.loc[rows.index, ["Fit Prob", "Fit Prob Low", "EV"]] = [
                _fair_price(row, 0.0) for _, row in rows.iterrows()
            ]
            book = _book_forecast(rows)
            if book is not None:
                forecast_rows.append(book)
            continue
        first = rows.iloc[0]
        scores, base_weights = _read_scores(first, simulated, model)
        full = (
            rows["Game Window"].eq("full") & eligible[rows.index] & rows["Offer Fit Prob"].notna()
        )
        weights = _tilt(scores["full"], base_weights, rows[full])
        forecast_rows.append(_forecast_row(first, scores, weights, simulated))
        for index, row in rows.iterrows():
            score = scores.get(row["Game Window"])
            if score is not None:
                priced.loc[index, _SCORE_COLS] = _read_price(
                    row, score, weights, eligible.loc[index]
                )
                if simulated is not None:
                    _, push = _chances(row, score, base_weights)
                    priced.at[index, SIM_PUSH_COL] = push
                priced.at[index, "Game Validated"] = validated.loc[index]
    state.forecasts = forecast_rows
    return priced


def _fair_price(row, push: float) -> tuple[float, float, float]:
    """``(Fit Prob, Fit Prob Low, EV)`` at the app's own fair price.

    A line with no fit stratum, or of a game neither a simulation nor a model reads, has no
    evidence of an edge, so it is listed at the price the app itself implies. Listing it lets
    history record it, which is what the fit is built from. Its cost is the price the app posts.
    """
    prob = row["Game Fair Prob"]
    ev = np.nan
    if np.isfinite(prob) and pd.notna(row["Game Cost"]) and pd.notna(row["Game Return"]):
        cost, proceeds = Decimal(str(row["Game Cost"])), Decimal(str(row["Game Return"]))
        ev = float(contract_ev(prob, push, cost, proceeds, row["Game Tie"]))
    return prob, prob, ev


def _read_price(row, score: np.ndarray, weights: np.ndarray, fitted: bool) -> tuple:
    prob, push = _chances(row, score, weights)
    values = _values(row, score)
    if not fitted:
        return (*_fair_price(row, push), weights @ values, even_line(values, weights), push)
    low, ev = np.nan, np.nan
    if (
        np.isfinite(prob)
        and pd.notna(row["Fit Prob Low"])
        and pd.notna(row["Game Cost"])
        and pd.notna(row["Game Return"])
    ):
        epsilon = live_fit.PROB_EPS
        logits = logit(
            np.clip([row["Fit Prob Low"], prob, row["Offer Fit Prob"]], epsilon, 1 - epsilon)
        )
        low = expit(logits[0] + logits[1] - logits[2])
        cost, payout = Decimal(str(row["Game Cost"])), Decimal(str(row["Game Return"]))
        ev = float(contract_ev(prob, push, cost, payout, row["Game Tie"]))
    return prob, low, ev, weights @ values, even_line(values, weights), push


def forecasts(scored_at: pd.Timestamp) -> pd.DataFrame:
    """The current board's full and early fair game-line distributions."""
    return pd.DataFrame(_run(scored_at).forecasts, columns=FORECAST_COLS)
