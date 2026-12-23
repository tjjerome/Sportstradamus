"""Outcome resolution, the profit-sim precompute, and forecast scoring rules.

``resolve_history`` fills each prediction's realized ``Actual``, and
``annotate_offer_outcomes`` grades each offer (``Result`` / ``Hit``) and prices it at the
platform payout (``Model EV`` / ``Market EV`` / ``Kelly``); ``check_bet`` and
``_resolve_leg`` grade parlay and slip legs. ``precompute_profit_sim_summary`` is the
strategy x horizon grid nightly writes for Receipts. The rest are scoring rules: Brier
skill against a base rate and against the book, the Murphy decomposition, and
prediction-interval coverage. Realized performance itself is priced in ``realized``.
"""

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
from scipy.stats import nbinom
from sklearn.metrics import brier_score_loss
from tqdm import tqdm

from sportstradamus.game_lines import GAME_FIELDS
from sportstradamus.helpers import MAX_FAVORED_PAYOUT, platform_payout
from sportstradamus.helpers.distributions import _dp_mu_from_mean, _dp_ppf
from sportstradamus.stats.game_scores import SettledGames
from sportstradamus.strategies.profit_sim import (
    N_MONTE_CARLO_DEFAULT,
    simulate_strategy,
    summarize_runs,
)

TIMEFRAMES = [
    ("7d", 7),
    ("30d", 30),
    ("3m", 91),
    ("6m", 183),
    ("1y", 365),
]


def _gameday_rows_for(gamelog, ls, date, game, game_id=None):
    """Gamelog rows for a game's teams (``game`` is ``"AWAY/HOME"``) on ``date``.

    Narrowed to the teams before their dates are parsed: reflect calls this once per
    parlay, slip leg and ledger game, and parsing a whole league's dates takes ~30 ms on
    MLB's log.
    """
    rows = gamelog.loc[gamelog[ls["team"]].isin(str(game).split("/"))]
    rows = rows.loc[pd.to_datetime(rows[ls["date"]]).dt.date == pd.to_datetime(date).date()]
    if game_id and ls.get("game") in rows.columns:
        exact = rows[ls["game"]].astype(str).eq(game_id)
        if exact.any() or rows[ls["game"]].nunique() > 1:
            return rows.loc[exact]
    return rows


def _leg_result_value(game, ls, player, market):
    """Realized ``market`` value for a leg's player(s), or ``None`` if unavailable.

    A combo (``" + "``) leg sums the two players' values; an absent player or
    market column yields ``None`` so the caller skips the leg.
    """
    try:
        if " + " not in player:
            result = game.loc[game[ls["player"]] == player, market]
            return None if result.empty else result.iat[0]
        players = player.split(" + ")
        r1 = game.loc[game[ls["player"]] == players[0], market]
        r2 = game.loc[game[ls["player"]] == players[1], market]
        if r1.empty or r2.empty:
            return None
        return r1.iat[0] + r2.iat[0]
    except KeyError:
        return None


def _resolve_leg(game, ls, leg: Mapping):
    """Resolve one structured leg to 1 (miss), 0 (hit), or None (skip/push)."""
    stat = leg.get("stat") or leg.get("market")
    result_val = _leg_result_value(game, ls, leg["player"], stat)
    if result_val is None or result_val == leg["line"]:
        return None
    over = leg["bet"] == "Over"
    missed = (over and result_val < leg["line"]) or (not over and result_val > leg["line"])
    return 1 if missed else 0


def game_leg_result(leg: Mapping, settled: SettledGames) -> str | None:
    """Resolve a persisted game selection using the same rules as the offer grade."""
    home = leg["team"]
    away = next(team for team in leg["game"].split("/") if team != home)
    offer = {column: leg[field] for field, column in GAME_FIELDS.items()}
    offer.update(League=leg["league"], Team=home, Opponent=away, Date=leg["date"], Line=leg["line"])
    resolved = settled.resolve(offer)
    return resolved[1] if resolved else None


def check_bet(bet, stats, settled: SettledGames | None = None):
    """Resolve a single parlay bet against actual game logs.

    Returns (legs, misses) where legs is valid legs count
    and misses is number of legs that missed, or (nan, nan) while the bet's
    league is not loaded or its game has no gamelog rows.
    """
    if bet.League not in stats:
        return np.nan, np.nan

    stat_obj = stats[bet.League]
    ls = stat_obj.log_strings

    game_id = next((leg["game_id"] for leg in bet.legs if leg.get("game_id")), None)
    game = _gameday_rows_for(stat_obj.gamelog, ls, bet.Date, bet.Game, game_id)
    if game.empty:
        return np.nan, np.nan

    legs = 0
    misses = 0
    for leg in bet.legs:
        if leg.get("game_market"):
            result = game_leg_result(leg, settled or SettledGames(stats))
            if result is None:
                return np.nan, np.nan
            outcome = {"win": 0, "loss": 1}.get(result)
        else:
            outcome = _resolve_leg(game, ls, leg)
        if outcome is None:
            continue
        legs += 1
        misses += outcome

    return legs, misses


def _offer_result(actual, line):
    """Over / Under / Push for one offer, or NaN if actual or line is missing."""
    if not (pd.notna(actual) and pd.notna(line)):
        return np.nan
    return "Over" if actual > line else ("Under" if actual < line else "Push")


def _add_kelly_columns(exploded):
    """Add Hit and the Kelly-relevant Model EV / Market EV / Kelly columns in place.

    ``Boost`` on persisted rows is the raw promo multiplier, priced at the platform payout
    by ``platform_payout``. Kelly is zeroed outside ``(1, MAX_FAVORED_PAYOUT]``, the
    window ``offer_records.finalize_records`` sizes the live board by.
    """
    if "Result" in exploded.columns and "Bet" in exploded.columns:
        resolved = exploded.dropna(subset=["Result", "Bet"])
        if not resolved.empty:
            exploded.loc[resolved.index, "Hit"] = (resolved["Bet"] == resolved["Result"]).astype(
                int
            )
    if "Win Prob" in exploded.columns and "Boost" in exploded.columns:
        payout = platform_payout(exploded["Boost"], exploded["Platform"])
        if "Game Market" in exploded:
            payout = np.where(exploded["Game Market"].notna(), exploded["Boost"], payout)
        exploded["Model EV"] = exploded["Win Prob"] * payout
        exploded["Market EV"] = exploded["Market Prob"].fillna(0.5) * payout
        exploded["Kelly"] = np.where(
            (payout > 1) & (payout <= MAX_FAVORED_PAYOUT),
            (exploded["Model EV"] - 1) / (payout - 1),
            0.0,
        )
    return exploded


# A game contract's settlement as the offer ``Result`` its Over side reads.
GAME_RESULTS = {"win": "Over", "loss": "Under", "push": "Push", "half": "Push"}


def annotate_offer_outcomes(history):
    """Add Result / Hit / Model EV / Market EV / Kelly to an already-flat history frame.

    ``history`` is one row per (prediction x book offer); this computes each
    row's Over/Under/Push ``Result`` from ``Actual`` vs ``Line`` and folds in
    the Kelly-relevant columns. Returns an empty frame unchanged.
    """
    if history.empty:
        return history
    out = history.copy()
    out["Result"] = out.apply(lambda r: _offer_result(r.get("Actual"), r.get("Line")), axis=1)
    if "Game Result" in out:
        games = out["Game Market"].notna()
        out.loc[games, "Result"] = out.loc[games, "Game Result"].map(GAME_RESULTS)
    return _add_kelly_columns(out)


def _player_date_value(gamelog, positions, player, market, date):
    """Realized ``market`` value for one player on ``date``, or None.

    ``positions`` maps ``(player, date)`` to his gamelog row positions that date. None
    when he has no game that date or any of those rows holds NaN; else the first row's
    value (a doubleheader's first game). A missing ``market`` column raises KeyError,
    which the caller turns into a skip.
    """
    rows = positions.get((player, date))
    if rows is None:
        return None
    values = gamelog[market].to_numpy()[rows]
    return None if pd.isna(values).any() else values[0]


def _resolved_actual(gamelog, positions, player, market, date):
    """Actual value for one history row, or None if it cannot be resolved.

    Combo (``" + "``) sums the two players' market values; a plain player uses its
    own. None on an unavailable player / value or a missing market column (KeyError).
    """
    try:
        if " + " in player:
            players = player.split(" + ")
            v1 = _player_date_value(gamelog, positions, players[0], market, date)
            v2 = _player_date_value(gamelog, positions, players[1], market, date)
            return None if v1 is None or v2 is None else v1 + v2
        return _player_date_value(gamelog, positions, player, market, date)
    except KeyError:
        return None


def resolve_history(history, stats):
    """Fill in Actual column for predictions in history.parquet.

    Only sets the Actual numeric value. Result (Over/Under/Push) is derived
    per-offer in annotate_offer_outcomes() from Actual vs Line.
    """
    if "Actual" not in history.columns:
        history["Actual"] = np.nan

    dates = pd.to_datetime(history["Date"], errors="coerce").dt.date
    pending = history["Actual"].isna() & (dates < datetime.today().date())
    if "Game Market" in history:
        game_pending = pending & history["Game Market"].notna()
        settled = SettledGames(stats)
        for i, row in history.loc[game_pending].iterrows():
            if row["League"] in stats and (result := settled.resolve(row)) is not None:
                history.loc[i, ["Actual", "Game Result"]] = result
        pending &= ~game_pending
    rows = history.loc[pending, ["League", "Player", "Market"]].assign(Date=dates[pending])

    for league, league_rows in tqdm(rows.groupby("League"), desc="Checking history"):
        if league not in stats:
            continue
        gamelog, ls = stats[league].gamelog, stats[league].log_strings
        # One date parse per league, not per row: ~50k rows wait each night, and a parse
        # of MLB's whole log takes ~30 ms.
        positions = gamelog.groupby(
            [gamelog[ls["player"]], pd.to_datetime(gamelog[ls["date"]]).dt.date]
        ).indices
        for i, player, market, date in league_rows[["Player", "Market", "Date"]].itertuples(
            name=None
        ):
            actual = _resolved_actual(gamelog, positions, player, market, date)
            if actual is not None:
                history.at[i, "Actual"] = actual

    return history


# Reference bankroll for the precomputed grid. ROI / Sharpe / drawdown / win-rate are
# all bankroll-relative, so the absolute value only fixes the simulation's scale.
PROFIT_SIM_INITIAL_BANKROLL = 1000.0

# Bet selection shared by every strategy: positive model edge against the DFS payout.
_PROFIT_SIM_BASE = {"ranking": "Kelly", "min_model_p": 0.0, "min_books_p": 0.0}

# The four strategies the Receipts panel precomputes per horizon. Conservative caps the
# day's exposure at 5%, Moderate at 10% (owner spec); Flat stakes a fixed percent off the
# *initial* bankroll (no compounding), Kelly is fractional and capped per-leg by the engine.
PROFIT_SIM_STRATEGIES: dict[str, dict] = {
    "Flat · Conservative": {
        **_PROFIT_SIM_BASE,
        "max_bets_day": 5,
        "sizing_pct": 1.0,
        "use_kelly": False,
        "flat_off_initial": True,
        "daily_exposure_cap": 0.05,
    },
    "Flat · Moderate": {
        **_PROFIT_SIM_BASE,
        "max_bets_day": 10,
        "sizing_pct": 2.0,
        "use_kelly": False,
        "flat_off_initial": True,
        "daily_exposure_cap": 0.10,
    },
    "Kelly · Conservative": {
        **_PROFIT_SIM_BASE,
        "max_bets_day": 5,
        "sizing_pct": 1.0,
        "use_kelly": True,
        "kelly_fraction": 0.25,
        "daily_exposure_cap": 0.05,
    },
    "Kelly · Moderate": {
        **_PROFIT_SIM_BASE,
        "max_bets_day": 10,
        "sizing_pct": 1.0,
        "use_kelly": True,
        "kelly_fraction": 0.50,
        "daily_exposure_cap": 0.10,
    },
}

_PROFIT_SIM_SUMMARY_COLS = ["Strategy", "Horizon", "ROI", "Sharpe", "Max Drawdown", "Win%"]


def filter_bet_universe(exploded, *, min_consensus_edge: float = 0.0):
    """Bets every strategy considers: positive model edge AND a soft-enough book.

    Model Edge ``= Model EV - 1 > 0`` (the model likes it vs the DFS payout) and
    Consensus Edge ``= Market EV - 1 > min_consensus_edge`` (the book also prices a
    soft line). Both bounds are strict.
    """
    if exploded.empty:
        return exploded
    return exploded.loc[
        (exploded["Model EV"] > 1.0) & (exploded["Market EV"] > 1.0 + min_consensus_edge)
    ]


def precompute_profit_sim_summary(
    exploded,
    *,
    today=None,
    n_mc: int = N_MONTE_CARLO_DEFAULT,
    min_consensus_edge: float = 0.0,
) -> pd.DataFrame:
    """Monte-Carlo every strategy over every horizon; return the summary grid.

    One row per ``(strategy, horizon)`` with ``ROI`` / ``Sharpe`` / ``Max Drawdown`` /
    ``Win%``. Written nightly so the Receipts panel reads it instead of running the MC
    at page load. A horizon with no in-window bets contributes no rows.
    """
    if exploded.empty:
        return pd.DataFrame(columns=_PROFIT_SIM_SUMMARY_COLS)

    df = exploded.copy()
    if "Result" in df.columns:
        df = df.dropna(subset=["Result"])
        df = df.loc[df["Result"] != "Push"]
    df["_date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
    df = df.loc[df["_date"].notna()]
    universe = filter_bet_universe(df, min_consensus_edge=min_consensus_edge)
    if universe.empty:
        return pd.DataFrame(columns=_PROFIT_SIM_SUMMARY_COLS)

    prob_col = (
        "Win Prob"
        if "Win Prob" in universe.columns and universe["Win Prob"].notna().any()
        else "Model EV"
    )
    today = today or datetime.today().date()

    rows = []
    for hz_label, hz_days in TIMEFRAMES:
        window = universe.loc[universe["_date"] >= today - timedelta(days=hz_days)]
        if window.empty:
            continue
        for name, params in PROFIT_SIM_STRATEGIES.items():
            sim = simulate_strategy(
                window,
                prob_col=prob_col,
                initial_bankroll=PROFIT_SIM_INITIAL_BANKROLL,
                n_mc=n_mc,
                **params,
            )
            summary = summarize_runs(sim, PROFIT_SIM_INITIAL_BANKROLL)
            rows.append(
                {
                    "Strategy": name,
                    "Horizon": hz_label,
                    "ROI": summary["roi"],
                    "Sharpe": summary["sharpe"],
                    "Max Drawdown": summary["max_drawdown"],
                    "Win%": summary["win_rate"],
                }
            )
    return pd.DataFrame(rows, columns=_PROFIT_SIM_SUMMARY_COLS)


# ---------------------------------------------------------------------------
# Professional forecasting metrics
# ---------------------------------------------------------------------------


def _dist_params(row):
    """Extract (Dist, CV, Projection, Model Param, Gate) from a saved-prediction row.

    Gate is normalized to None when absent (NaN): the quantile math reads None as
    "no zero-inflation gate".
    """
    gate = row.get("Gate")
    return (
        row["Dist"],
        row["CV"],
        row["Projection"],
        row.get("Model Param"),
        None if pd.isna(gate) else gate,
    )


def reconstruct_quantile(row, q):
    """Return the q-th quantile of the predicted distribution.

    Uses the saved distribution parameters to compute quantiles via
    the inverse CDF (PPF).
    """
    if pd.isna(row.get("Dist")):
        return np.nan
    dist, cv, ev, param, gate = _dist_params(row)
    if dist == "DPO":
        return _dp_quantile(q, ev, param, cv)
    if dist in ("NegBin", "ZINB"):
        return _negbin_quantile(q, ev, param, cv, gate, dist)
    return _gamma_quantile(q, ev, param, cv, gate, dist)


def _negbin_quantile(q, ev, param, cv, gate, dist):
    """q-th quantile of the (zero-inflated) negative-binomial count model."""
    r = param if param is not None and not np.isnan(param) else 1 / cv
    p = r / (r + ev)
    if gate is not None and dist == "ZINB":
        if q <= gate:
            return 0.0
        q = (q - gate) / (1 - gate)
    return nbinom.ppf(q, r, p)


def _dp_quantile(q, ev, param, cv):
    """q-th quantile of the double-Poisson count model."""
    phi = param if not pd.isna(param) else 1.0 / (1.0 + cv * ev)
    phi_arr = np.asarray([phi], dtype=float)
    mu = _dp_mu_from_mean(np.asarray([ev], dtype=float), phi_arr)
    return float(_dp_ppf(q, mu, phi_arr)[0])


def _gamma_quantile(q, ev, param, cv, gate, dist):
    """q-th quantile of the (zero-augmented) gamma continuous model."""
    alpha = param if param is not None and not np.isnan(param) else 1 / cv**2
    if gate is not None and dist == "ZAGamma":
        if q <= gate:
            return 0.0
        q = (q - gate) / (1 - gate)
    return gamma_dist.ppf(q, alpha, scale=ev / alpha)


def compute_brier_skill_score(subset, base_rate=0.5):
    """Compute Brier Skill Score: 1 - Brier/Brier_ref.

    base_rate: climatological base rate (default 0.5 for Over/Under).
    Rows with no bet placed (``Bet`` NaN) or a NaN model probability are
    excluded before scoring. Returns NaN if nothing is left to score.
    """
    if len(subset) == 0:
        return np.nan
    prob_col = (
        "Win Prob"
        if "Win Prob" in subset.columns and subset["Win Prob"].notna().any()
        else "Model EV"
    )
    subset = subset[subset["Bet"].notna() & subset[prob_col].notna()]
    if len(subset) == 0:
        return np.nan
    hits = (subset["Bet"] == subset["Result"]).astype(int)
    brier = brier_score_loss(hits, subset[prob_col].clip(0, 1))
    brier_ref = base_rate * (1 - base_rate)
    if brier_ref == 0:
        return np.nan
    return 1 - brier / brier_ref


def compute_book_brier_skill_score(subset):
    """Brier Skill Score with the bookmaker as the reference baseline.

    Mirrors training-side ``brier_skill_score``: ``1 - brier(model)/brier(book)``.
    Hits are ``(Bet == Result)``; the model probability column is ``Win Prob`` with
    a fallback to ``Model EV``; the book probability column is ``Market Prob``. Rows
    with no bet placed or a NaN model/book probability are excluded before scoring.
    Returns NaN if nothing is left to score, ``Market Prob`` is missing or all-NaN,
    or the book's Brier is zero (degenerate baseline).
    """
    if len(subset) == 0:
        return np.nan
    if "Market Prob" not in subset.columns or subset["Market Prob"].isna().all():
        return np.nan
    prob_col = (
        "Win Prob"
        if "Win Prob" in subset.columns and subset["Win Prob"].notna().any()
        else "Model EV"
    )
    subset = subset[
        subset["Bet"].notna() & subset[prob_col].notna() & subset["Market Prob"].notna()
    ]
    if len(subset) == 0:
        return np.nan
    hits = (subset["Bet"] == subset["Result"]).astype(int)
    brier_model = brier_score_loss(hits, subset[prob_col].clip(0, 1))
    brier_book = brier_score_loss(hits, subset["Market Prob"].clip(0, 1))
    if brier_book == 0:
        return np.nan
    return 1 - brier_model / brier_book


def murphy_decomposition(subset):
    """Decompose Brier score into Reliability, Resolution, and Uncertainty.

    Murphy (1973) decomposition:
    BS = Reliability - Resolution + Uncertainty

    Returns dict with keys: Reliability, Resolution, Uncertainty, Brier.
    """
    if len(subset) == 0:
        return {"Reliability": np.nan, "Resolution": np.nan, "Uncertainty": np.nan, "Brier": np.nan}

    prob_col = (
        "Win Prob"
        if "Win Prob" in subset.columns and subset["Win Prob"].notna().any()
        else "Model EV"
    )
    hits = (subset["Bet"] == subset["Result"]).astype(float)
    probs = subset[prob_col].clip(0, 1).values
    bar_o = hits.mean()

    # Bin predictions
    bins = np.linspace(0.5, 1.0, 11)
    bin_idx = np.digitize(probs, bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(bins) - 2)

    reliability = 0.0
    resolution = 0.0
    n = len(subset)

    for k in range(len(bins) - 1):
        mask = bin_idx == k
        n_k = mask.sum()
        if n_k == 0:
            continue
        f_k = probs[mask].mean()  # mean predicted probability in bin
        bar_o_k = hits.values[mask].mean()  # actual hit rate in bin
        reliability += n_k * (f_k - bar_o_k) ** 2
        resolution += n_k * (bar_o_k - bar_o) ** 2

    reliability /= n
    resolution /= n
    uncertainty = bar_o * (1 - bar_o)
    brier = reliability - resolution + uncertainty

    return {
        "Reliability": round(reliability, 6),
        "Resolution": round(resolution, 6),
        "Uncertainty": round(uncertainty, 6),
        "Brier": round(brier, 6),
    }


def compute_prediction_intervals(row, levels=(0.5, 0.8, 0.9)):
    """Return prediction interval bounds for given coverage levels.

    Returns dict of {level: (lower, upper)} or None if params missing.
    """
    if pd.isna(row.get("Dist")):
        return None

    intervals = {}
    for level in levels:
        tail = (1 - level) / 2
        lower = reconstruct_quantile(row, tail)
        upper = reconstruct_quantile(row, 1 - tail)
        intervals[level] = (lower, upper)
    return intervals


def compute_coverage(subset, levels=(0.5, 0.8, 0.9)):
    """Compute prediction interval coverage for resolved predictions.

    Returns dict of {level: coverage_fraction}.
    Only uses rows with both distribution params and Actual values.
    """
    valid = subset.dropna(subset=["Dist", "Actual"])
    if len(valid) == 0:
        return dict.fromkeys(levels, np.nan)

    results = dict.fromkeys(levels, 0)
    count = 0

    for _, row in valid.iterrows():
        intervals = compute_prediction_intervals(row, levels)
        if intervals is None:
            continue
        count += 1
        actual = row["Actual"]
        for level in levels:
            lo, hi = intervals[level]
            if lo <= actual <= hi:
                results[level] += 1

    if count == 0:
        return dict.fromkeys(levels, np.nan)

    return {level: results[level] / count for level in levels}
