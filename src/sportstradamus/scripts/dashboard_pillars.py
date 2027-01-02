"""Read-only walk-forward challengers for the dashboard. No serving weights are written.

Only observations saved together can share their score curve. On retained history we
observe the posted thresholds, not the original simulation paths, so the challenger
curves below estimate the survival function at those thresholds by weighted isotonic
regression. Full path and push validation is still required before promotion.
"""

from datetime import datetime
from pathlib import Path

import click
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.special import expit, logit
from tqdm import tqdm

from sportstradamus import realized
from sportstradamus.blend import live_fit
from sportstradamus.consensus.book_stamp import BOOK_MAX_AGE
from sportstradamus.helpers import model_changes
from sportstradamus.helpers.bootstrap import bootstrap_mean_ci_clustered
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION
from sportstradamus.simulation.inputs import GAME_DAY_ZONE

# First complete dashboard EV days. Include earlier stamped decisions for fitting.
_FIRST = "2026-11-30"
# Three independent observations are required to try replacing the app anchor.
_DEEP = 3
# Only rungs observed together can be reconciled.
_CURVE_KEY = ["Scored At", "Date", "League", "Player", "Market"]
_TOP = 5
_SEED = 1216
# Shallow residual trees with a large leaf floor limit how much the noisy tail can move.
_TREE = {
    "objective": "binary",
    "num_leaves": 7,
    "min_data_in_leaf": 1000,
    "learning_rate": 0.05,
    "lambda_l2": 100.0,
    "num_threads": 2,
    "seed": _SEED,
    "verbosity": -1,
}
_ROUNDS = 20


def _quality(rows: pd.DataFrame) -> pd.Series:
    age = (rows["Scored At"] - rows["Book Observed At"]) / BOOK_MAX_AGE
    coverage = rows["Book Count"].clip(upper=_DEEP) / _DEEP
    return (coverage * (1 - age).clip(lower=0, upper=1)).fillna(0)


def coherent(rows: pd.DataFrame, prob: pd.Series) -> pd.Series:
    """Pool the same rung across apps, downweight dense ladders and enforce one survival curve."""
    over = prob.where(rows.Bet.eq("Over"), 1 - prob)
    ladder = rows.groupby([*_CURVE_KEY, "Platform"])
    weight = (1 + _quality(rows)) / np.sqrt(ladder.Line.transform("nunique"))
    # A second occurrence of a line provides no new independent observation.
    weight /= rows.groupby([*_CURVE_KEY, "Platform", "Line"]).Line.transform("size")
    rungs = rows.assign(w=weight, wy=weight * over).groupby([*_CURVE_KEY, "Line"])
    curve = rungs[["wy", "w"]].sum()
    survival = (curve.wy / curve.w).to_numpy(copy=True)
    for idx in curve.groupby(level=_CURVE_KEY).indices.values():
        if len(idx) > 1:
            survival[idx] = isotonic_regression(
                survival[idx], weights=curve.w.to_numpy()[idx], increasing=False
            ).x
    side = pd.Series(survival[rungs.ngroup().to_numpy()], index=rows.index)
    return side.where(rows.Bet.eq("Over"), 1 - side)


def _logits(p: pd.Series) -> pd.Series:
    return logit(p.clip(live_fit.PROB_EPS, 1 - live_fit.PROB_EPS))


def _features(rows: pd.DataFrame) -> pd.DataFrame:
    app = _logits(rows.App)
    books = _logits(rows["Book Prob"])
    raw = _logits(rows["Standalone Prob"])
    sim = _logits(rows["Sim Prob"])
    return pd.DataFrame(
        {
            "app": app,
            "book_gap": books - app,
            "model_gap": raw - app,
            "depth": _quality(rows),
            "over": rows.Bet.eq("Over"),
            "line": rows.Line,
            "fallback": rows["Model Version"].eq(BOOK_FALLBACK_VERSION),
            "simulation_gap": sim - app,
            "simulation_mean_gap": rows["Sim Mean"] - rows.Line,
            "simulation_vs_raw": sim - raw,
        }
    )


def _residual(
    train: pd.DataFrame,
    board: pd.DataFrame,
    features: pd.DataFrame,
    baseline: str,
) -> pd.Series:
    data = lgb.Dataset(
        features.loc[train.index],
        label=train.Hit.astype(int),
        init_score=_logits(train[baseline]),
        weight=live_fit.activity_weights(train),
    )
    model = lgb.train(_TREE, data, num_boost_round=_ROUNDS)
    correction = model.predict(features.loc[board.index], raw_score=True, num_threads=2)
    return expit(_logits(board[baseline]) + correction)


def _candidates(train: pd.DataFrame, board: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    predictions = {}
    for name, field in (("served blend", "Win Prob"), ("raw blend", "Standalone Prob")):
        # A withheld model remains a fallback and must never earn model weight.
        def replace_model(rows: pd.DataFrame, field: str = field) -> pd.DataFrame:
            use = rows["Model Version"].ne(BOOK_FALLBACK_VERSION)
            return rows.assign(**{"Win Prob": rows[field].where(use, rows["Win Prob"])})

        table = live_fit.fit(replace_model(train), changes=model_changes)
        # A lone side's overround may only use the run that published it.
        direct = pd.concat(
            [
                live_fit.score(replace_model(group), table)["Fit Prob"]
                for _, group in board.groupby("Scored At")
            ]
        )
        predictions[name] = direct
    no_sim = features.loc[:, ~features.columns.str.startswith("simulation")]
    predictions["raw residual"] = _residual(train, board, no_sim, "App")
    predictions["plus simulation"] = _residual(train, board, features, "App")
    predictions["consensus residual"] = _residual(train, board, features, "Anchor")
    predictions["consensus anchor"] = board.Anchor
    results = {name: coherent(board, p) for name, p in predictions.items()}
    results["served direct"] = predictions["served blend"]
    results["recorded"] = board["Fit Prob"]
    results["app"] = board.App
    return pd.DataFrame(results)


def app_prices(rows: pd.DataFrame) -> pd.Series:
    """Remove each app's margin with only the quotes observed in the same scoring run."""
    return pd.concat(
        [
            live_fit.score(group, pd.DataFrame())["Fit Prob"]
            for _, group in rows.groupby("Scored At")
        ]
    )


def replay(rows: pd.DataFrame, since: datetime) -> pd.DataFrame:
    """Fit exclusively on earlier settled game dates, evaluating the original posted side."""
    prices = app_prices(rows)
    deep = rows["Book Count"].ge(_DEEP) & _quality(rows).gt(0)
    dated = pd.to_datetime(rows["Date"])
    runs = pd.to_datetime(rows["Scored At"], utc=True).dt.tz_convert(GAME_DAY_ZONE)
    decision = runs.dt.tz_localize(None).dt.normalize().clip(upper=dated)
    rows = rows.assign(App=prices, Anchor=rows["Book Prob"].where(deep, prices))
    features = _features(rows)
    test = dated.ge(since) & rows["Fit Prob"].notna()
    scores = []
    for day in tqdm(sorted(decision[test].unique()), desc="Pillar challengers", unit="day"):
        earlier = dated.between(
            day - pd.Timedelta(days=live_fit.FIT_WINDOW_DAYS), day, inclusive="left"
        )
        train = rows[earlier & rows.Hit.notna()]
        if train.Date.nunique() >= live_fit.MIN_TRAIN_DATES:
            scores.append(_candidates(train, rows[test & decision.eq(day)], features))
    if not scores:
        raise click.ClickException("No priced days with enough earlier posted decisions")
    return pd.concat(scores)


def summary(rows: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Score fixed positive daily selections with unresolved picks consuming their slot."""
    out = []
    for name, probability in prices.items():
        all_rows = rows.loc[prices.index].assign(p=probability)
        priced = all_rows.dropna(subset=["Hit", "p"])
        error = priced.p - priced.Hit
        diff = error**2 - (priced["Fit Prob"] - priced.Hit) ** 2
        delta, lower, upper = bootstrap_mean_ci_clustered(
            diff.to_numpy(), priced.Date.to_numpy(), np.random.default_rng(_SEED)
        )
        rank = all_rows.assign(value=all_rows.p * all_rows.Payout)
        selected = (
            rank[rank.value.gt(1)]
            .sort_values(
                ["value", "Player", "Market", "Platform", "Line"],
                ascending=[False, True, True, True, True],
            )
            .drop_duplicates(["Date", "League", "Player"])
            .groupby("Date")
            .head(_TOP)
        )
        profit = selected.Hit * selected.Payout - 1
        roi, lo, hi = bootstrap_mean_ci_clustered(
            profit.to_numpy(), selected.Date.to_numpy(), np.random.default_rng(_SEED)
        )
        if selected.loc[profit.notna(), "Date"].nunique() < 2:
            lo = hi = np.nan
        out.append(
            {
                "candidate": name,
                "n": len(priced),
                "bias": error.mean(),
                "brier": (error**2).mean(),
                "delta": delta,
                "lower": lower,
                "upper": upper,
                "picked": len(selected),
                "graded": profit.count(),
                "expected": selected.value.mean() - 1,
                "roi": roi,
                "roi_low": lo,
                "roi_high": hi,
            }
        )
    return pd.DataFrame(out)


@click.command()
@click.argument("history", type=click.Path(exists=True, path_type=Path))
@click.option("--start", "since", type=click.DateTime(), default=_FIRST)
@click.option("--end", "until", type=click.DateTime(), required=True)
def main(history: Path, since: datetime, until: datetime) -> None:
    """Compare the recorded dashboard with shadow fits using HISTORY parquet."""
    start = max(
        pd.Timestamp(since) - pd.Timedelta(days=live_fit.FIT_WINDOW_DAYS), realized.COUNT_ONCE_FROM
    )
    data = pd.read_parquet(
        history, filters=[("Date", ">=", str(start.date())), ("Date", "<=", str(until.date()))]
    )
    rows = (
        live_fit.published_players(
            data.loc[
                realized.last_scored_lines(data)
                & data["Market Level"].eq("player")
                & data["Boost"].gt(0)
            ]
        )
        .dropna(subset=["Win Prob"])
        .reset_index(drop=True)
    )
    over = rows.Bet.eq("Over")
    payout = rows["Payout Over"].where(over, rows["Payout Under"])
    hit = (
        rows.Actual.gt(rows.Line)
        .eq(over)
        .astype(float)
        .where(rows.Actual.notna() & rows.Actual.ne(rows.Line))
    )
    rows = rows.assign(
        Payout=payout, Hit=hit, Result=np.where(rows.Actual.gt(rows.Line), "Over", "Under")
    )
    prices = replay(rows, since)
    click.echo(summary(rows, prices).to_string(index=False))
    matched = rows.loc[prices.index]
    rich = matched.loc[
        matched["Book Count"].ge(_DEEP) & matched["Book Mean"].notna() & matched.Hit.notna()
    ]
    click.echo("Three or more books, by app. Brier on matched posted prices")
    paired = (
        prices.loc[rich.index, ["app", "recorded"]]
        .join(rich["Book Prob"])
        .sub(rich.Hit, axis=0)
        .pow(2)
    )
    click.echo(paired.groupby(rich.Platform).agg(["size", "mean"]).to_string())


if __name__ == "__main__":
    main()
