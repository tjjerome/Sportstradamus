"""Independent pregame forecasts for full-game scores."""

import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

from sportstradamus.helpers.io import model_pickle_path
from sportstradamus.helpers.plain_log import logger
from sportstradamus.helpers.text import team_code
from sportstradamus.model import football_centers as nfl
from sportstradamus.model import game_calibration as calibration
from sportstradamus.model import game_thresholds as thresholds
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_inputs import game_references, nfl_schedule

# Short-term form and the preceding stretch of the schedule.
FORM_GAMES = (5, 20)
# Give earlier paired NFL residuals and the fitted Gaussian prior equal weight.
ANALOG_SHARE = 0.5
OUTPUTS = ("total", "margin")
GAME_KEYS = ["date", "game_id", "home", "away"]
FEATURES = [
    f"{side}_{feature}"
    for side in ("home", "away")
    for feature in (
        "rest",
        *(f"{stat}_{n}" for n in FORM_GAMES for stat in ("scored", "allowed")),
    )
]


@dataclass(frozen=True)
class ScoreDistribution:
    scores: np.ndarray
    weights: np.ndarray
    by_market: dict[str, "ScoreDistribution"] | None = None


def completed_games(stats: Stats) -> pd.DataFrame:
    """Read actual game scores and home/away orientation from the league logs."""
    names = stats.log_strings
    ids = {names[k]: k for k in ("date", "team", "opponent")}
    ids[names["game"]] = "game_id"
    sides = stats.gamelog.rename(columns=ids | {names["home"]: "is_home"})
    sides = sides[["date", "game_id", "team", "opponent", "is_home"]].drop_duplicates(
        ["game_id", "team"]
    )
    scores = stats.teamlog.rename(columns=ids | {names["score"]: "score"})
    keys = ["game_id", "team"] if "game_id" in scores else ["date", "team"]
    sides["date"] = pd.to_datetime(sides["date"]).dt.normalize()
    scores = scores.assign(date=pd.to_datetime(scores["date"]).dt.normalize())
    if stats.league == "NHL" and "finalScore" in scores:
        scores["score"] = scores["finalScore"].combine_first(scores["score"])
    scores = scores.dropna(subset=keys)
    sides = sides.merge(scores[[*keys, "score"]], on=keys, validate="one_to_one").dropna(
        subset=["score"]
    )
    sides["game_id"] = sides["game_id"].astype(str)
    for col in ("team", "opponent"):
        sides[col] = sides[col].map(lambda code: team_code(stats.league, code))
    # Neutral-site logs can omit a designated home team. Their scores still form a game.
    orientation_known = sides.groupby("game_id")["is_home"].transform("sum").eq(1)
    is_home = sides["is_home"].where(orientation_known, sides["team"] > sides["opponent"]).eq(True)
    home = sides.loc[is_home].rename(
        columns={"team": "home", "opponent": "away", "score": "home_score"}
    )
    away = sides.loc[~is_home].rename(
        columns={"team": "away", "opponent": "home", "score": "away_score"}
    )
    games = home[[*GAME_KEYS, "home_score"]].merge(
        away[[*GAME_KEYS, "away_score"]], on=GAME_KEYS, validate="one_to_one"
    )
    if stats.league == "NHL":
        # Before the official boxscore was stored, MoneyPuck dropped shootout goals.
        games = games.loc[games["home_score"].ne(games["away_score"])]
    return games


def game_features(past: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Team form and rest using only game dates strictly earlier than each target."""
    home = past.rename(columns={"home": "team", "home_score": "scored", "away_score": "allowed"})
    away = past.rename(columns={"away": "team", "away_score": "scored", "home_score": "allowed"})
    columns = ["date", "team", "game_id", "scored", "allowed"]
    form = pd.concat([home[columns], away[columns]]).sort_values(["date", "game_id"])
    stats = ["scored", "allowed"]
    by_team = form.groupby("team")[stats]
    for length in FORM_GAMES:
        # transform calls the lambda before the loop moves on
        counts = by_team.transform(lambda s: s.rolling(length, min_periods=1).mean())  # noqa: B023
        form[counts.add_suffix(f"_{length}").columns] = counts.to_numpy()
    form = form.drop_duplicates(["team", "date"], keep="last")
    form = form.drop(columns=["game_id", *stats]).rename(columns={"date": "last"})
    fixtures = games[["date", "home", "away"]].reset_index(drop=True).sort_values("date")
    features = []
    for side in ("home", "away"):
        read = pd.merge_asof(
            fixtures[["date", side]].rename(columns={side: "team"}),
            form,
            left_on="date",
            right_on="last",
            by="team",
            allow_exact_matches=False,
        )
        read["rest"] = (read["date"] - read["last"]).dt.days
        features.append(read.drop(columns=["date", "team", "last"]).set_axis(fixtures.index))
    return (
        pd.concat(features, axis=1, keys=["home", "away"])
        .pipe(lambda frame: frame.set_axis(frame.columns.map("_".join), axis=1))
        .reindex(columns=FEATURES)
        .sort_index()
        .set_axis(games.index)
    )


def artifact_path(league: str) -> Path:
    return model_pickle_path(league, "game-score-distributions").with_suffix(".pkl")


@lru_cache(maxsize=5)
def _read_artifact(path: Path, modified: int) -> dict:
    with path.open("rb") as stream:
        return pickle.load(stream)  # noqa: S301 - a model file this box wrote


def read_artifact(path: Path) -> dict:
    try:
        return _read_artifact(path, path.stat().st_mtime_ns)
    except FileNotFoundError:
        return {}


def model_distributions(
    stats: Stats, games: pd.DataFrame, scored_at: pd.Timestamp | None = None
) -> tuple[str, dict[str, ScoreDistribution]]:
    """Price each matchup once for both apps and every strike."""
    path = artifact_path(stats.league)
    artifact = read_artifact(path)
    if not artifact:
        logger.warning(
            f"{stats.league}: no game-line model file {path.name}; its games get no model price"
        )
        return "", {}
    past = completed_games(stats)
    games = games.reset_index(drop=True)
    if "trees" in artifact:
        now = pd.Timestamp.now("UTC").tz_localize(None) if scored_at is None else scored_at
        # simulation.game_lines imports this module
        from sportstradamus.simulation import game_day

        today = game_day(now)
        past = past.loc[past.date.lt(today)].sort_values(["date", "game_id"])
        lines = game_references(stats.league, games, now)[list(OUTPUTS)].to_numpy(float)
        data = model_inputs(
            stats, past, games.assign(date=games.date.clip(upper=today)), lines, now
        )
        prices, _ = predict_markets(artifact, data, games)
    else:
        means = _parameters(artifact, game_features(past, games))
        prices = [
            _score_pairs(total, margin, ties=stats.league == "NFL")
            for total, margin in zip(*means, strict=True)
        ]
    return artifact["version"], dict(zip(games.game_id, prices, strict=True))


def _parameters(artifact, features):
    return [
        artifact[target].predict(features, pred_type="parameters")[["loc", "scale"]].to_numpy()
        for target in OUTPUTS
    ]


def model_inputs(
    stats: Stats,
    past: pd.DataFrame,
    games: pd.DataFrame,
    lines: np.ndarray,
    scored_at: pd.Timestamp | None = None,
) -> dict:
    """Construct the same point-in-time design for historical and upcoming games."""
    league = stats.league
    all_games = games.copy() if scored_at is None else pd.concat([past, games], ignore_index=True)
    view = games
    form = game_features(past, games)
    result = {"form": form, "lines": lines}
    if league == "NFL":
        schedule = nfl_schedule()
        by_game = schedule.set_index("game_id")
        all_games["neutral"] = all_games.game_id.map(by_game.location).eq("Neutral")
        view = view.join(by_game[thresholds.CONTEXT], on="game_id")
        view["neutral"] = all_games.neutral.iloc[-len(games) :].to_numpy()
        result["football"] = nfl.inputs(stats.teamlog, view, form, schedule, scored_at)
        result["power"] = nfl.previous_margins(schedule, view)
    else:
        all_games["neutral"] = all_games.game_id.str.startswith("006")
    rated = thresholds.ratings(league, all_games)[-len(games) :]
    result["designs"] = thresholds.designs(league, form, rated, lines, view)
    return result


def _curves(trees, designs, mask, lines):
    covered = np.isfinite(lines).all(axis=1) & (len(trees) > 1)
    for mode, fits in trees.items():
        features, offsets = designs[mode]
        mask_used = mask & (~covered if mode == "ratings" else covered)
        if not mask_used.any():
            continue
        pairs = [
            fit.distribution(features[mask_used], center[mask_used])
            for fit, center in zip(fits, offsets.T, strict=True)
        ]
        for row, key in enumerate(np.flatnonzero(mask_used)):
            yield (
                key,
                mode,
                _lattice(*[(x[row], p[row]) for x, p in pairs], ties="football" in designs),
            )


def _moneyline(scores, weights, beta):
    margin = scores[:, 1] - scores[:, 0]
    home = weights[margin > 0].sum()
    p = home / (home + weights[margin < 0].sum())
    target = (
        calibration.adjust_strength(p, beta)
        if isinstance(beta, np.ndarray)
        else expit(beta * logit(p))
    )
    ratio = np.select([margin > 0, margin < 0], [target / p, (1 - target) / (1 - p)], default=1)
    return ScoreDistribution(scores, weights * ratio), logit(p)


def predict_markets(
    artifact: dict, data: dict, games: pd.DataFrame, mask: np.ndarray | None = None
) -> tuple[list[ScoreDistribution], pd.DataFrame]:
    """Return market prices and the pre-calibration observations needed at the next fit."""
    if mask is None:
        mask = np.ones(len(games), dtype=bool)
    indices = np.flatnonzero(mask)
    chosen = games.iloc[indices].set_index("game_id")
    records = chosen[["date"]].copy()
    selections = {i: {} for i in indices}
    for i, mode, dist in _curves(artifact["trees"], data["designs"], mask, data["lines"]):
        selections[i][mode] = dist
    football = "football" in data
    if football:
        power = data["power"][mask]
        centers, means = nfl.centers(
            artifact["centers"], tuple(x[mask] for x in data["football"]), power
        )
        records[["total", "margin"]] = centers
        records["power"] = power
        scales = np.column_stack(
            [p[:, 1] for p in _parameters(artifact, data["form"].iloc[indices])]
        )
    prices = []
    for j, i in enumerate(indices):
        selected = selections[i]
        total = selected.get("ratings") or selected["football" if football else "compact"]
        if football:
            raw = _football(artifact, centers[j], means[j], scales[j], data["lines"][i, 0])
            spread_mass, winner = calibration.apply_percentiles(
                raw.scores, raw.weights, *artifact["ranks"]
            )
            spread = ScoreDistribution(raw.scores, spread_mass)
            money, _ = _moneyline(raw.scores, winner, artifact["strength"])
            if "home_score" in games:
                result = chosen.iloc[j][["away_score", "home_score"]].to_numpy(float)
                ranks = calibration.percentiles(raw.scores, raw.weights, result)
                records.loc[
                    chosen.index[j], ["total_left", "total_right", "margin_left", "margin_right"]
                ] = ranks.ravel()
        else:
            spread = selected.get("team", total)
            money, odds = _moneyline(total.scores, total.weights, artifact["slope"])
            records.loc[chosen.index[j], "log_odds"] = odds
        prices.append(
            ScoreDistribution(total.scores, total.weights, {"spread": spread, "moneyline": money})
        )
    return prices, records


def _football(artifact, center, adjusted, scale, target):
    prior = _score_pairs(*np.column_stack([adjusted, scale]), ties=True)
    errors = artifact["errors"]
    scores, weights = prior.scores, prior.weights
    if len(errors) > 1:
        projected, mass = nfl.score_errors(errors, center, adjusted, scale)
        scores = np.vstack([scores, projected])
        weights = np.r_[(1 - ANALOG_SHARE) * weights, ANALOG_SHARE * mass]
    return ScoreDistribution(scores, calibration.anchor_score(scores, weights, target))


def _score_pairs(total: np.ndarray, margin: np.ndarray, *, ties: bool) -> ScoreDistribution:
    points, difference = [
        np.arange(
            np.floor(loc - thresholds.TAIL_SIGMAS * scale),
            np.ceil(loc + thresholds.TAIL_SIGMAS * scale) + 1,
        )
        for loc, scale in (total, margin)
    ]
    points = points[points >= 0]
    mass = []
    for values, (loc, scale) in zip((points, difference), (total, margin), strict=True):
        mass.append(ndtr((values + 0.5 - loc) / scale) - ndtr((values - 0.5 - loc) / scale))
    return _lattice((points, mass[0]), (difference, mass[1]), ties=ties)


def _lattice(total, margin, *, ties):
    points, p = total
    difference, q = margin
    allowed = (abs(difference[None, :]) <= points[:, None]) & (
        (points[:, None] + difference[None, :]) % 2 == 0
    )
    if not ties:
        allowed &= difference[None, :] != 0
    i, j = np.where(allowed)
    weight = p[i] * q[j]
    away = (points[i] - difference[j]) / 2
    home = points[i] - away
    return ScoreDistribution(np.column_stack((away, home)), weight / weight.sum())
