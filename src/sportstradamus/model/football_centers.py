"""Pregame NFL team, possession and passer forecasts for the full-game side markets."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sportstradamus.helpers.io import LEAGUES_DIR
from sportstradamus.helpers.text import BOARD_TEAMS
from sportstradamus.stats.weather_features import forecast_weather, history_weather

EFFICIENCY = {
    "plays_per_game": "pace",
    "epa_per_pass": "passing",
    "epa_allowed_per_pass": "pass_defense",
    "epa_per_rush": "rushing",
    "epa_allowed_per_rush": "rush_defense",
    "time_per_play": "clock",
    "pass_rate": "pass_rate",
}
# The passing prior is equivalent to roughly five games of competitive dropbacks.
DROPBACK_PRIOR = 150
PASS = ["adjusted_epa", "cpoe", "sack", "interception"]
# Team form spans twelve games, drives decay over six, passer skill over twelve.
TEAM_SPAN = 12
DRIVE_HALF = 6
QB_HALF = 12
CLUB_HALF = 8
DEFENSE_HALF = 9
# Two weeks of rest is enough for recovery. Longer than a month marks an offseason.
REST_CAP = 14
OFFSEASON = 30
# Weather exposure for outdoor stadiums.
CALM_WIND = 8
FREEZING = 32
# Heavy shrinkage for team estimates from a few seasons of play.
RIDGE = 160
TEAM_DAYS = 240
TEAM_START = "2022-01-01"
WEATHER_START = "2024-09-01"
# Regress the past two years' lines to a neutral team over six games.
POWER_DAYS = 120
LOOKBACK = pd.Timedelta(days=730)
GAMES_PRIOR = 6
# Fit a bounded response to prior market disagreement with 32 games of shrinkage.
GAP_CAP = 14
GAP_PRIOR = 32 * 3**2
MAX_RESPONSE = 0.75
# Similar games within a touchdown, discounted by a season.
KERNEL = 7
YEAR = 365


def _asof(games, key, source):
    left = games[["date", key]].sort_values("date")
    return (
        pd.merge_asof(
            left, source.sort_values("date"), on="date", by=key, allow_exact_matches=False
        )
        .set_axis(left.index)
        .reindex(games.index)
        .drop(columns=["date", key])
    )


def _passers(raw, games, schedule):
    plays = raw.dropna(subset="passer_player_id").sort_values("date")
    defense = plays.groupby(["date", "defteam"])[["qb_epa", "n"]].sum().reset_index()
    defense["allowed"] = (
        (defense.qb_epa / defense.n)
        .groupby(defense.defteam)
        .transform(lambda s: s.ewm(halflife=DEFENSE_HALF, min_periods=3).mean())
    )
    allowance = _asof(plays, "defteam", defense[["date", "defteam", "allowed"]])
    plays = plays.assign(adjusted_epa=plays.qb_epa - plays.n * allowance.allowed.fillna(0))

    def form(key, half):
        grouped = plays.groupby(["date", key])[[*PASS, "n"]].sum().reset_index()
        totals = grouped.groupby(key)[[*PASS, "n"]].transform(lambda s: s.ewm(halflife=half).sum())
        return grouped[["date", key]].join(totals[PASS].div(totals.n + DROPBACK_PRIOR, axis=0))

    player = form("passer_player_id", QB_HALF)
    team = form("posteam", CLUB_HALF)
    starts = pd.concat(
        [
            schedule[["gameday", side + "_team", side + "_qb_id"]].set_axis(
                ["date", "posteam", "passer_player_id"], axis=1
            )
            for side in ("home", "away")
        ]
    ).dropna()
    for side in ("home", "away"):
        club = games[["date", side]].rename(columns={side: "posteam"})
        latest = club.join(_asof(club, "posteam", starts))
        rate = _asof(latest.dropna(), "passer_player_id", player).reindex(games.index)
        yield rate
        yield rate - _asof(club, "posteam", team)


def _matchup(teamlog, games, form):
    logs = (
        teamlog.rename(columns=EFFICIENCY | {"gameday": "date"}).loc[lambda t: t.pace.gt(0)].copy()
    )
    logs["date"] = pd.to_datetime(logs.date)
    logs["team"] = logs.team.replace(BOARD_TEAMS["NFL"])
    logs = logs.sort_values("date")
    columns = list(EFFICIENCY.values())
    recent = logs.groupby("team")[columns].transform(lambda s: s.ewm(span=TEAM_SPAN).mean())
    teams = logs[["date", "team"]].join(recent)
    sides = [
        _asof(games.rename(columns={side: "team"}), "team", teams) for side in ("home", "away")
    ]
    pace = pd.concat([s.pace for s in sides], axis=1).mean(axis=1)
    features = [*sides, pace]
    for side, other in (sides, sides[::-1]):
        features.append(
            pace
            * (
                side.pass_rate * (side.passing + other.pass_defense)
                + (1 - side.pass_rate) * (side.rushing + other.rush_defense)
            )
        )
    for length in ("20", "5"):
        home = (form["home_scored_" + length] + form["away_allowed_" + length]) / 2
        away = (form["away_scored_" + length] + form["home_allowed_" + length]) / 2
        features.extend([home + away, home - away])
    rest = form[["home_rest", "away_rest"]]
    bounded = rest.clip(0, REST_CAP)
    return [
        form.assign(**bounded),
        *features,
        bounded.home_rest - bounded.away_rest,
        rest.max(axis=1).gt(OFFSEASON),
    ]


def inputs(
    teamlog: pd.DataFrame,
    games: pd.DataFrame,
    form: pd.DataFrame,
    schedule: pd.DataFrame,
    scored_at: pd.Timestamp | None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = pd.read_parquet(LEAGUES_DIR / "nfl" / "drive_efficiency.parquet")
    raw["date"] = pd.to_datetime(raw.game_date)
    drives = raw.drop_duplicates(["game_id", "posteam"]).dropna(subset="drives").sort_values("date")
    drives = drives.assign(points=7 * drives.td + 3 * drives.fg)
    features = _matchup(teamlog, games, form)
    for key in ("posteam", "defteam"):
        fields = ["drives", "distance", "points", "td", "fg", "turnover"]
        recent = drives.groupby(key)[fields].transform(lambda s: s.ewm(halflife=DRIVE_HALF).mean())
        by_team = drives[["date", key]].join(recent)
        for side in ("home", "away"):
            features.append(_asof(games.rename(columns={side: key}), key, by_team))
    features.extend(_passers(raw, games, schedule))
    weather = history_weather("NFL") if scored_at is None else forecast_weather("NFL", scored_at)
    w = weather.reindex(games.game_id)
    exposure = np.column_stack(
        [
            (w["weather wind"] - CALM_WIND).clip(lower=0) / 10,
            np.log1p(w["weather precip"]),
            w["weather temp"].lt(FREEZING),
        ]
    )
    sheltered = w["weather indoor"].eq(1) | w["weather retractable"].eq(1)
    exposure[sheltered | np.isnan(exposure).any(axis=1)] = 0
    return np.column_stack(features).astype(float), exposure


def previous_margins(schedule: pd.DataFrame, games: pd.DataFrame) -> np.ndarray:
    """Infer matchup strength from earlier games' spreads, including the home advantage."""
    obs = schedule.dropna(subset=["home_score", "spread_line"])
    teams = pd.Index(sorted(set(obs.home_team) | set(obs.away_team)))
    identity = np.eye(len(teams))
    diff = identity[teams.get_indexer(obs.home_team)] - identity[teams.get_indexer(obs.away_team)]
    x = np.column_stack([obs.location.eq("Home"), diff])
    prior = np.diag(np.r_[1e-6, np.full(len(teams), GAMES_PRIOR)])
    out = pd.Series(index=games.index, dtype=float)
    for day, group in games.groupby("date"):
        past = obs.gameday.between(day - LOOKBACK, day, inclusive="left")
        weights = np.exp2((obs.loc[past, "gameday"] - day).dt.days.to_numpy() / POWER_DAYS)
        weighted = x[past].T * weights
        strength = np.linalg.solve(
            prior + weighted @ x[past], weighted @ obs.loc[past, "spread_line"]
        )
        difference = (
            identity[teams.get_indexer(group.home)] - identity[teams.get_indexer(group.away)]
        )
        out.loc[group.index] = np.column_stack([~group.neutral, difference]) @ strength
    return out.to_numpy()


def fit_centers(
    games: pd.DataFrame,
    features: tuple[np.ndarray, np.ndarray],
    past: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> tuple:
    x, weather = features
    labels = [games.home_score + games.away_score, games.home_score - games.away_score]
    models = []
    for data, y, start in zip(
        (np.column_stack([x, weather]), x), labels, (WEATHER_START, TEAM_START), strict=True
    ):
        keep = games.date.ge(start)
        w = np.exp2((games.date[keep] - cutoff).dt.days / TEAM_DAYS)
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE)
        )
        models.append(model.fit(data[keep], y[keep], ridge__sample_weight=w))
    delta = (past["power"] - past.margin).clip(-GAP_CAP, GAP_CAP)
    weight = np.exp2((past.date - cutoff).dt.days / POWER_DAYS)
    response = ((weight * delta) @ past.error_margin) / ((weight @ delta**2) + GAP_PRIOR)
    return *models, np.clip(response, 0, MAX_RESPONSE)


def centers(
    fitted: tuple, features: tuple[np.ndarray, np.ndarray], power: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    total, margin, slope = fitted
    x, weather = features
    raw = np.column_stack([total.predict(np.column_stack([x, weather])), margin.predict(x)])
    adjusted = raw.copy()
    adjusted[:, 1] += slope * (power - raw[:, 1]).clip(-GAP_CAP, GAP_CAP)
    return raw, adjusted


def score_errors(
    past: pd.DataFrame, center: np.ndarray, adjusted: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer paired residuals to a matchup at the model's expected scale."""
    direction = np.where(past.margin >= 0, 1, -1)
    delta = np.column_stack([past.total - center[0], abs(past.margin) - abs(center[1])])
    age = (past.date - past.date.max()).dt.days.to_numpy()
    mass = np.exp(-0.5 * np.square(delta / KERNEL).sum(axis=1)) * np.exp2(age / YEAR)
    mass /= mass.sum()
    errors = np.column_stack([past.error_total, past.error_margin * direction])
    errors -= mass @ errors
    errors /= np.sqrt(mass @ errors**2)
    total, margin = (adjusted + errors * scale * [1, 1 if adjusted[1] >= 0 else -1]).T
    points = np.maximum(np.rint(0.5 * np.column_stack([total - margin, total + margin])), 0)
    return points, mass
