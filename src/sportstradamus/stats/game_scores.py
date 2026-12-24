"""Official game identity and score windows for game-line settlement."""

from collections import defaultdict
from collections.abc import Mapping

import pandas as pd

from sportstradamus.game_lines import PUSH, RESULT_NAMES, game_results
from sportstradamus.helpers import team_code
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe
from sportstradamus.model.game_line_model import completed_games
from sportstradamus.stats.base import Stats

# Each early window's last period or inning: a quarter-based league's first half ends after
# period two.
_WINDOW_END = {"1h": 2, "1p": 1, "1i": 1, "f5": 5}


def lineup_games(stat_data) -> dict[tuple[str, ...], list[tuple[str, str]]]:
    """Scheduled matchups keyed by date, home, away, with official IDs and start times."""
    league = stat_data.league
    listed = getattr(stat_data, "upcoming_games_by_date", {})
    if not listed:
        listed = {(team, row.get("gameday")): row for team, row in stat_data.upcoming_games.items()}
    games = defaultdict(list)
    for (team, date), row in listed.items():
        if date is None or not row.get("Home") or not row.get("Game ID"):
            continue
        home = team_code(league, team.rstrip("0123456789") if league == "MLB" else team)
        away = team_code(league, row["Opponent"])
        games[str(date)[:10], home, away].append((str(row["Game ID"]), row.get("Commence", "")))
    return games


def match_game(games: list[tuple[str, str]], commence: str | None) -> tuple[str, str] | None:
    """Use a unique game, or an exact scheduled time when two teams play twice."""
    if len(games) == 1:
        return games[0]
    if not games or not commence:
        return None
    start = pd.to_datetime(commence, utc=True)
    matching = [
        (game_id, time) for game_id, time in games if pd.to_datetime(time, utc=True) == start
    ]
    return matching[0] if len(matching) == 1 else None


def window_scores(league: str, window: str) -> pd.DataFrame:
    """Each completed game's score at the end of an early window, by game ID.

    NFL's columns are the teams' codes; every other league's are ``away_score`` and
    ``home_score``.
    """
    root = LEAGUES_DIR / league.lower()
    end = _WINDOW_END[window]
    if league == "NFL":
        scores = read_parquet_safe(root / "period_scores.parquet")
        if scores.empty:
            return pd.DataFrame()
        return (
            scores.loc[scores["qtr"].le(end)]
            .groupby(["game_id", "team"])["points"]
            .sum()
            .unstack("team")
        )
    if league == "MLB":
        box = read_parquet_safe(
            root / "pbp_box.parquet", columns=["game_id", "team", "inning", "runs"]
        )
        games = read_parquet_safe(root / "pbp_games.parquet", columns=["game_id", "away", "home"])
        if box.empty or games.empty:
            return pd.DataFrame()
        runs = box.loc[box["inning"].le(end)].groupby(["game_id", "team"])["runs"].sum()
        return pd.DataFrame(
            {
                f"{side}_score": runs.reindex(
                    pd.MultiIndex.from_frame(games[["game_id", side]])
                ).to_numpy()
                for side in ("away", "home")
            },
            index=games["game_id"],
        )
    scores = read_parquet_safe(
        root / "pbp_events.parquet",
        columns=["period", "order", "game_id", "away_score", "home_score"],
    )
    if scores.empty:
        return pd.DataFrame()
    return (
        scores.loc[scores["period"].eq(end)]
        .sort_values("order")
        .groupby("game_id")[["away_score", "home_score"]]
        .last()
    )


def half_history(stats: Stats) -> pd.DataFrame:
    """Only games with both an official final and a recorded halftime score."""
    games = completed_games(stats)
    scores = window_scores(stats.league, "1h")
    if scores.empty:
        return games.iloc[:0].assign(home_first=0, away_first=0)
    if stats.league == "NFL":
        points = scores.stack()
        for side in ("home", "away"):
            keys = pd.MultiIndex.from_frame(games[["game_id", side]])
            games[f"{side}_first"] = points.reindex(keys).to_numpy()
    else:
        games = games.join(
            scores.rename(columns={"home_score": "home_first", "away_score": "away_first"}),
            on="game_id",
        )
    return games.dropna(subset=["home_first", "away_first"])


class SettledGames:
    """Resolve explicit game predicates against completed full and segment scores."""

    def __init__(self, stats: Mapping):
        self.stats = stats
        self.finals: dict[str, pd.DataFrame] = {}
        self.periods: dict[tuple[str, str], pd.DataFrame] = {}
        self.starts: dict[str, dict] = {}

    def resolve(self, offer: Mapping) -> tuple[float, str] | None:
        """Actual total or home margin and the platform settlement category."""
        league, window = offer["League"], offer["Game Window"]
        if league not in self.finals:
            self.finals[league] = completed_games(self.stats[league]).set_index("game_id")
        finals = self.finals[league]
        game_id = self._game_id(finals, offer)
        if game_id is None:
            return None
        row = finals.loc[game_id]
        if window == "full":
            away, home = row["away_score"], row["home_score"]
        else:
            segment = self._segment(league, window, game_id, row)
            if segment is None:
                return None
            away, home = segment
        outcome = int(game_results(offer, away, home).item())
        result = (
            "half" if outcome == PUSH and offer["Game Tie"] == "half" else RESULT_NAMES[outcome]
        )
        actual = home + away if offer["Game Market"] == "total" else home - away
        return float(actual), result

    def _game_id(self, finals: pd.DataFrame, offer: Mapping) -> str | None:
        games = finals.loc[
            finals["date"].eq(pd.Timestamp(offer["Date"]).normalize())
            & finals["home"].eq(offer["Team"])
            & finals["away"].eq(offer["Opponent"])
        ]
        if offer.get("Game ID") in games.index:
            return str(offer["Game ID"])
        league = offer["League"]
        if len(games) > 1 and league not in self.starts:
            starts = read_parquet_safe(LEAGUES_DIR / league.lower() / "game_starts.parquet")
            self.starts[league] = (
                {} if starts.empty else starts.set_index("game_id")["start"].to_dict()
            )
        starts = self.starts.get(league, {})
        match = match_game(
            [(game, starts.get(game, "")) for game in games.index], offer.get("Commence")
        )
        return match[0] if match else None

    def _segment(self, league: str, window: str, game: str, row: pd.Series) -> tuple | None:
        key = league, window
        if key not in self.periods:
            self.periods[key] = window_scores(league, window)
        scores = self.periods[key]
        if game not in scores.index:
            return None
        columns = [row["away"], row["home"]] if league == "NFL" else ["away_score", "home_score"]
        segment = scores.loc[game].reindex(columns)
        return tuple(segment) if segment.notna().all() else None
