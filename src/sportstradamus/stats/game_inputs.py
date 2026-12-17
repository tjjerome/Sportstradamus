"""Point-in-time score inputs shared by the game model and the simulation."""

import pandas as pd

from sportstradamus.helpers import LazyArchive, team_code
from sportstradamus.helpers.io import LEAGUES_DIR, read_parquet_safe

# The replay paired independent sportsbooks, excluding pick'em apps and historical feeds
# that stored a game total in place of each team's implied points.
_BOOKS = {
    "betmgm",
    "betrivers",
    "betonlineag",
    "bovada",
    "circasports",
    "draftkings",
    "espnbet",
    "fanatics",
    "fanduel",
    "hardrockbet",
    "lowvig",
    "betus",
    "mybookieag",
    "pinnacle",
    "williamhill_us",
    "pointsbetus",
    "unibet_us",
}
_TOTAL_RANGE = {"NBA": (180, 280), "NFL": (29, 65)}
_RANGES = {"Totals": (0.5, 175), "Moneyline": (0.005, 0.995)}
# Two de-vigged win probabilities can differ from one by rounding at the source.
_PAIR_TOLERANCE = 0.002
_MIN_BOOKS = 3
# Quotes older than the replay's six-hour lookback are stale for this decision.
_MAX_AGE = pd.Timedelta(hours=6)
# Earlier basketball seasons may have only one overnight market snapshot.
OVERNIGHT = pd.Timedelta(hours=30)
archive = LazyArchive()


def nfl_schedule() -> pd.DataFrame:
    """The unfiltered schedule retained during the normal NFL update."""
    schedule = read_parquet_safe(LEAGUES_DIR / "nfl" / "schedule.parquet")
    if not schedule.empty:
        schedule["gameday"] = pd.to_datetime(schedule["gameday"])
    return schedule


def game_references(
    league: str,
    games: pd.DataFrame,
    scored_at: pd.Timestamp | None = None,
    *,
    max_age: pd.Timedelta = _MAX_AGE,
) -> pd.DataFrame:
    """Median paired total and home margin, aligned with games and strictly pre-decision."""
    fixtures = games[["date", "home", "away"]].reset_index(drop=True)
    starts = read_parquet_safe(LEAGUES_DIR / league.lower() / "game_starts.parquet")
    if not starts.empty:
        start = games["game_id"].map(starts.set_index("game_id")["start"])
    else:
        start = pd.Series(pd.NaT, index=games.index)
    if "Commence" in games:
        start = pd.to_datetime(games["Commence"], utc=True).dt.tz_localize(None).fillna(start)
    if scored_at is not None:
        start = start.fillna(scored_at).clip(upper=scored_at)
    fixtures["cutoff"] = start.to_numpy()
    fixtures["game_date"] = pd.to_datetime(fixtures.pop("date")).dt.normalize()
    fixtures.index.name = "fixture"
    sides = fixtures.reset_index().melt(
        id_vars=["fixture", "game_date", "cutoff"], var_name="side", value_name="entity"
    )
    books = _paired_books(league, sides, "Totals", max_age)
    summary = books.groupby("fixture").agg(
        total=("total", "median"),
        margin=("margin", "median"),
        observed_at=("observed_at", "max"),
        books=("book", "size"),
    )
    summary = summary.loc[summary.books.ge(_MIN_BOOKS)].reindex(fixtures.index)
    if league == "NBA" and scored_at is not None:
        money = _paired_books(league, sides, "Moneyline", max_age)
        chances = (money.home / (money.home + money.away)).groupby(money.fixture)
        summary["book_home"] = chances.median().where(chances.size().ge(_MIN_BOOKS))
    return summary.set_axis(games.index)


def _paired_books(league, sides, market, max_age):
    polls = archive.get_team_quotes(league, market, sides.game_date.dt.date)
    polls = polls.loc[polls["book"].isin(_BOOKS) & polls.ev.between(*_RANGES[market])].copy()
    codes = {code: team_code(league, code) for code in polls.entity.unique()}
    paired = polls.assign(entity=polls.entity.map(codes)).merge(sides, on=["game_date", "entity"])
    paired = paired.loc[
        paired.observed_at.ge(paired.cutoff - max_age) & paired.observed_at.lt(paired.cutoff)
    ].copy()
    # The two teams from a single poll can be stamped seconds apart.
    paired["poll"] = paired.observed_at.dt.floor("min")
    identity = ["fixture", "book", "poll"]
    latest = paired.sort_values(["observed_at", "ev"], ascending=[True, False]).drop_duplicates(
        [*identity, "side"], keep="last"
    )
    values = (
        latest.pivot(index=identity, columns="side", values="ev")
        .reindex(columns=["home", "away"])
        .dropna()
    )
    values["observed_at"] = latest.groupby(identity).observed_at.max()
    values["total"] = values.home + values.away
    values["margin"] = values.home - values.away
    valid = (
        values.total.between(*_TOTAL_RANGE[league])
        if market == "Totals"
        else (values.total - 1).abs().le(_PAIR_TOLERANCE)
    )
    return (
        values.loc[valid]
        .reset_index()
        .sort_values("observed_at")
        .drop_duplicates(["fixture", "book"], keep="last")
    )
