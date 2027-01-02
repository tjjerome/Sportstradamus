"""StatsNFL: NFL player stats loading, feature engineering, and prediction."""

import importlib.resources as pkg_resources
import json
from datetime import date, datetime, timedelta
from functools import cached_property
from http import HTTPStatus

import nflreadpy as nflr
import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.helpers import remove_accents, stat_cv, stat_dist
from sportstradamus.helpers.config import NFL_REGULAR_SEASON_WEEKS
from sportstradamus.helpers.io import (
    LEAGUES_DIR,
    VOLUME_STATS,
    atomic_write_parquet,
    read_gamelog,
    read_parquet_safe,
    write_gamelog,
)
from sportstradamus.helpers.plain_log import logger
from sportstradamus.helpers.text import BOARD_TEAMS
from sportstradamus.stats import (
    nfl_fp_team_weekly,
    nfl_fp_team_weekly_aggregate,
    nfl_fp_weekly,
)
from sportstradamus.stats.base import Stats
from sportstradamus.stats.combo_quote import ComboSpec
from sportstradamus.stats.comp_pool import COMP_POOL_MIN_PLAYERS, build_comps
from sportstradamus.stats.nfl_columns import (
    NFL_GAMELOG_COLUMNS,
    NFL_STAT_TYPES,
    NFL_TEAMLOG_COLUMNS,
)
from sportstradamus.stats.nfl_comp_profile import (
    compute_comp_profile,
    compute_fp_asof_features,
    lookback_windows,
)
from sportstradamus.stats.nfl_pbp_game import (
    empty_player_pbp_stats,
    player_pbp_stats,
    team_pbp_stats,
)
from sportstradamus.stats.volume import apply_volume_budget, load_volume_model_params

# Positions that actually accrue each market stat. Rows for other positions are
# all-zero (or wrong-population) noise that depresses MeanYr and inflates the zero
# fraction (Stage A1.6; passing-yards global mean read 38 vs 216 QB-only). Only the
# fantasy-points composites are absent (genuinely all-position — every player has a
# fantasy score). "qb yards"/"qb tds" are QB total-offense markets; "yards"/"tds"
# are skill scrimmage markets.
NFL_MARKET_POSITIONS = {
    # Passing + QB total offense — QB only
    "passing yards": {"QB"},
    "attempts": {"QB"},  # passing attempts
    "completions": {"QB"},
    "passing tds": {"QB"},
    "passing first downs": {"QB"},
    "interceptions": {"QB"},
    "sacks taken": {"QB"},
    "qb yards": {"QB"},  # pass+rush yards — a QB market
    "qb tds": {"QB"},  # pass+rush TDs — a QB market
    # Rushing — QB + RB (QBs scramble; excluding them skews scramble games)
    "rushing yards": {"QB", "RB"},
    "carries": {"QB", "RB"},
    "rushing tds": {"QB", "RB"},
    # Receiving + skill scrimmage — WR + RB + TE (no QB)
    "receiving yards": {"WR", "RB", "TE"},
    "targets": {"WR", "RB", "TE"},
    "receptions": {"WR", "RB", "TE"},
    "receiving tds": {"WR", "RB", "TE"},
    "yards": {"WR", "RB", "TE"},  # rush+rec scrimmage yards
    "tds": {"WR", "RB", "TE"},  # rush+rec TDs
}

# Fantasy scoring is one all-position formula (see update()), but the components a
# book actually quotes are not, so the component sum is specified per position.
# Measured over the 2025 NFL season, per (player, gameday), quote coverage and mean
# points contributed:
#
#   QB  passing yards 82%/7.42  passing tds 81%/4.90  interceptions 81%/-0.58
#       rushing yards 79%/1.49  tds 82%/0.98          receptions 0%/0.01
#   RB  rushing yards 71%/3.62  receiving yards 62%/1.20  receptions 63%/0.79  tds 98%/1.99
#   WR  receiving yards 74%/3.22  receptions 72%/1.28  tds 98%/1.24  rushing yards 5%/0.08
#   TE  receiving yards 64%/2.27  receptions 63%/1.11  tds 98%/1.11  rushing yards 1%/0.03
#
# Admission is all-or-nothing, so a term that is structurally ~0 for a position and
# essentially unquoted there would reject the whole position: WR/TE rushing yards and
# QB receiving yards/receptions are dropped for that reason, at a cost under 0.1 points
# against a ~7-point sd. `fumbles lost` is quoted on one gameday all season and is
# dropped everywhere (a QB gives up 0.34 points to it); so are the three 2-pt
# conversion terms, which no book prices. `yards` and `qb yards` are quoted as
# composites but stopped archiving after 2023, so the sum runs off the split markets.
NFL_FANTASY_COMPONENTS = {
    "QB": ("passing yards", "passing tds", "interceptions", "rushing yards", "tds"),
    "RB": ("rushing yards", "receiving yards", "receptions", "tds"),
    "WR": ("receiving yards", "receptions", "tds"),
    "TE": ("receiving yards", "receptions", "tds"),
}

# Points per unit, straight off the update() scoring formulas. `receptions` is the
# only weight the two platforms disagree on.
NFL_FANTASY_WEIGHTS = {
    "passing yards": 0.04,
    "passing tds": 4.0,
    "interceptions": -1.0,
    "rushing yards": 0.1,
    "receiving yards": 0.1,
    "tds": 6.0,
}
NFL_FANTASY_RECEPTION_POINTS = {
    "fantasy points prizepicks": 1.0,
    "fantasy points underdog": 0.5,
}
# Points per fumble lost. No book quotes the stat, so the quoted component sum leaves it
# out; the simulation's box score holds it.
NFL_FANTASY_FUMBLE_POINTS = {
    "fantasy points prizepicks": -1.0,
    "fantasy points underdog": -2.0,
}

# As-of columns a stored row keeps as it was built: today's player table would give an old
# row today's age, and the flag says what the row was built from.
_AS_BUILT_ASOF = ["age_asof", "height_asof", "bmi_asof", "public_enrichment_available_asof"]

# nflverse delivers the advanced-stat columns (yards per carry, passer
# rating, the target-share metrics, ...) as object-dtype numeric strings. Every
# gamelog column EXCEPT these identifier / categorical / boolean ones is coerced
# to numeric on load and update (see StatsNFL._coerce_numeric_gamelog); leaving
# them as strings crashes base_profile's tail(5).mean() short-window aggregate.
_NON_NUMERIC_GAMELOG_COLS = frozenset(
    {
        "player id",
        "player display name",
        "position",
        "position group",
        "team",
        "season type",
        "opponent",
        "gameday",
        "game id",
        "home",
    }
)

# The rushing budget of get_volume_stats, measured on the historical gamelog.
_UNMODELED_CARRY_RESERVE: int = 6  # mean carries for rank-3+ rushers per game
_CARRY_CAP: int = 40  # absolute single-player carry ceiling per game

# Gamelog lookback window for data hygiene: drop rows older than this many days
# (~6 seasons). Keeping more than 6 seasons of NFL data inflates storage and
# includes pre-analytics-era play-by-play that is noisier than modern data.
_GAMELOG_RETENTION_DAYS: int = 2191  # 6 * 365 + 1 leap day

# nflverse creates a season's FTN charting and weekly PFR files only once its first
# games are charted, so for a while after the opener a 404 on them means "not yet".
# Two weeks clears FTN's 48 h charting lag with room for PFR; a 404 past that means
# the release moved, and the backfill fails loud.
NFLVERSE_PUBLISH_GRACE_DAYS: int = 14

# Weekly PFR columns the pbp stats read; the empty stand-in carries them until the
# season's PFR files exist.
_PFR_WEEKLY_COLUMNS: list[str] = [
    "pfr_player_name",
    "team",
    "opponent",
    "week",
    "times_pressured",
    "rushing_broken_tackles",
    "receiving_broken_tackles",
    "rushing_yards_after_contact_avg",
    "receiving_drop_pct",
    "passing_drop_pct",
]

# nflverse's FTN charting starts with 2022; load_ftn_charting refuses any earlier season.
_FTN_FIRST_SEASON: int = 2022

# Play-by-play 0/1 columns the per-game aggregates use as boolean masks.
_PBP_FLAG_COLUMNS = ["pass", "rush", "qb_hit", "sack", "qb_dropback", "pass_attempt"]
# Play-by-play columns holding a team code, respelled to the gamelog's codes.
_PBP_TEAM_COLUMNS = ["home_team", "away_team", "posteam"]
# A play snapped this many yards or fewer from the goal line is a red-zone play.
_REDZONE_YARDLINE: int = 20

# Team-week columns fed only by FTN charting (read_thrown, n_blitzers) and only by weekly
# PFR (times_pressured). A charted game always has first-read passes and blitzes, and a
# PFR-covered one pressures, so all zero means the team-week was parsed before its game
# reached that source.
_FTN_TEAM_COLUMNS: list[str] = [
    "first_read_success_rate",
    "first_read_success_rate_allowed",
    "first_read_epa",
    "first_read_epa_allowed",
    "blitz_rate",
    "epa_per_blitz",
    "epa_allowed_per_blitz",
]
_PFR_TEAM_COLUMNS: list[str] = ["pressure_per_pass", "pressure_allowed_per_pass"]
# The player columns the same two sources feed.
_LATE_SOURCE_PLAYER_COLUMNS: list[str] = [
    "first read targets per route run",
    "first read target share",
    "receiver drops",
    "breakaway yards",
    "broken tackles",
    "drop rate",
]

# KNN comp-pool usage gate: removes very low-usage players who would pollute the
# nearest-neighbor set with small-sample noise.
_COMP_POOL_MIN_USAGE_PERCENTILE: float = 0.25  # bottom quartile filtered out

# BallTree KNN comp count bounds. min_comps prevents degenerate 1-comp
# matches; max_comps caps the neighborhood to avoid averaging over
# players who are barely similar.
_COMP_KNN_MIN: int = 5
_COMP_KNN_MAX: int = 15

# Per-market position-number filters for load_volume_model_params.
# Numbers correspond to self.positions = ["QB","WR","RB","TE"] (index+1):
#   QB=1, WR=2, RB=3, TE=4. Must mirror NFL_MARKET_POSITIONS (name→number).
_VOLUME_MARKET_POSITION_FILTER: dict[str, list[int]] = {
    "attempts": [1],  # QB only
    "carries": [1, 3],  # QB + RB (QBs scramble)
    "targets": [2, 3, 4],  # WR + RB + TE
}


class StatsNFL(Stats):
    """NFL gamelog, profiles and features."""

    def __init__(self):
        super().__init__()
        self.season_start = datetime(2026, 9, 10).date()
        self.gamelog = pd.DataFrame(columns=list(NFL_GAMELOG_COLUMNS))
        self.teamlog = pd.DataFrame(columns=list(NFL_TEAMLOG_COLUMNS))
        # Every game of the season as _update fetched it. Empty until one runs: a live league
        # whose update window is shut is scored without an update.
        self.schedule = pd.DataFrame()
        self.stat_types = {group: list(columns) for group, columns in NFL_STAT_TYPES.items()}
        self.volume_stats = VOLUME_STATS["NFL"]
        self.depth_quoted_markets = frozenset(NFL_FANTASY_RECEPTION_POINTS)
        # The season whose plays ``parse_pbp`` holds; None until an update's first parse.
        self.pbp_season: int | None = None
        self.positions = ["QB", "WR", "RB", "TE"]
        self.league = "NFL"
        self.log_strings = {
            "game": "game id",
            "date": "gameday",
            "player": "player display name",
            "usage": "snap pct",
            "usage_sec": "route participation",
            "position": "position",
            "team": "team",
            "opponent": "opponent",
            "home": "home",
            "win": "WL",
            "score": "points",
        }
        self.usage_stat = "snap pct"
        self.tiebreaker_stat = "route participation short"
        self._sched_index: pd.DataFrame | None = None
        self._comp_cache: dict[tuple[int, int | None], pd.DataFrame] = {}
        self._fp_team_feature_cache: dict[
            tuple[int, int], tuple[pd.DataFrame | None, pd.DataFrame | None]
        ] = {}
        self._fp_asof_cache: dict[tuple[int, int], pd.DataFrame | None] = {}

    def _market_position_filter(self, gamelog: pd.DataFrame, market: str) -> pd.DataFrame:
        """Restrict the training gamelog to positions that accrue ``market``'s stat.

        Overrides the base no-op hook. Markets absent from ``NFL_MARKET_POSITIONS``
        (the fantasy-points composites) keep all four positions. See Stage A1.6 in
        docs/archive/gbdt_mean_regression_plan.md.
        """
        eligible = NFL_MARKET_POSITIONS.get(market)
        if eligible is None:
            return gamelog
        return gamelog.loc[gamelog[self.log_strings["position"]].isin(eligible)]

    def _coerce_numeric_gamelog(self):
        """Coerce numeric-as-string gamelog columns to numeric dtype in place.

        The nflverse advanced-stat columns arrive as object-dtype numeric
        strings. Uncoerced, they survive base_profile's numeric_only=True
        aggregate by being silently dropped, but crash the short-window
        tail(5).mean() aggregate (no numeric_only argument available). Coerce
        every column except the known identifier/categorical/boolean columns;
        unparseable values become NaN (downstream code fills them with 0).
        """
        numeric_cols = [c for c in self.gamelog.columns if c not in _NON_NUMERIC_GAMELOG_COLS]
        self.gamelog[numeric_cols] = self.gamelog[numeric_cols].apply(
            pd.to_numeric, errors="coerce"
        )

    def load(self):
        """Read the NFL gamelog bundle and apply NFL-specific cleanup.

        Differs from the base :meth:`Stats.load` in two ways:

        * The ``players`` payload is only assigned when non-empty, so a
          stale or corrupt read does not blow away a previously populated
          roster snapshot.
        * The gamelog object-dtype numeric columns are coerced to real
          numeric dtypes before downstream feature engineering.
        """
        nfl_data = read_gamelog("nfl")
        self.gamelog = nfl_data["gamelog"]
        self.teamlog = nfl_data["teamlog"]
        players = nfl_data["players"]
        if (isinstance(players, pd.DataFrame) and not players.empty) or (
            isinstance(players, dict) and players
        ):
            self.players = players
        self._coerce_numeric_gamelog()
        self._adopt_logged_opener()

    def _update(self):
        self.pbp_season = None
        # QW-4 gametime / own rest / opp rest were reverted 2026-06-20 (the
        # PrimeTime/RestDiff features they fed carried zero importance). Shed them
        # from any pre-revert cache so the ``isna().any`` backfill selector below
        # doesn't flag every historical row -- they were NaN across all of it.
        self.gamelog = self.gamelog.drop(
            columns=["gametime", "own rest", "opp rest"], errors="ignore"
        )
        nfl_data = self._fetch_player_stats()
        snaps = self._fetch_snap_counts()
        sched = self.fetch_schedule()
        self.schedule = sched
        self._compute_upcoming_games(sched)
        if sched.empty:
            # A new row takes its opponent and game from the schedule. Every run fetches the
            # season's stat lines again, so the rows this one would add wait for the next.
            nfl_data = nfl_data.iloc[:0]
        nfl_data = self._assemble_gamelog_frame(nfl_data, sched, snaps)
        if not nfl_data.empty:
            self._enrich_new_rows(nfl_data)
        held = self.gamelog
        if held.empty:
            # A gamelog never loaded is the constructor's, object in every column for want of
            # a row. Its first rows' number columns keep their type; pandas 3 would have the
            # empty frame's win.
            numbers = nfl_data.select_dtypes("float").columns.intersection(held.columns)
            held = held.astype(nfl_data.dtypes[numbers])
        self.gamelog = (
            pd.concat([held, nfl_data], ignore_index=True)
            .drop_duplicates(["season", "week", "player id"], ignore_index=True)
            .reset_index(drop=True)
        )
        self.gamelog["player display name"] = self.gamelog["player display name"].apply(
            remove_accents
        )
        self._load_player_ids()
        self._reopen_late_source_weeks()
        teamDataList = self._backfill_missing_rows(sched)
        self._finalize_logs(teamDataList)
        if self._full_clean_due():
            self.gamelog["player display name"] = self.gamelog["player display name"].apply(
                remove_accents
            )
            self._enrich_team_markets(self.gamelog)

        self._coerce_numeric_gamelog()
        self._recount_passing_first_downs()

        write_gamelog("nfl", self.gamelog, self.teamlog, self.players)

    def _recount_passing_first_downs(self):
        """Take each stored game's passing first downs from the league's period store.

        A row stored before 2027 missed every gain of exactly the distance, and the store
        reads the season's plays again each night, as nflverse corrects them. A game it does
        not hold yet keeps the play-by-play's own count.
        """
        game = ["season", "week", "player id"]
        plays = read_parquet_safe(
            LEAGUES_DIR / "nfl" / "periodlog.parquet", columns=[*game, "passing first downs"]
        )
        if plays.empty:
            return
        counted = self.gamelog[game].merge(
            plays.groupby(game, as_index=False)["passing first downs"].sum(), how="left"
        )["passing first downs"]
        self.gamelog["passing first downs"] = counted.fillna(
            self.gamelog["passing first downs"].reset_index(drop=True)
        ).to_numpy()

    def _fetch_player_stats(self):
        cols = [
            "player_id",
            "player_display_name",
            "position_group",
            "team",
            "season",
            "week",
            "season_type",
            "completions",
            "attempts",
            "passing_yards",
            "passing_tds",
            "interceptions",
            "sacks",
            "sack_fumbles",
            "sack_fumbles_lost",
            "passing_2pt_conversions",
            "carries",
            "rushing_yards",
            "rushing_tds",
            "rushing_fumbles",
            "rushing_fumbles_lost",
            "rushing_2pt_conversions",
            "receptions",
            "targets",
            "receiving_yards",
            "receiving_tds",
            "receiving_fumbles",
            "receiving_fumbles_lost",
            "receiving_2pt_conversions",
            "target_share",
            "air_yards_share",
            "wopr",
        ]
        try:
            nfl_data = nflr.load_player_stats().to_pandas()
        # nflreadpy raises ConnectionError for whatever the network did, and the cache an
        # OSError of its own. Anything else is a mistake of ours, not a week without games.
        except OSError as exc:
            logger.warning("load_player_stats() failed: %s", exc)
            return pd.DataFrame(columns=cols)
        nfl_data["interceptions"] = (
            nfl_data["passing_interceptions"].fillna(0).infer_objects(copy=False)
        )
        nfl_data["sacks"] = nfl_data["sacks_suffered"].fillna(0).infer_objects(copy=False)
        return nfl_data[cols]

    def _fetch_snap_counts(self):
        try:
            snaps = nflr.load_snap_counts().to_pandas()
        except OSError as exc:
            logger.warning("load_snap_counts() failed: %s", exc)
            snaps = pd.DataFrame(
                columns=[
                    "game_id",
                    "pfr_game_id",
                    "season",
                    "game_type",
                    "week",
                    "player",
                    "pfr_player_id",
                    "position",
                    "team",
                    "opponent",
                    "offense_snaps",
                    "offense_pct",
                    "defense_snaps",
                    "defense_pct",
                    "st_snaps",
                    "st_pct",
                ]
            )
        return snaps

    def fetch_schedule(self) -> pd.DataFrame:
        """The season's nflverse schedule under the gamelog's team codes."""
        try:
            # nflreadpy downloads all seasons before filtering. Keep the history for weekly fits.
            sched = nflr.load_schedules(True).to_pandas()
        except OSError as exc:
            logger.warning(
                "Failed to fetch NFL schedule data (%s); upcoming games and new game rows "
                "wait for the next run",
                exc,
            )
            # ``gametime`` too: ``nfl_kickoffs`` reads it off even an empty schedule.
            sched = pd.DataFrame(
                columns=["away_team", "home_team", "gameday", "gametime", "week", "game_id"]
            )
        if sched.empty:
            return sched
        teams = ["away_team", "home_team"]
        sched[teams] = sched[teams].replace(BOARD_TEAMS["NFL"])
        atomic_write_parquet(sched, LEAGUES_DIR / "nfl" / "schedule.parquet")
        return sched.loc[sched["season"].eq(self.season_start.year)].copy()

    def _compute_upcoming_games(self, sched):
        upcoming_games = sched.loc[
            pd.to_datetime(sched["gameday"]).dt.date >= datetime.today().date(),
            ["gameday", "away_team", "home_team", "week", "game_id"],
        ].rename(columns={"game_id": "Game ID"})
        if not upcoming_games.empty:
            # Playoff games run past the regular-season schedule (week 19+).
            upcoming_games["playoff"] = upcoming_games["week"] > NFL_REGULAR_SEASON_WEEKS
            df1 = upcoming_games.rename(columns={"home_team": "Team", "away_team": "Opponent"})
            df2 = upcoming_games.rename(columns={"away_team": "Team", "home_team": "Opponent"})
            df1["Home"] = True
            df2["Home"] = False
            upcoming_games = pd.concat([df1, df2]).sort_values("gameday")
            fields = ["Opponent", "Home", "gameday", "playoff", "Game ID"]
            # A short-week game's props post before the team's next game kicks off, so a
            # dated offer reads its own game, not the next one.
            self.upcoming_games_by_date = upcoming_games.set_index(["Team", "gameday"], drop=False)[
                fields
            ].to_dict(orient="index")
            self.upcoming_games = (
                upcoming_games.groupby("Team")
                .head(1)
                .set_index("Team")
                .sort_index()[fields]
                .to_dict(orient="index")
            )

    def _schedule_context(self, stats, date, games):
        """QW-4: emit the ``Weekday`` game-script feature (game date day-of-week).

        Historical reads the realized gamelog row for ``date``; upcoming reads each
        player's own game in ``games``. Both derive Weekday from the game date, so they
        agree.
        """
        if date < datetime.today().date():
            todays = (
                self.gamelog.loc[pd.to_datetime(self.gamelog["gameday"]).dt.date == date]
                .drop_duplicates("player display name")
                .set_index("player display name")
            )
            gameday = pd.to_datetime(todays["gameday"]).reindex(stats.index)
        else:
            gameday = pd.to_datetime(pd.Series({p: games[p].get("gameday") for p in stats.index}))

        stats["Weekday"] = gameday.dt.dayofweek

    def _playoff_flag(self, stats, date, games):
        """Flag postseason games from the gamelog ``season type`` (historical) or the
        schedule-derived ``playoff`` bool of each player's own game in ``games`` (upcoming).
        """
        if date < datetime.today().date():
            todays = (
                self.gamelog.loc[pd.to_datetime(self.gamelog["gameday"]).dt.date == date]
                .drop_duplicates("player display name")
                .set_index("player display name")
            )
            playoff = todays["season type"].reindex(stats.index) == "POST"
        else:
            playoff = pd.Series({p: bool(games[p].get("playoff")) for p in stats.index})
        stats["Playoff"] = playoff.astype(int)

    def _series_context(self, stats, date, teams, opponents, games):
        """NFL playoffs are single-elimination: every postseason game is win-or-go-home
        for both sides and a win clinches advancement, so there is no multi-game series
        record. FacingElimination and CanClinch both collapse onto the Playoff flag.
        """
        stats["SeriesWins"] = 0
        stats["SeriesLosses"] = 0
        stats["FacingElimination"] = stats["Playoff"]
        stats["CanClinch"] = stats["Playoff"]

    def _assemble_gamelog_frame(self, nfl_data, sched, snaps):
        # Spelled as fetch_schedule spells them, ahead of the join on team below.
        nfl_data["team"] = nfl_data["team"].replace(BOARD_TEAMS["NFL"])
        # Attach each row's gameday from the schedule -- home and away side both map
        # their team to `team` so the merge reaches every player row. Keys are named: a bare
        # merge once fell back to week alone, so game lines were read under the week's first day.
        sched_long = pd.concat(
            [
                sched.rename(columns={"home_team": "team"}),
                sched.rename(columns={"away_team": "team"}),
            ]
        )[["team", "week", "gameday"]]
        nfl_data = nfl_data.merge(sched_long, on=["team", "week"], how="left")
        nfl_data = nfl_data.loc[nfl_data["position_group"].isin(["QB", "WR", "RB", "TE"])]
        # PFR labels the Bengals' backs HB; the snap merge below would drop their every game.
        snaps = snaps.loc[snaps["position"].isin(["QB", "WR", "RB", "HB", "TE"])]
        snaps["player_display_name"] = snaps["player"].map(remove_accents)
        snaps["snap_pct"] = snaps["offense_pct"]
        snaps = snaps[["player_display_name", "season", "week", "snap_pct"]]

        nfl_data["player_display_name"] = nfl_data["player_display_name"].map(remove_accents)

        nfl_data = nfl_data.merge(snaps, on=["player_display_name", "season", "week"])

        nfl_data["fumbles"] = (
            nfl_data["sack_fumbles"] + nfl_data["rushing_fumbles"] + nfl_data["receiving_fumbles"]
        )
        nfl_data["fumbles_lost"] = (
            nfl_data["sack_fumbles_lost"]
            + nfl_data["rushing_fumbles_lost"]
            + nfl_data["receiving_fumbles_lost"]
        )
        nfl_data["yards"] = nfl_data["receiving_yards"] + nfl_data["rushing_yards"]
        nfl_data["qb_yards"] = nfl_data["passing_yards"] + nfl_data["rushing_yards"]
        nfl_data["tds"] = nfl_data["rushing_tds"] + nfl_data["receiving_tds"]
        nfl_data["qb_tds"] = nfl_data["rushing_tds"] + nfl_data["passing_tds"]

        nfl_data["fantasy_points_prizepicks"] = (
            nfl_data["passing_yards"] / 25
            + nfl_data["passing_tds"] * 4
            - nfl_data["interceptions"]
            + nfl_data["yards"] / 10
            + nfl_data["tds"] * 6
            + nfl_data["receptions"]
            - nfl_data["fumbles_lost"]
            + nfl_data["passing_2pt_conversions"] * 2
            + nfl_data["rushing_2pt_conversions"] * 2
            + nfl_data["receiving_2pt_conversions"] * 2
        )

        nfl_data["fantasy_points_underdog"] = (
            nfl_data["passing_yards"] / 25
            + nfl_data["passing_tds"] * 4
            - nfl_data["interceptions"]
            + nfl_data["yards"] / 10
            + nfl_data["tds"] * 6
            + nfl_data["receptions"] / 2
            - nfl_data["fumbles_lost"] * 2
            + nfl_data["passing_2pt_conversions"] * 2
            + nfl_data["rushing_2pt_conversions"] * 2
            + nfl_data["receiving_2pt_conversions"] * 2
        )

        nfl_data["fantasy_points_parlayplay"] = (
            nfl_data["passing_yards"] / 20
            + nfl_data["passing_tds"] * 5
            - nfl_data["interceptions"] * 5
            + nfl_data["yards"] / 5
            + nfl_data["tds"] * 5
            - nfl_data["fumbles_lost"] * 3
        )

        nfl_data["yards_per_target"] = nfl_data["receiving_yards"] / nfl_data["targets"]

        nfl_data.rename(columns=lambda x: x.replace("_", " "), inplace=True)
        nfl_data.rename(columns={"position group": "position"}, inplace=True)
        nfl_data[["target share", "air yards share", "wopr", "yards per target"]] = (
            nfl_data[["target share", "air yards share", "wopr", "yards per target"]]
            .fillna(0)
            .infer_objects(copy=False)
        )
        return nfl_data

    def _enrich_new_rows(self, nfl_data):
        # Only enrich rows that will survive the post-concat
        # drop_duplicates below. Without this filter the bulk path
        # still wins, but most of the work is thrown away when the
        # cached gamelog already covers the (season, week, player) tuple.
        cached_keys: set[tuple] = set()
        if {"season", "week", "player id"}.issubset(self.gamelog.columns):
            cached_keys = set(
                zip(
                    self.gamelog["season"],
                    self.gamelog["week"],
                    self.gamelog["player id"],
                    strict=False,
                )
            )
        if cached_keys:
            new_mask = np.fromiter(
                (
                    key not in cached_keys
                    for key in zip(
                        nfl_data["season"],
                        nfl_data["week"],
                        nfl_data["player id"],
                        strict=False,
                    )
                ),
                dtype=bool,
                count=len(nfl_data),
            )
        else:
            new_mask = None
        self._enrich_team_markets(nfl_data, mask=new_mask)

    def _load_player_ids(self):
        skill = nflr.load_ff_playerids().to_pandas()
        skill = skill.loc[skill["position"].isin(["QB", "RB", "WR", "TE"])]
        skill.name = skill.name.apply(remove_accents)
        self.players = skill.loc[(skill["team"] != "FA") & (skill["team"] != "FA*")]
        # Player-id table codes that differ from the gamelog's. Every current team must map:
        # an unmapped code reaches _rescale_team_carries as a team the profiles never saw.
        self.players.team = self.players.team.replace(
            {
                "NOS": "NO",
                "GBP": "GB",
                "TBB": "TB",
                "SFO": "SF",
                "KCC": "KC",
                "LVR": "LV",
                "JAC": "JAX",
                "NEP": "NE",
            }
        )
        # parse_pbp resolves gamelog names through this map, so it covers everyone who ever
        # played, not just the roster: a player who left the league used to get
        # _empty_player_pbp_stats on every past game. A rostered id wins a same-name collision.
        ids = skill[["name", "gsis_id"]].dropna()
        ids.index = ids.name
        self.ids = ids.gsis_id.to_dict()
        rostered = self.players[["name", "gsis_id"]].dropna()
        rostered.index = rostered.name
        self.ids.update(rostered.gsis_id.to_dict())
        self.players = self.players.drop_duplicates("name")
        self.players.index = self.players["name"]
        self.players = self.players[["age", "height", "weight", "team", "position"]]

    def _reopen_late_source_weeks(self, seasons: list[int] | None = None):
        """Send this season's team-weeks parsed before FTN or PFR held their game back to parse.

        Both sources trail the pbp by days and the backfill parses a team-week once, so a
        team-week parsed early keeps zeros in every column that source feeds (prod ingests
        within hours of a game, so every week it holds was parsed early). A team-week whose
        columns from one source are all zero while that source now holds the game loses
        its team row and gets NaN in its players' source-fed columns, which puts both
        back through :meth:`_backfill_missing_rows`. Nothing is fetched while no team-week
        reads zero. ``seasons`` names past seasons for a dev-side one-off heal; the update
        leaves it unset, since FTN reads zero on every pre-2022 team-week and a past season
        would fetch every run.
        """
        team_week = ["season", "week", "team"]
        for season in seasons or (self.season_start.year,):
            team = self.teamlog.loc[self.teamlog.season == season].assign(
                ftn_zero=lambda t: t[_FTN_TEAM_COLUMNS].eq(0).all(axis=1),
                pfr_zero=lambda t: t[_PFR_TEAM_COLUMNS].eq(0).all(axis=1),
            )
            if not (team.ftn_zero | team.pfr_zero).any():
                continue
            games = self.gamelog[[*team_week, "game id"]].drop_duplicates(team_week)
            team = team.merge(games, on=team_week)
            ftn_games, pfr_games = self._late_source_games(season)
            stale = team.loc[
                (team.ftn_zero & team["game id"].isin(ftn_games))
                | (team.pfr_zero & team["game id"].isin(pfr_games)),
                team_week,
            ]
            if stale.empty:
                continue
            logger.info(
                "Re-parsing %d NFL %d team-weeks that FTN or PFR published late", len(stale), season
            )
            flagged = self.gamelog.merge(stale, how="left", indicator=True)["_merge"].eq("both")
            self.gamelog.loc[flagged.to_numpy(), _LATE_SOURCE_PLAYER_COLUMNS] = np.nan
            kept = self.teamlog.merge(stale, how="left", indicator=True)
            self.teamlog = kept.loc[kept["_merge"].eq("left_only")].drop(columns="_merge")

    def _late_source_games(self, season: int) -> tuple[set[str], set[str]]:
        """Game ids the season's FTN charting and weekly PFR files hold; empty while unpublished."""
        ftn: set[str] = set()
        if season >= _FTN_FIRST_SEASON:
            try:
                ftn = set(nflr.load_ftn_charting(season).to_pandas()["nflverse_game_id"])
            except ConnectionError as exc:
                self._raise_unless_unpublished(exc, season)
        try:
            # The rush and rec files publish with this one, and every game has a passer.
            passing = nflr.load_pfr_advstats(season, stat_type="pass", summary_level="week")
            pfr = set(passing.to_pandas()["game_id"])
        except ConnectionError as exc:
            self._raise_unless_unpublished(exc, season)
            pfr = set()
        return ftn, pfr

    def _backfill_missing_rows(self, sched):
        missing_rows = self.gamelog.loc[self.gamelog.isna().any(axis=1)]
        team_rows = {}
        for i, row in tqdm(
            missing_rows.iterrows(), desc="Updating NFL data", unit="game", total=len(missing_rows)
        ):
            self._backfill_schedule_fields(i, row, sched)
            self._backfill_player_pbp(i, row)
            team_week = (row["season"], row["week"], row["team"])
            logged_teams = self.teamlog.loc[
                (self.teamlog.season == row.season) & (self.teamlog.week == row.week), "team"
            ].to_list()
            if row["team"] not in logged_teams and team_week not in team_rows:
                teamData = {
                    "season": row.season,
                    "week": row.week,
                    "team": row["team"],
                    "gameday": self.gamelog.at[i, "gameday"],
                }
                teamData.update(self.parse_pbp(row["week"], row["team"], row["season"]))
                team_rows[team_week] = teamData
        return list(team_rows.values())

    def _backfill_schedule_fields(self, i, row, sched):
        if row["opponent"] != row["opponent"]:
            if row["team"] in sched.loc[sched["week"] == row["week"], "home_team"].unique():
                self.gamelog.at[i, "home"] = True
                self.gamelog.at[i, "opponent"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["home_team"] == row["team"]),
                    "away_team",
                ].values[0]
                self.gamelog.at[i, "gameday"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["home_team"] == row["team"]),
                    "gameday",
                ].values[0]
                self.gamelog.at[i, "game id"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["home_team"] == row["team"]),
                    "game_id",
                ].values[0]
            else:
                self.gamelog.at[i, "home"] = False
                self.gamelog.at[i, "opponent"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["away_team"] == row["team"]),
                    "home_team",
                ].values[0]
                self.gamelog.at[i, "gameday"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["away_team"] == row["team"]),
                    "gameday",
                ].values[0]
                self.gamelog.at[i, "game id"] = sched.loc[
                    (sched["week"] == row["week"]) & (sched["away_team"] == row["team"]),
                    "game_id",
                ].values[0]

    def _backfill_player_pbp(self, i, row):
        if row.isna().any():
            playerData = self.parse_pbp(
                row["week"], row["team"], row["season"], row["player display name"]
            )
            for k, v in playerData.items():
                self.gamelog.at[i, k.replace("_", " ")] = np.nan_to_num(v)

    def _finalize_logs(self, teamDataList):
        self.teamlog = pd.concat(
            [self.teamlog, pd.DataFrame.from_records(teamDataList)], ignore_index=True
        )
        self.teamlog = self.teamlog.sort_values("gameday").fillna(0).infer_objects(copy=False)
        self.gamelog = self.gamelog.sort_values("gameday")

        six_years_ago = datetime.today().date() - timedelta(days=_GAMELOG_RETENTION_DAYS)
        self.gamelog = self.gamelog[
            self.gamelog["gameday"].apply(
                lambda x: (
                    six_years_ago
                    <= datetime.strptime(x, "%Y-%m-%d").date()
                    <= datetime.today().date()
                )
            )
        ]
        self.gamelog = self.gamelog[~self.gamelog["opponent"].isin(["AFC", "NFC"])]
        self.teamlog = self.teamlog[
            self.teamlog["gameday"].apply(
                lambda x: (
                    six_years_ago
                    <= datetime.strptime(x, "%Y-%m-%d").date()
                    <= datetime.today().date()
                )
            )
        ]
        self.gamelog.drop_duplicates(inplace=True)
        self.teamlog.drop_duplicates(inplace=True)

    def parse_pbp(self, week, team, year, playerName=""):
        self._ensure_pbp_loaded(year)
        pbp = self.pbp.loc[
            (self.pbp.week == week) & ((self.pbp.home_team == team) | (self.pbp.away_team == team))
        ]
        if pbp.empty:
            return {}
        pbp_off = pbp.loc[pbp.posteam == team]
        pbp_def = pbp.loc[pbp.posteam != team]
        home = pbp.iloc[0].home_team == team
        if playerName == "":
            return team_pbp_stats(pbp, pbp_off, pbp_def, home, team, pfr=self.pfr, ngs=self.ngs)
        if self.ids.get(playerName) is None:
            return empty_player_pbp_stats()
        return player_pbp_stats(
            pbp,
            pbp_off,
            week,
            year,
            playerName,
            ngs=self.ngs,
            pfr=self.pfr,
            ids=self.ids,
            gamelog=self.gamelog,
        )

    def _ensure_pbp_loaded(self, year):
        if year != self.pbp_season:
            self.pbp = nflr.load_pbp(year).to_pandas()
            self.pbp["play_time"] = (
                self.pbp["game_seconds_remaining"].diff(-1).fillna(0).infer_objects(copy=False)
            )
            self.pbp = self.pbp.loc[
                self.pbp["play_type"].isin(["run", "pass"]) | (self.pbp["desc"] == "END GAME")
            ]
            ftn = None
            if year >= _FTN_FIRST_SEASON:
                try:
                    ftn = nflr.load_ftn_charting(year).to_pandas()
                except ConnectionError as exc:
                    self._raise_unless_unpublished(exc, year)
            if ftn is not None:
                ftn["game_id"] = ftn["nflverse_game_id"]
                ftn["play_id"] = ftn["nflverse_play_id"]
                ftn.drop(columns=["week", "season", "nflverse_game_id"], inplace=True)
                self.pbp = self.pbp.merge(ftn, on=["game_id", "play_id"], how="left")
            else:
                self.pbp["is_qb_out_of_pocket"] = False
                self.pbp["is_throw_away"] = False
                self.pbp["read_thrown"] = 0
                self.pbp["n_blitzers"] = 0

            self.pbp[_PBP_FLAG_COLUMNS] = self.pbp[_PBP_FLAG_COLUMNS].astype(bool)
            self.pbp["redzone"] = (self.pbp["yardline_100"] <= _REDZONE_YARDLINE).astype(bool)
            self.pbp[_PBP_TEAM_COLUMNS] = self.pbp[_PBP_TEAM_COLUMNS].replace(BOARD_TEAMS["NFL"])
            self.ngs = nflr.load_nextgen_stats(year, stat_type="passing").to_pandas()
            for kind in ("receiving", "rushing"):
                more = nflr.load_nextgen_stats(year, stat_type=kind).to_pandas()
                self.ngs = self.ngs.merge(more, how="outer")
            self.ngs["player_display_name"] = self.ngs["player_display_name"].apply(remove_accents)
            try:
                self.pfr = nflr.load_pfr_advstats(
                    year, stat_type="pass", summary_level="week"
                ).to_pandas()
                for kind in ("rush", "rec"):
                    more = nflr.load_pfr_advstats(year, stat_type=kind, summary_level="week")
                    self.pfr = self.pfr.merge(more.to_pandas(), how="outer")
            except ConnectionError as exc:
                self._raise_unless_unpublished(exc, year)
                # float dtype: an empty object column sums to int 0, which raises on 0/0
                # where the real frame's numpy scalars give NaN.
                self.pfr = pd.DataFrame(columns=_PFR_WEEKLY_COLUMNS, dtype=float)
            self.pfr["pfr_player_name"] = self.pfr["pfr_player_name"].apply(remove_accents)
            # PFR spells the Rams "LA", as the raw pbp does before the renames above.
            self.pfr[["team", "opponent"]] = self.pfr[["team", "opponent"]].replace("LA", "LAR")
            self.pbp_season = year

    def _raise_unless_unpublished(self, exc: ConnectionError, season: int) -> None:
        """Re-raise ``exc`` unless it is a file of this season nflverse has not published yet.

        nflverse creates a season's FTN charting and weekly PFR files only after its
        first games are charted, while pbp, player stats and snaps already carry them.
        Past the grace window, or for a season before this one, a 404 means the release
        moved, so it fails loud.
        """
        # nflreadpy raises one ConnectionError for every failed download; only its cause tells
        # a missing file from a dropped connection.
        cause = exc.__cause__
        season_age = datetime.today().date() - self.season_start
        if (
            not isinstance(cause, requests.HTTPError)
            or cause.response.status_code != HTTPStatus.NOT_FOUND
            or season != self.season_start.year
            or season_age > timedelta(days=NFLVERSE_PUBLISH_GRACE_DAYS)
        ):
            raise exc
        logger.warning("nflverse file not published yet, backfilling without it: %s", exc)

    def build_comp_profile(self, target_game_date: date | None = None) -> pd.DataFrame:
        """Build the NFL player comp profile from per-game FP snapshots + PBP aggregates.

        Phase-1.5 of the PFF -> FantasyPoints migration. Inputs come from
        the per-game weekly parquets via
        :func:`sportstradamus.stats.nfl_fp_weekly_aggregate.load_through_one_year`,
        which season-to-dates per-game rows using the Pattern A / B / C
        helpers in :mod:`sportstradamus.stats.nfl_fp_aggregation`. PBP/NGS
        aggregates are joined the same way the legacy season-CSV path
        did. The Phase-1G rolling transform smooths moderate-stability
        features across the lookback window, then the most-recent row per
        player is selected for the downstream KNN join.

        The lookback window enforces the operator's Phase-1.5 v2 rule:
        after week 4 of ``target_game_date``'s season the comp pool is
        current-season-only (no prior seasons blended in). Pre-week-5
        the prior season's BACK HALF (weeks
        ``COMP_LOOKBACK_PRIOR_SEASON_FROM_WEEK..18``) is pooled with
        any current-season games already played so the KNN has enough
        sample. When ``target_game_date`` is None the function falls
        back to a full-season aggregate across the prior three seasons +
        the current season's complete window -- preserving the legacy
        contract for callers that haven't been migrated to per-game-date
        comp profiles yet.

        Results are cached per ``(season, week)`` cell on ``self`` so
        repeated calls within a training loop don't re-aggregate the same
        snapshots.

        Args:
            target_game_date: Date of the game the comp profile is being
                built for. When provided, the lookback window cuts off
                at ``target_week - 1`` of the corresponding season (post-
                week-4: current season only; pre-week-5: prior-season
                back half + current partial). When ``None``, full-season
                aggregates land for the prior three seasons + current
                season (legacy path).

        Returns:
            DataFrame indexed by accent-stripped player name with
            ``position``, ``player_game_count``, the comp-filter aliases
            (``dropbacks`` / ``attempts`` / ``routes``), every FP-prefixed
            metric, every ``pbp_*`` aggregate, and (when available)
            ``age`` / ``height`` / ``bmi``. Empty DataFrame if no FP
            snapshots are found in the lookback window.
        """
        if self.playerProfile.empty:
            self.profile_market("snap pct")

        cache_key = self._resolve_comp_cache_key(target_game_date)
        if cache_key not in self._comp_cache:
            self._comp_cache[cache_key] = compute_comp_profile(
                cache_key, snapshot_only=self.snapshot_only_rebuild
            )
        playerProfile = self._comp_cache[cache_key]
        if playerProfile.empty:
            return playerProfile

        return playerProfile.join(self.playerProfile[self.playerProfile.columns[9:]])

    def _resolve_comp_cache_key(self, target_game_date: date | None) -> tuple[int, int | None]:
        """Translate the public ``target_game_date`` arg into a cache key + lookback spec.

        Returns a ``(target_season, target_week)`` tuple. ``target_week``
        carries a sentinel ``None`` for the "no date given" mode --
        triggers the full-season fallback inside
        :func:`nfl_comp_profile.compute_comp_profile`. ``target_season`` defaults to
        ``self.season_start.year`` so callers without a date still see
        the right season for the current cron run.
        """
        if target_game_date is None:
            return self.season_start.year, None
        return self._lookup_season_week(target_game_date)

    def _comp_target_key(self, date: "date") -> "tuple[int, int | None]":
        """NFL override: cache the per-week comp pool on ``(season, week)``.

        The base implementation buckets on the most-recent Wednesday's week
        index. NFL has authoritative schedule weeks that already align with
        the Wed→Wed window (games Thu/Sun/Mon; Tue/Wed = retrain idle), so
        reusing :meth:`_resolve_comp_cache_key` keeps the comp cache aligned
        with both :meth:`build_comp_profile`'s ``_comp_cache`` and
        the operator's confirmed retrain cadence.
        """
        return self._resolve_comp_cache_key(date)

    def _lookup_season_week(self, target_game_date: datetime | date) -> tuple[int, int]:
        """Resolve a calendar date to ``(season, week)`` via nflverse's schedule.

        Builds + caches a date → (season, week) index across the
        seasons that overlap the requested date. For dates in the
        regular-season window the schedule lookup is exact; for
        bye-week / off-season dates the function returns the next
        scheduled game's week so the comp pool covers everything the
        target player could plausibly have played in already.
        """
        if isinstance(target_game_date, datetime):
            target_game_date = target_game_date.date()

        sched_index = self._schedule_index()
        match = sched_index.loc[sched_index["gameday"] >= target_game_date].head(1)
        if match.empty:
            # All schedule rows are in the past -> use the season's last week.
            last = sched_index.iloc[-1]
            return int(last["season"]), int(last["week"])
        row = match.iloc[0]
        return int(row["season"]), int(row["week"])

    def _schedule_index(self) -> pd.DataFrame:
        """Cached ``(gameday, season, week)`` index of every season on record."""
        if self._sched_index is None:
            if self.snapshot_only_rebuild:
                sched = self.gamelog[["gameday", "season", "week"]].copy()
            else:
                sched = nflr.load_schedules(True).to_pandas()
            sched = sched.dropna(subset=["gameday", "season", "week"]).copy()
            sched["gameday"] = pd.to_datetime(sched["gameday"]).dt.date
            self._sched_index = (
                sched[["gameday", "season", "week"]]
                .drop_duplicates()
                .sort_values("gameday", kind="stable")
                .reset_index(drop=True)
            )
        return self._sched_index

    def _join_fp_team_features(
        self, date: datetime | date
    ) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        """Phase-2 NFL hook: aggregate FP team-grain snapshots into team / defense feature frames.

        Resolves ``date`` to ``(season, target_week)`` via
        ``_lookup_season_week``, applies the Phase-1.5 lookback rule via
        ``lookback_windows`` (post-week-4 = current-season only;
        pre-week-5 = prior season weeks 11..18 BLENDED with current
        partial), and hands the windows to the bridge, which pools the
        Pattern A rate stats across them.

        Returns ``(None, None)`` when the team-data fetcher hasn't
        backfilled any snapshots for the lookback windows -- the existing
        play-by-play-derived teamlog aggregates carry the run alone, so
        production stays live on mixed-fill data.
        """
        season, target_week = self._lookup_season_week(date)
        cache_key = (season, target_week)
        if cache_key in self._fp_team_feature_cache:
            return self._fp_team_feature_cache[cache_key]
        pattern_a_windows = lookback_windows(season, target_week)
        if not any(
            nfl_fp_team_weekly.available_snapshots(window_season)
            for window_season, _, _ in pattern_a_windows
        ):
            self._fp_team_feature_cache[cache_key] = (None, None)
            return None, None
        team_features, defense_features = (
            nfl_fp_team_weekly_aggregate.load_team_and_defense_features(pattern_a_windows)
        )
        self._fp_team_feature_cache[cache_key] = (team_features, defense_features)
        return self._fp_team_feature_cache[cache_key]

    def _join_fp_player_features(self, date: datetime | date) -> pd.DataFrame | None:
        """NFL hook: project FP per-player season-to-date aggregates to ``{col}_asof``.

        Resolves ``date`` to ``(season, target_week)`` via
        ``_lookup_season_week``, then loads the player-grain season-to-date
        profile through ``load_through_one_year(season, target_week=week-1)``
        — the "as of last week" snapshot, leakage-clean for the target row's
        date. Each non-meta column is renamed to raw ``{col}_asof`` (no
        ``Player`` prefix) so the downstream ``add_prefix("Player ")`` step
        prepends the namespace once, producing ``Player {col}_asof`` keys
        that do not collide with the legacy gamelog ``Player {col}`` columns.

        Week 1 falls back to the whole prior season. Returns
        ``None`` when no FP weekly snapshot exists for the resolved window —
        the model falls back to gamelog-derived features alone.
        """
        season, target_week = self._lookup_season_week(date)
        key = (season, target_week)
        if key in self._fp_asof_cache:
            return self._fp_asof_cache[key]
        frame = compute_fp_asof_features(
            season,
            target_week,
            snapshot_only=self.snapshot_only_rebuild,
            player_col=self.log_strings["player"],
        )
        self._fp_asof_cache[key] = frame
        return frame

    @cached_property
    def _fp_features_by_week(self) -> pd.DataFrame:
        """Every logged week's ``{col}_asof`` columns, a row per season, week and player."""
        nfl_fp_weekly.enable_snapshot_cache()
        nfl_fp_team_weekly.enable_snapshot_cache()
        weeks = self.gamelog[["season", "week"]].drop_duplicates().astype(int)
        frames = {
            (season, week): compute_fp_asof_features(
                season, week, snapshot_only=True, player_col="Player"
            )
            for season, week in tqdm(
                weeks.itertuples(index=False), total=len(weeks), desc="Restating weeks"
            )
        }
        return pd.concat(
            {week: frame for week, frame in frames.items() if frame is not None},
            names=["season", "week"],
        )

    def restate_stored_rows(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """Read a stored matrix's FantasyPoints columns again, each row as of its own week.

        A matrix only gains rows, so without this a change in how a column is computed
        reaches the new weeks alone and the model trains on two meanings of it. A row
        whose week's tables this box does not hold stays as it was stored.
        """
        days = self.gamelog[["gameday", "season", "week"]].drop_duplicates("gameday")
        keys = matrix[["Player"]].assign(gameday=pd.to_datetime(matrix["Date"]))
        keys = keys.merge(days.assign(gameday=pd.to_datetime(days["gameday"])), how="left")
        now = self._fp_features_by_week.drop(columns=_AS_BUILT_ASOF, errors="ignore")
        now = now.add_prefix("Player ")
        now = now[now.columns.intersection(matrix.columns)]
        rows = keys.join(now, on=["season", "week", "Player"])[now.columns].fillna(0)
        held = pd.MultiIndex.from_frame(keys[["season", "week"]]).isin(
            now.index.droplevel("Player")
        )
        return matrix.assign(
            **rows.set_axis(matrix.index).where(
                pd.Series(held, index=matrix.index), matrix[now.columns]
            )
        )

    def _compute_comps(self, target_game_date: date | None = None) -> None:
        """Build comps from loaded data at runtime (no JSON I/O).

        Args:
            target_game_date: Date the comps should reflect "as of". The
                training-matrix path passes the per-gameday date so the comp
                pool is bounded to games strictly before it (eliminates the
                look-ahead leakage where a 2023 row's comps would otherwise
                see the 2025 player population). When ``None`` (inference /
                cron path), today's date is used and the Phase-1.5 lookback
                rule routes through ``lookback_windows`` to restrict comps
                to current-season-only candidates after week 4.
        """
        with open(pkg_resources.files(data) / "config" / "playerCompStats.json") as f:
            stats = json.load(f)

        filterStat = {"QB": "dropbacks", "RB": "attempts", "WR": "routes", "TE": "routes"}

        if target_game_date is None:
            target_game_date = datetime.today().date()
        playerProfile = self.build_comp_profile(target_game_date=target_game_date)
        if playerProfile.empty:
            return

        comps = {}
        for position in ["QB", "RB", "WR", "TE"]:
            positionProfile = playerProfile.loc[playerProfile.position == position].copy()
            positionProfile[filterStat[position]] = (
                positionProfile[filterStat[position]] / positionProfile["player_game_count"]
            )
            positionProfile = positionProfile.loc[
                positionProfile[filterStat[position]]
                >= positionProfile[filterStat[position]].quantile(_COMP_POOL_MIN_USAGE_PERCENTILE)
            ]
            positionProfile = positionProfile.reindex(
                columns=list(stats["NFL"][position].keys())
            ).replace([np.nan, np.inf, -np.inf], 0)
            if len(positionProfile) < COMP_POOL_MIN_PLAYERS:
                continue
            positionProfile = positionProfile.apply(
                lambda x: (x - x.mean()) / x.std(), axis=0
            ).fillna(0)
            positionProfile = positionProfile.mul(
                np.sqrt(np.abs(np.asarray(list(stats["NFL"][position].values()))))
            )
            knn = BallTree(positionProfile)
            comps[position] = build_comps(
                knn, positionProfile, min_comps=_COMP_KNN_MIN, max_comps=_COMP_KNN_MAX
            )

        self.comps = comps

    def _fantasy_combo_spec(self, market: str, player: str) -> ComboSpec | None:
        """Per-position component sum for NFL's all-position fantasy markets.

        The scoring formula is position-independent; the quoted components are not,
        so the spec is selected off the position ``get_depth`` wrote to
        ``playerProfile`` -- the gamelog's on a past date, the roster's on an upcoming
        one (see ``NFL_FANTASY_COMPONENTS`` for the coverage measurements behind each
        list). A player whose position is unknown gets no quote.
        """
        reception_points = NFL_FANTASY_RECEPTION_POINTS.get(market)
        if reception_points is None:
            return None
        code = int(self.playerProfile["position"].get(player, 0))
        components = NFL_FANTASY_COMPONENTS.get(self.positions[code - 1]) if code else None
        if components is None:
            return None
        weights = NFL_FANTASY_WEIGHTS | {"receptions": reception_points}
        return ComboSpec(marginals=tuple((sub, weights[sub]) for sub in components))

    def check_combo_markets(self, market: str, player: str, date: str) -> float:
        """Sum of the books' archived means for a ``combo_props`` market's components.

        0, which the caller reads as no number, for any other market and where the books
        left a component out.
        """
        dist = stat_dist.get(self.league, {}).get(market, "Gamma")
        cv = stat_cv.get(self.league, {}).get(market, 1)
        return self._combo_market_ev(market, date, player, dist, cv)

    def get_volume_stats(self, offers: dict, date: date) -> None:
        for market in self.volume_stats:
            if not load_volume_model_params(
                self,
                offers,
                market,
                date,
                position_filter=_VOLUME_MARKET_POSITION_FILTER[market],
            ):
                return

            # Only carries share a team budget: it keeps backs who may not play from being
            # served a workload. A team's listed receivers draw all but about two of its
            # targets, so theirs stand as the model reads them.
            if market == "carries":
                teams = self.playerProfile.loc[self.playerProfile["team"] != 0].groupby("team")
                for team, team_df in teams:
                    self._rescale_team_carries(team, team_df)
            self.playerProfile.fillna(0, inplace=True)

        # Defragment after 3-market loop's sequential .join / .loc column inserts.
        self.playerProfile = self.playerProfile.copy()

    def _rescale_team_carries(self, team, team_df):
        """Redistribute one team's carries onto the plays it does not pass on.

        One quarterback plays a game, so the most any listed passer throws is the team's
        passing; where the board lists none, the team's own pass rate stands for it.
        """
        plays = self.teamProfile.loc[team, "plays_per_game"]
        proj_attempts = team_df["proj attempts mean"].max()
        if not proj_attempts:
            proj_attempts = plays * self.teamProfile.loc[team, "pass_rate"]
        apply_volume_budget(
            self.playerProfile,
            "carries",
            team_df.index,
            target=max(plays - proj_attempts - _UNMODELED_CARRY_RESERVE, len(team_df)),
            per_player_cap=_CARRY_CAP,
        )
