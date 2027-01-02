"""StatsNBA: NBA player stats loading, feature engineering, and prediction."""

import importlib.resources as pkg_resources
import json
from datetime import date, datetime, timedelta
from functools import cached_property
from pathlib import Path

import nba_api.stats.endpoints as nba
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.collectors import game_absences
from sportstradamus.collectors.tabular import PLAYER_DATA_BASE
from sportstradamus.helpers import combo_props, remove_accents, stat_cv, stat_dist
from sportstradamus.helpers.io import VOLUME_STATS, write_gamelog
from sportstradamus.helpers.plain_log import logger
from sportstradamus.stats import availability, nba_client, nba_season_tables
from sportstradamus.stats.base import (
    GAMELOG_RETENTION_DAYS,
    PROFILE_SHORT_GAMES,
    Stats,
    archive,
    fetch_upcoming_games,
)
from sportstradamus.stats.combo_quote import ComboSpec
from sportstradamus.stats.comp_pool import COMP_POOL_MIN_PLAYERS, build_comps
from sportstradamus.stats.nba_client import NBAStatsError
from sportstradamus.stats.volume import load_volume_model_params, scale_team_volume_to_budget

# Days since last fetch beyond which play-in and playoff logs are re-pulled (off-season catch-up)
_CATCHUP_THRESHOLD_DAYS: int = 150

# Past this many seconds an update starts no new absence-list game (prophecize's board waits on
# it; a game already started may still spend its retries): about 60 games at ~2 s a game, four
# nights of slates. A longer backlog drains over the next runs.
_ABSENCE_REFRESH_BUDGET_S: float = 120.0

# Other feeds' codes for the gamelog's teams (ESPN's GS, UTAH, WSH, ...; the league's NOP).
TEAM_ABBR_FIXUPS = {
    "UTAH": "UTA",
    "NOP": "NO",
    "GS": "GSW",
    "NY": "NYK",
    "SA": "SAS",
    "WSH": "WAS",
}

# Cleaning the Glass publishes a season's player export only after games are played,
# so a new season starts on the newest earlier file until the real one is dropped in.
_ROSTER_SEED_DIR = Path(str(pkg_resources.files(data) / "player_data" / "NBA"))

# Cleaning the Glass (NBA) dated-snapshot roots + join schema. The key/meta lists
# are pinned from a real authenticated CTG capture (see docs/cleaningtheglass.md);
# they stay empty until the endpoint catalog + a snapshot exist, which makes the
# feature hooks below return None and NBA features stay gamelog-only.
_CTG_PLAYER_DIR = "player_data/NBA/cleaningtheglass"
_CTG_TEAM_DIR = "team_data/NBA/cleaningtheglass"
_CTG_PLAYER_KEY_COL = ""
_CTG_PLAYER_META_COLS: frozenset[str] = frozenset()
_CTG_TEAM_KEY_COL = ""
_CTG_TEAM_META_COLS: frozenset[str] = frozenset()

# DFS scoring weights shared by PrizePicks and Underdog NBA fantasy (settled gamelog formula in
# _compute_derived_player_stats; its BLST*3 term is carried as separate BLK/STL components
# because they are distinct book markets with their own correlation cross terms).
NBA_FANTASY_WEIGHTS = (("PTS", 1), ("REB", 1.2), ("AST", 1.5), ("BLK", 3), ("STL", 3), ("TOV", -1))

# The three components sportsbooks price thinly or not at all, measured over the
# 2025-26 archive: NBA `TOV` reaches a real book on 15.7% of its rows (325 against
# PTS's 20712), `STL` on 18.2% and `BLK` on 40.9%. Under all-or-nothing admission
# that denies the whole fantasy board, so they fall back to the player's trailing
# rate (`combo_quote._assumed_component`) where no sportsbook priced them.
#
# `_MAX_ASSUMED_COMPONENT_SHARE` still binds at one of these six per player, so a
# row needs `TOV` quoted before a second may fall back. WNBA inherits this set and
# quotes none of the three — no archived `BLK` row at any book, `STL` and `TOV`
# pick'em only — so WNBA fantasy always exceeds the cap and stays unquotable here.
# It graded PIT KS 0.0405 against legacy's 0.1489 when the cap was off, which makes
# it a component-model-blend candidate rather than a book quote.
NBA_ASSUMABLE_FANTASY_COMPONENTS = frozenset({"TOV", "BLK", "STL"})

# Regulation minutes of an NBA game, the scale of every *_48 per-minute rate.
_REGULATION_MINUTES: int = 48

# A game under a minute stays out of both leagues' logs. stats.nba.com sends whole minutes and
# floors a shorter one to 0; stats.wnba.com sends fractions.
_MIN_LOGGED_MINUTES: int = 1

# The recent-minutes mean's games: the feature study's batch (docs/gbdt_feature_study.md §10
# item 9) names last-game and three-game minutes.
_RECENT_MINUTES_GAMES: int = 3

# The comp inputs the season-to-date bio and shot-location tables hold, read as of the eve of
# a comp pool's date (StatsNBA._rosters_as_of). The play-type fields come from SynergyPlayTypes,
# which takes no date range, and keep the stored season's values.
_DATED_COMP_FIELDS = (
    "USG_PCT",
    "TS_PCT",
    "ITP_PCT",
    "ITP_PPP",
    "MR_PCT",
    "MR_PPP",
    "C3_PCT",
    "C3_PPP",
    "B3_PCT",
    "B3_PPP",
)


# The profile's shot zones: each one's attempt columns in the shot-location table and the points
# a make is worth. Together they count every attempt but the backcourt's once.
_SHOT_ZONES = {
    "ITP": ([nba_season_tables.RESTRICTED_AREA, nba_season_tables.PAINT], 2),
    "MR": ([nba_season_tables.MID_RANGE], 2),
    "C3": ([nba_season_tables.CORNER_3], 3),
    "B3": ([nba_season_tables.ABOVE_BREAK_3], 3),
}
# A zone's points per shot reads zero below half an attempt a game: too few shots to rate.
_MIN_ZONE_ATTEMPTS = 0.5
_THREE_ZONE_FIELDS = (("C3_PCT", "B3_PCT"), ("C3_PPP", "B3_PPP"))


def _relabel_three_zones(rosters: dict) -> None:
    """Swap a stored season's corner and above-the-break fields where they are crossed.

    Seasons stored through release 5.1.0 hold each zone under the other's name. No season's
    players take more of their shots from the corners than from above the break (at most 0.53
    of it on any stored day, a season's first included), so a season whose corner shares sum
    higher is one of those. The next update stores it relabelled, past seasons included, so
    this goes once every box has run one.
    """
    entries = [entry for roster in rosters.values() for entry in roster.values()]
    corner, above_break = (
        sum(entry.get(field, 0) for entry in entries) for field in _THREE_ZONE_FIELDS[0]
    )
    if corner <= above_break:
        return
    for entry in entries:
        for c3, b3 in _THREE_ZONE_FIELDS:
            if c3 in entry:
                entry[c3], entry[b3] = entry[b3], entry[c3]


def roster_seed_path(season: str) -> Path:
    """The season's roster seed file, else the newest earlier season's."""
    wanted = _ROSTER_SEED_DIR / f"nba_players_{season}.csv"
    if wanted.is_file():
        return wanted
    newest = max(path for path in _ROSTER_SEED_DIR.glob("nba_players_*.csv") if path < wanted)
    logger.warning(f"NBA roster seed {wanted.name} is missing; reading {newest.name}")
    return newest


class StatsNBA(Stats):
    """NBA player statistics: game log loading, feature engineering, and prediction."""

    regulation_minutes = _REGULATION_MINUTES
    min_logged_minutes = _MIN_LOGGED_MINUTES

    def __init__(self):
        super().__init__()
        self.league = "NBA"
        self.positions = ["P", "C", "F", "W", "B"]
        self._set_season_start(datetime(2025, 10, 21).date())
        cols = [
            "SEASON_YEAR",
            "PLAYER_ID",
            "PLAYER_NAME",
            "TEAM_ABBREVIATION",
            "GAME_ID",
            "GAME_DATE",
            "WL",
            "MIN",
            "FGM",
            "FGA",
            "FG3M",
            "FG3A",
            "FTM",
            "FTA",
            "OREB",
            "DREB",
            "REB",
            "AST",
            "TOV",
            "STL",
            "BLK",
            "BLKA",
            "PF",
            "PFD",
            "PTS",
            "FG_PCT",
            "FG3_PCT",
            "FT_PCT",
            "FG3_RATIO",
            "PLUS_MINUS",
            "POS",
            "HOME",
            "OPP",
            "PRA",
            "PR",
            "PA",
            "RA",
            "BLST",
            "fantasy points prizepicks",
            "fantasy points underdog",
            "fantasy points parlay",
            "OFF_RATING",
            "DEF_RATING",
            "E_OFF_RATING",
            "E_DEF_RATING",
            "AST_PCT",
            "AST_TO",
            "AST_RATIO",
            "OREB_PCT",
            "DREB_PCT",
            "REB_PCT",
            "EFG_PCT",
            "TS_PCT",
            "USG_PCT",
            "BLK_PCT",
            "PIE",
            "FTR",
            "PACE",
            "PCT_FGA",
            "PCT_FG3A",
            "PCT_OREB",
            "PCT_DREB",
            "PCT_REB",
            "PCT_AST",
            "PCT_TOV",
            "PCT_STL",
            "PCT_BLKA",
            "FGA_48",
            "FG3A_48",
            "REB_48",
            "OREB_48",
            "DREB_48",
            "AST_48",
            "TOV_48",
            "BLKA_48",
            "STL_48",
        ]
        self.gamelog = pd.DataFrame(columns=cols)

        team_cols = [
            "SEASON_YEAR",
            "TEAM_ID",
            "TEAM_ABBREVIATION",
            "TEAM_NAME",
            "GAME_ID",
            "GAME_DATE",
            "OPP",
            "WL",
            "MIN",
            "FGM",
            "FGA",
            "FG_PCT",
            "FG3M",
            "FG3A",
            "FG3_PCT",
            "FTM",
            "FTA",
            "FT_PCT",
            "OREB",
            "DREB",
            "REB",
            "AST",
            "TOV",
            "STL",
            "BLK",
            "BLKA",
            "PF",
            "PFD",
            "PTS",
            "FTR",
            "BLK_RATIO",
            "PCT_FGA_2PT",
            "PCT_FGA_3PT",
            "PCT_PTS_2PT",
            "PCT_PTS_2PT_MR",
            "PCT_PTS_3PT",
            "PCT_PTS_FB",
            "PCT_PTS_FT",
            "PCT_PTS_OFF_TOV",
            "PCT_PTS_PAINT",
            "PCT_AST_2PM",
            "PCT_UAST_2PM",
            "PCT_AST_3PM",
            "PCT_UAST_3PM",
            "PCT_AST_FGM",
            "PCT_UAST_FGM",
            "E_OFF_RATING",
            "OFF_RATING",
            "E_DEF_RATING",
            "DEF_RATING",
            "AST_PCT",
            "AST_TO",
            "AST_RATIO",
            "OREB_PCT",
            "DREB_PCT",
            "REB_PCT",
            "TM_TOV_PCT",
            "EFG_PCT",
            "TS_PCT",
            "E_PACE",
            "PACE",
            "PIE",
            "OPP_FGM",
            "OPP_FGA",
            "OPP_FG_PCT",
            "OPP_FG3M",
            "OPP_FG3A",
            "OPP_FG3_PCT",
            "OPP_FTM",
            "OPP_FTA",
            "OPP_FT_PCT",
            "OPP_OREB",
            "OPP_DREB",
            "OPP_REB",
            "OPP_AST",
            "OPP_TOV",
            "OPP_STL",
            "OPP_BLK",
            "OPP_BLKA",
            "OPP_PTS",
            "OPP_FTR",
            "OPP_BLK_RATIO",
            "OPP_PCT_FGA_2PT",
            "OPP_PCT_FGA_3PT",
            "OPP_PCT_PTS_2PT",
            "OPP_PCT_PTS_2PT_MR",
            "OPP_PCT_PTS_3PT",
            "OPP_PCT_PTS_FB",
            "OPP_PCT_PTS_FT",
            "OPP_PCT_PTS_OFF_TOV",
            "OPP_PCT_PTS_PAINT",
            "OPP_PCT_AST_2PM",
            "OPP_PCT_UAST_2PM",
            "OPP_PCT_AST_3PM",
            "OPP_PCT_UAST_3PM",
            "OPP_PCT_AST_FGM",
            "OPP_PCT_UAST_FGM",
            "OPP_E_OFF_RATING",
            "OPP_OFF_RATING",
            "OPP_E_DEF_RATING",
            "OPP_DEF_RATING",
            "OPP_AST_PCT",
            "OPP_AST_TO",
            "OPP_AST_RATIO",
            "OPP_OREB_PCT",
            "OPP_DREB_PCT",
            "OPP_REB_PCT",
            "OPP_TM_TOV_PCT",
            "OPP_EFG_PCT",
            "OPP_TS_PCT",
            "OPP_E_PACE",
            "OPP_PACE",
            "OPP_PIE",
        ]
        self.teamlog = pd.DataFrame(columns=team_cols)

        self.stat_types = [
            "PFD",
            "E_OFF_RATING",
            "E_DEF_RATING",
            "AST_PCT",
            "AST_TO",
            "AST_RATIO",
            "FG3_RATIO",
            "OREB_PCT",
            "DREB_PCT",
            "REB_PCT",
            "EFG_PCT",
            "TS_PCT",
            "USG_PCT",
            "FG_PCT",
            "FG3_PCT",
            "FT_PCT",
            "PIE",
            "FTR",
            "MIN",
            "PACE",
            "PCT_FGA",
            "PCT_FG3A",
            "PCT_OREB",
            "PCT_DREB",
            "PCT_REB",
            "PCT_AST",
            "PCT_TOV",
            "PCT_STL",
            "PCT_BLKA",
            "FGA_48",
            "FG3A_48",
            "REB_48",
            "OREB_48",
            "DREB_48",
            "AST_48",
            "TOV_48",
            "BLKA_48",
            "STL_48",
        ]

        self.team_stat_types = [
            "FG_PCT",
            "FG3_PCT",
            "FT_PCT",
            "BLKA",
            "PF",
            "PFD",
            "FTR",
            "BLK_RATIO",
            "PCT_FGA_2PT",
            "PCT_FGA_3PT",
            "PCT_PTS_2PT",
            "PCT_PTS_2PT_MR",
            "PCT_PTS_3PT",
            "PCT_PTS_FB",
            "PCT_PTS_FT",
            "PCT_PTS_OFF_TOV",
            "PCT_PTS_PAINT",
            "PCT_AST_2PM",
            "PCT_UAST_2PM",
            "PCT_AST_3PM",
            "PCT_UAST_3PM",
            "PCT_AST_FGM",
            "PCT_UAST_FGM",
            "OFF_RATING",
            "DEF_RATING",
            "OREB_PCT",
            "DREB_PCT",
            "REB_PCT",
            "TM_TOV_PCT",
            "PACE",
            "PIE",
            "OPP_FG_PCT",
            "OPP_FG3_PCT",
            "OPP_FT_PCT",
            "OPP_BLKA",
            "OPP_FTR",
            "OPP_BLK_RATIO",
            "OPP_PCT_FGA_2PT",
            "OPP_PCT_FGA_3PT",
            "OPP_PCT_PTS_2PT",
            "OPP_PCT_PTS_2PT_MR",
            "OPP_PCT_PTS_3PT",
            "OPP_PCT_PTS_FB",
            "OPP_PCT_PTS_FT",
            "OPP_PCT_PTS_OFF_TOV",
            "OPP_PCT_PTS_PAINT",
            "OPP_PCT_AST_2PM",
            "OPP_PCT_UAST_2PM",
            "OPP_PCT_AST_3PM",
            "OPP_PCT_UAST_3PM",
            "OPP_PCT_AST_FGM",
            "OPP_PCT_UAST_FGM",
            "OPP_OFF_RATING",
            "OPP_DEF_RATING",
            "OPP_OREB_PCT",
            "OPP_DREB_PCT",
            "OPP_REB_PCT",
            "OPP_TM_TOV_PCT",
            "OPP_PIE",
        ]

        self.volume_stats = VOLUME_STATS["NBA"]
        self.default_total = 111.667
        self.log_strings = {
            "game": "GAME_ID",
            "date": "GAME_DATE",
            "player": "PLAYER_NAME",
            "usage": "MIN",
            "usage_sec": "USG_PCT",
            "position": "POS",
            "team": "TEAM_ABBREVIATION",
            "opponent": "OPP",
            "home": "HOME",
            "win": "WL",
            "score": "PTS",
            "age": "AGE",
        }
        self.usage_stat = "MIN"
        self.tiebreaker_stat = "USG_PCT short"

    def _build_player_profile_stats(self, stat_types, date):
        """Add minutes history and each per-minute rate pooled over the profile's two windows.

        A pooled rate is a window's summed stat over its summed minutes, per regulation game
        (``regulation_minutes``: ``AST_48`` in the NBA, ``AST_40`` in the WNBA): a short stint
        weighs by its minutes and a game without minutes adds nothing, where the per-game mean
        beside it counts that game as a zero rate. ``AST_48 opp adj`` first divides each game's
        assists by the opponent's assists allowed per game over the league's, across the window
        (``profile_market``'s ``Defense avg``).
        """
        playerstats = super()._build_player_profile_stats(stat_types, date)
        player, opponent = self.log_strings["player"], self.log_strings["opponent"]
        logs = self.short_gamelog
        suffix = f"_{self.regulation_minutes}"
        rates = {rate.removesuffix(suffix): rate for rate in stat_types if rate.endswith(suffix)}
        allowed = logs.groupby([opponent, self.log_strings["game"]])["AST"].sum()
        allowed = allowed.groupby(level=opponent).mean()
        games = logs[[player, "MIN", *rates]].assign(
            **{"AST opp adj": logs["AST"] / logs[opponent].map(allowed / allowed.mean())}
        )
        rates["AST opp adj"] = f"AST{suffix} opp adj"

        def pooled(frame: pd.DataFrame) -> pd.DataFrame:
            sums = frame.groupby(player).sum()
            per_minute = sums[list(rates)].div(sums["MIN"], axis=0)
            return (per_minute * self.regulation_minutes).rename(columns=rates)

        by_player = games.groupby(player)
        recent = by_player.tail(_RECENT_MINUTES_GAMES).groupby(player)["MIN"].mean()
        return playerstats.join(
            [
                by_player["MIN"].last().rename("MIN last game"),
                recent.rename(f"MIN last {_RECENT_MINUTES_GAMES}"),
                pooled(games).add_suffix(" pooled"),
                pooled(by_player.tail(PROFILE_SHORT_GAMES)).add_suffix(" pooled short"),
            ]
        )

    def build_comp_profile(self, playerList=None):
        """Build merged player profile DataFrame for comp computation.

        Args:
            playerList: Optional dict of {team: {player_name: stats_dict}}.
                If None, uses all seasons from self.players.

        Returns:
            (playerProfile, playerDict) where playerProfile is indexed by
            PLAYER_NAME, and playerDict maps player_name to stats_dict.
        """
        if self.playerProfile.empty:
            self.profile_market("MIN")

        if playerList is None:
            playerList = {}
            for season_key in self.players:
                playerList.update(self.players[season_key])

        players = []
        for team in playerList:
            players.extend(
                [
                    v | {"PLAYER_NAME": k, "TEAM_ABBREVIATION": team}
                    for k, v in playerList[team].items()
                ]
            )

        playerProfile = self.playerProfile.merge(
            pd.DataFrame(players).drop_duplicates(subset="PLAYER_NAME"),
            on="PLAYER_NAME",
            how="outer",
            suffixes=("_x", None),
        ).set_index("PLAYER_NAME")

        # Coalesce _x columns (gamelog values shadowed by roster values during merge)
        _x_cols = [c for c in playerProfile.columns if c.endswith("_x")]
        for col in _x_cols:
            base = col[:-2]
            if base in playerProfile.columns:
                playerProfile[base] = playerProfile[base].fillna(playerProfile[col])
        playerProfile.drop(columns=_x_cols, inplace=True, errors="ignore")
        playerProfile.fillna(0, inplace=True)

        playerDict = {}
        for team in playerList.values():
            playerDict.update(team)

        return playerProfile, playerDict

    def _current_season_key(self, target_game_date: date) -> str:
        """Return the ``self.players`` key for the season containing ``target_game_date``.

        NBA seasons span Oct–Jun and ``self.players`` is keyed by the
        ``"YYYY-YY"`` notation. Dates in Oct–Dec belong to the season that
        started that calendar year; Jan–Sep dates belong to the season that
        started the prior year.
        """
        year = target_game_date.year
        if target_game_date.month >= 10:
            return f"{year}-{(year + 1) % 100:02d}"
        return f"{year - 1}-{year % 100:02d}"

    def _ctg_season(self, date) -> int:
        """CTG's integer season label (starting year) for a game ``date``."""
        return int(self._current_season_key(date)[:4])

    def _join_fp_player_features(self, date):
        """NBA hook: Cleaning the Glass per-player season-to-date features as of ``date``."""
        return self._collector_asof_features(
            _CTG_PLAYER_DIR,
            _CTG_PLAYER_KEY_COL,
            _CTG_PLAYER_META_COLS,
            self._ctg_season(date),
            date,
        )

    def _join_fp_team_features(self, date):
        """NBA hook: CTG team-grain features as of ``date`` (defense split deferred)."""
        team = self._collector_asof_features(
            _CTG_TEAM_DIR, _CTG_TEAM_KEY_COL, _CTG_TEAM_META_COLS, self._ctg_season(date), date
        )
        return team, None

    # Cached for the process: meditate and prophecize first read it after update() (and
    # meditate's trim_gamelog), and the gamelog and this season's lists stay put from then on.
    @cached_property
    def _absence_inputs(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
        """Official absences, player weights, team games and ids by accent-free name, in order.

        Team games are the gamelog's (team, date) pairs; an id's name is its latest row's.
        """
        team_games = pd.DataFrame(
            {"team": self.gamelog["TEAM_ABBREVIATION"], "date": self._gamelog_dates()}
        ).drop_duplicates()
        latest = self.gamelog.drop_duplicates("PLAYER_ID", keep="last")
        player_ids = dict(
            zip(latest["PLAYER_NAME"].map(remove_accents), latest["PLAYER_ID"], strict=True)
        )
        return (
            availability.official_absences("NBA", TEAM_ABBR_FIXUPS),
            availability.player_weights(self.gamelog, availability.listed_games("NBA")),
            team_games,
            player_ids,
        )

    def _availability_context(self, stats, date, teams, opponents):
        """NBA hook: the absence columns of :mod:`sportstradamus.stats.availability`.

        Training reads the official lists; serving reads them for the earlier games and the
        newest ESPN injury report for the game itself.
        """
        official, weights, team_games, player_ids = self._absence_inputs
        game_day = pd.Timestamp(date).as_unit("ns")
        if date < datetime.today().date():
            absences = official
        else:
            # The report covers the game itself: a list already stored for it would count twice.
            reported = availability.espn_absences("NBA", TEAM_ABBR_FIXUPS, player_ids)
            absences = pd.concat(
                [official.loc[official["date"] < game_day], reported.assign(date=game_day)],
                ignore_index=True,
            )
        rows = pd.DataFrame(
            {
                "team": stats.index.map(teams),
                "opponent": stats.index.map(opponents),
                "date": game_day,
                "player_id": stats.index.map(player_ids),
            },
            index=stats.index,
        )
        stats[list(availability.AVAILABILITY_COLUMNS)] = availability.availability_features(
            rows, absences, weights, team_games
        )

    def _player_seasons_through(self, target_game_date: date) -> dict:
        """Merge ``self.players`` seasons whose key is ``<=`` ``target_game_date``'s season.

        Returns a ``{team: {player_name: stats_dict}}`` mapping ready for
        :meth:`build_comp_profile`. Iterates oldest → newest so the current
        season's roster wins on dict-update conflicts; that season's rosters are
        read as they stood the day before the date (:meth:`_rosters_as_of`).
        """
        cutoff = self._current_season_key(target_game_date)
        merged: dict = {}
        for season_key in sorted(self.players.keys()):
            if season_key > cutoff:
                continue
            rosters = self.players[season_key]
            if season_key == cutoff:
                rosters = self._rosters_as_of(rosters, season_key, target_game_date)
            for team, roster in rosters.items():
                merged.setdefault(team, {}).update(roster)
        return merged

    def _rosters_as_of(self, rosters: dict, season_key: str | int, target_game_date: date) -> dict:
        """The running season's ``rosters`` as the league's tables stood on the date's eve.

        The stored season holds the bio and shot-location tables of its last update, which
        for a training row came after the row. Each player the tables list by the eve keeps
        his stored entry with the fields :meth:`_dated_comp_fields` reads then; one they do
        not list yet drops out, so his latest past season's entry stands. Serving reads
        yesterday's tables, the ones the update stores, for every game date: a later date's
        eve is not over yet. A failed read keeps the stored season.
        """
        day = min(target_game_date, datetime.today().date()) - timedelta(days=1)
        try:
            bios, shots = nba_season_tables.read(self.league, season_key, day)
        except NBAStatsError:
            logger.warning(
                f"{self.league} comps for {target_game_date} pool the stored season tables"
            )
            return rosters
        if bios.empty:
            return {}
        as_of = self._dated_comp_fields(bios, shots).to_dict("index")
        return {
            team: {name: entry | as_of[name] for name, entry in roster.items() if name in as_of}
            for team, roster in rosters.items()
        }

    def _dated_comp_fields(self, bios: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
        """``_DATED_COMP_FIELDS`` from a day's bio and shot tables, by accent-free player name."""
        tables = self._merge_season_tables(bios, shots, synergy={}).drop_duplicates("PLAYER_NAME")
        return tables.set_index("PLAYER_NAME")[list(_DATED_COMP_FIELDS)]

    def _compute_comps(self, target_game_date: date | None = None) -> None:
        """Build comps at runtime from the loaded data (no stored comps file).

        When ``target_game_date`` is provided, the player pool is bounded to
        seasons whose key (NBA "YYYY-YY") is ``<=`` the target date's season,
        so a 2022 training row's comps no longer pool with 2024+ rookies, and
        the running season's bio and shot tables are read as of the date's eve.
        ``self.playerProfile`` is already date-bounded by
        :meth:`base_profile` upstream (it filters ``short_gamelog`` to the
        300-day window ending at ``date``), so this fix only needs to gate
        the per-season roster set that feeds :meth:`build_comp_profile`.
        Today() default preserves inference / cron behavior.
        """
        with open(pkg_resources.files(data) / "config" / "playerCompStats.json") as f:
            stats = json.load(f)

        league_weights = stats[self.league]
        all_features = set()
        for pos_weights in league_weights.values():
            all_features.update(pos_weights.keys())
        all_features = list(all_features)

        if target_game_date is None:
            target_game_date = datetime.today().date()
        playerList = self._player_seasons_through(target_game_date)
        playerProfile, playerDict = self.build_comp_profile(playerList=playerList)
        playerProfile = playerProfile[
            [f for f in all_features if f in playerProfile.columns]
        ].replace([np.nan, np.inf, -np.inf], 0)

        comps = {}
        for position in self.positions:
            pos_weights = league_weights[position]
            pos_features = list(pos_weights.keys())
            pos_players = [
                p
                for p, v in playerDict.items()
                if v["POS"] == position and p in playerProfile.index
            ]
            if len(pos_players) < COMP_POOL_MIN_PLAYERS:
                continue
            positionProfile = playerProfile.loc[pos_players, pos_features]
            positionProfile = positionProfile.apply(
                lambda x: (x - x.mean()) / x.std(), axis=0
            ).fillna(0)
            positionProfile = positionProfile.mul(np.sqrt(list(pos_weights.values())))
            knn = BallTree(positionProfile)
            comps[position] = build_comps(knn, positionProfile, min_comps=5, max_comps=20)

        self.comps = comps

    def load(self):
        super().load()
        for rosters in self.players.values():
            _relabel_three_zones(rosters)

    def _set_season_start(self, day):
        self.season_start = day
        self.season = f"{day.year}-{(day.year + 1) % 100:02d}"

    def _update(self) -> None:
        self._clean_player_positions()

        latest_date = self._latest_gamelog_date()
        today = datetime.today().date()

        player_df = pd.read_csv(roster_seed_path(self.season))
        player_df.Player = player_df.Player.apply(remove_accents)
        player_df.rename(
            columns={
                "Player": "PLAYER_NAME",
                "Team": "TEAM_ABBREVIATION",
                "Age": "AGE",
                "Pos": "POS",
            },
            inplace=True,
        )

        playerBios, shotData, synergy = self._fetch_league_endpoints(today - timedelta(days=1))
        self._build_player_profiles(player_df, playerBios, shotData, synergy)

        position_map = {
            "Forward": "F",
            "Guard": "C",
            "Forward-Guard": "W",
            "Guard-Forward": "W",
            "Center": "B",
            "Forward-Center": "B",
            "Center-Forward": "B",
            "Center-Guard": "B",
            "Guard-Center": "W",
        }
        self.upcoming_games, self.upcoming_games_by_date = fetch_upcoming_games(
            self.league, self.season, today
        )

        params = {
            "season_nullable": self.season,
            "league_id_nullable": "00",
            "date_from_nullable": latest_date.strftime("%m/%d/%Y"),
            "date_to_nullable": today.strftime("%m/%d/%Y"),
        }
        include_playin = (today.month == 4) or (today - latest_date).days > _CATCHUP_THRESHOLD_DAYS
        include_playoffs = (4 <= today.month <= 6) or (
            today - latest_date
        ).days > _CATCHUP_THRESHOLD_DAYS
        nba_gamelog, adv_gamelog, usg_gamelog, teamlog, sco_teamlog, adv_teamlog = (
            self._fetch_game_logs(params, include_playin, include_playoffs)
        )

        adv_teamlog_idx = {(g["TEAM_ID"], g["GAME_ID"]): g for g in adv_teamlog}
        sco_teamlog_idx = {(g["TEAM_ID"], g["GAME_ID"]): g for g in sco_teamlog}
        adv_gamelog_idx = {(g["PLAYER_ID"], g["GAME_ID"]): g for g in adv_gamelog}
        usg_gamelog_idx = {(g["PLAYER_ID"], g["GAME_ID"]): g for g in usg_gamelog}

        self._merge_team_logs(teamlog, adv_teamlog_idx, sco_teamlog_idx)
        team_df = pd.DataFrame(self._pair_team_rows(teamlog))
        if not team_df.empty:
            self.teamlog = (
                pd.concat([team_df.reindex(columns=self.teamlog.columns), self.teamlog])
                .sort_values(self.log_strings["date"])
                .reset_index(drop=True)
            )

        # Drop records with incomplete advanced stats so they can be re-fetched
        if "OFF_RATING" in self.gamelog.columns:
            self.gamelog = self.gamelog.dropna(subset=["OFF_RATING"])

        nba_df = pd.DataFrame(
            self._assemble_player_rows(nba_gamelog, adv_gamelog_idx, usg_gamelog_idx, position_map)
        )
        if not nba_df.empty:
            self._enrich_team_markets(
                nba_df, date_col=self.log_strings["date"], team_col="TEAM_ABBREVIATION"
            )
            self.gamelog = (
                pd.concat([nba_df.reindex(columns=self.gamelog.columns), self.gamelog])
                .sort_values(self.log_strings["date"])
                .reset_index(drop=True)
            )

        # Remove old games to prevent file bloat
        four_years_ago = today - timedelta(days=GAMELOG_RETENTION_DAYS)
        self.gamelog = self.gamelog[
            pd.to_datetime(self.gamelog[self.log_strings["date"]]).dt.date >= four_years_ago
        ]
        self.gamelog.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"], keep="last", inplace=True)
        self.teamlog = self.teamlog[
            pd.to_datetime(self.teamlog[self.log_strings["date"]]).dt.date >= four_years_ago
        ]
        self.teamlog.drop_duplicates(subset=["TEAM_ID", "GAME_ID"], keep="last", inplace=True)

        self._canonicalize_team_abbrevs(self.gamelog)
        self._canonicalize_team_abbrevs(self.teamlog)

        if self._full_clean_due():
            self.gamelog["PLAYER_NAME"] = self.gamelog["PLAYER_NAME"].apply(remove_accents)
            self._enrich_team_markets(
                self.gamelog, date_col=self.log_strings["date"], team_col="TEAM_ABBREVIATION"
            )
            self.gamelog.loc[:, self.log_strings["position"]] = self.gamelog.apply(
                lambda x: (
                    self.players.get(x.SEASON_YEAR, {})
                    .get(x.TEAM_ABBREVIATION, {})
                    .get(x.PLAYER_NAME, {})
                    .get("POS", x.POS)
                ),
                axis=1,
            )

        write_gamelog("nba", self.gamelog, self.teamlog, self.players)
        # After the write: the refresh finds the new games in the gamelog file.
        self._refresh_absence_lists()

    def _refresh_absence_lists(self) -> None:
        """Extend this season's official absence lists, which serving's own-absence columns read.

        It runs after the gamelog is written, so a refresh that fails, a changed payload included,
        leaves the lists a run behind and must not cost NBA its board.
        """
        season = int(self.season[:4])
        try:
            game_absences.update_season(
                "NBA",
                season,
                PLAYER_DATA_BASE / "NBA" / "injuries" / f"{season}.parquet",
                budget_s=_ABSENCE_REFRESH_BUDGET_S,
            )
        except Exception:
            logger.exception("NBA absence lists not refreshed this run")

    def _resolve_pos_from_history(self, player):
        """First valid POS for ``player`` scanning seasons newest-first, else None."""
        for season in reversed(list(self.players.keys())):
            for roster in self.players[season].values():
                pos = roster.get(player, {}).get("POS")
                if isinstance(pos, str) and pos in self.positions:
                    return pos
        return None

    def _clean_player_positions(self):
        """Repair non-string POS values left by a prior fillna(0) bug."""
        for season in self.players:
            for team in self.players[season]:
                for player, info in self.players[season][team].items():
                    if not isinstance(info.get("POS"), str):
                        info["POS"] = self._resolve_pos_from_history(player)

        if not self.gamelog.empty:
            pos_col = self.log_strings["position"]
            bad_pos = ~self.gamelog[pos_col].apply(lambda x: isinstance(x, str))
            if bad_pos.any():
                self.gamelog.loc[bad_pos, pos_col] = self.gamelog.loc[bad_pos].apply(
                    lambda x: (
                        self.players.get(x.SEASON_YEAR, {})
                        .get(x.TEAM_ABBREVIATION, {})
                        .get(x.PLAYER_NAME, {})
                        .get("POS")
                    ),
                    axis=1,
                )

    def _latest_gamelog_date(self):
        """Earliest NaN-row date (refetch point) or the latest complete date."""
        if self.gamelog.empty:
            return self.season_start
        nanlog = self.gamelog.loc[self.gamelog.isnull().values.any(axis=1)]
        if not nanlog.empty:
            latest = pd.to_datetime(nanlog[self.log_strings["date"]]).min().date()
        else:
            latest = pd.to_datetime(self.gamelog[self.log_strings["date"]]).max().date()
        return max(latest, self.season_start)

    def _fetch_league_endpoints(self, as_of: date):
        """Pull the season-level bio / shot-location / synergy endpoints.

        Bios and shot locations count the season's games through ``as_of``
        (:func:`nba_season_tables.read`); synergy takes no date range and reads
        the season to date. Returns ``(playerBios, shotData, synergy)`` as
        DataFrames / a dict of play-type DataFrames; on an API error every
        result is empty.
        """

        def _synergy(play_type):
            return nba_client.fetch(
                nba.synergyplaytypes.SynergyPlayTypes,
                league_id="00",
                season=self.season,
                season_type_all_star="Regular Season",
                per_mode_simple="PerGame",
                player_or_team_abbreviation="P",
                type_grouping_nullable="offensive",
                play_type_nullable=play_type,
            ).get_dict()["resultSets"][0]

        synergy_types = [
            ("POST", "Postup"),
            ("HANDOFF", "Handoff"),
            ("ISO", "Isolation"),
            ("PR", "PRBallHandler"),
            ("SPOT", "Spotup"),
            ("PUTBACK", "OffRebound"),
        ]
        try:
            with tqdm(total=8, desc="NBA league endpoints", unit="endpoint", leave=False) as pbar:
                pbar.set_postfix_str("PlayerBioStats + ShotLocations")
                playerBios, shotData = nba_season_tables.read(self.league, self.season, as_of)
                pbar.update(2)
                synergy_raw = {}
                for name, play_type in synergy_types:
                    pbar.set_postfix_str(f"Synergy:{play_type}")
                    synergy_raw[name] = _synergy(play_type)
                    pbar.update(1)
        except NBAStatsError:
            playerBios, shotData = pd.DataFrame(), pd.DataFrame()
            synergy_raw = {name: {"rowSet": [], "headers": []} for name, _ in synergy_types}

        synergy = {
            name: pd.DataFrame(raw["rowSet"], columns=raw["headers"])
            for name, raw in synergy_raw.items()
        }
        return playerBios, shotData, synergy

    @staticmethod
    def _enrich_shot_data(shotData, synergy):
        """Merge synergy play-type rates onto shot data and derive zone PCT/PPP."""
        for name, df in synergy.items():
            shotData = shotData.merge(
                df[["PLAYER_ID", "POSS_PCT", "PPP"]].rename(
                    columns={"POSS_PCT": f"{name}_PCT", "PPP": f"{name}_PPP"}
                ),
                on="PLAYER_ID",
                how="outer",
            )
        shotData = shotData.fillna(0)
        attempts, makes = shotData["FGA"], shotData["FGM"]
        counted = [column for columns, _ in _SHOT_ZONES.values() for column in columns]
        fga = attempts.iloc[:, counted].sum(axis=1)
        for zone, (columns, points) in _SHOT_ZONES.items():
            zone_fga = attempts.iloc[:, columns].sum(axis=1)
            shotData[f"{zone}_PCT"] = zone_fga / fga
            per_shot = makes.iloc[:, columns].sum(axis=1) / zone_fga * points
            shotData[f"{zone}_PPP"] = per_shot.where(zone_fga >= _MIN_ZONE_ATTEMPTS, 0)
        return shotData.fillna(0)

    @staticmethod
    def _merge_season_tables(bios, shots, synergy):
        """Bios beside each player's shot zones and play types, by accent-free name; blanks 0."""
        shots = StatsNBA._enrich_shot_data(shots, synergy)
        bios.PLAYER_NAME = bios.PLAYER_NAME.apply(remove_accents)
        shots.PLAYER_NAME = shots.PLAYER_NAME.apply(remove_accents)
        return bios.merge(shots, on="PLAYER_NAME", suffixes=(None, "_y"), how="outer").fillna(0)

    def _build_player_profiles(self, player_df, playerBios, shotData, synergy):
        """Merge bios + shot/synergy data into per-team player profiles on self.players."""
        if playerBios.empty:
            # No bios before opening night or after a failed pull. The season keeps what it
            # holds (nothing, at first, so the roster lookup stands on last season's):
            # copying last season's pairs in would leave every player who has since moved
            # on his old team for the whole season.
            self.players.setdefault(self.season, {})
            return

        playerBios = self._merge_season_tables(playerBios, shotData, synergy)
        player_df = player_df.merge(
            playerBios, on=["PLAYER_NAME", "TEAM_ABBREVIATION"], suffixes=(None, "_x"), how="outer"
        )
        # For traded players the CSV has the old team and bios the new team, producing two
        # incomplete rows; combine by first non-NaN per column, bios rows (non-NaN PLAYER_ID)
        # sorted first so their current TEAM_ABBREVIATION wins.
        player_df = (
            player_df.sort_values("PLAYER_ID", na_position="last")
            .groupby("PLAYER_NAME", sort=False)
            .first()
            .reset_index()
        )
        player_df.PLAYER_WEIGHT = player_df.PLAYER_WEIGHT.astype(float)
        player_df.POS = player_df.POS.str[0]
        player_df.index = player_df.PLAYER_NAME
        nan_pos = player_df.POS.isna()
        if nan_pos.any():
            for player_name in player_df.loc[nan_pos].index:
                player_df.loc[player_name, "POS"] = self._resolve_pos_from_history(player_name)
            player_df.POS = player_df.POS.fillna("W")
        player_df["PLAYER_BMI"] = (
            player_df["PLAYER_WEIGHT"]
            / player_df["PLAYER_HEIGHT_INCHES"]
            / player_df["PLAYER_HEIGHT_INCHES"]
        )
        numeric_cols = [
            "AGE",
            "PLAYER_HEIGHT_INCHES",
            "PLAYER_BMI",
            *_DATED_COMP_FIELDS,
            "POST_PCT",
            "POST_PPP",
            "HANDOFF_PCT",
            "HANDOFF_PPP",
            "ISO_PCT",
            "ISO_PPP",
            "PR_PCT",
            "PR_PPP",
            "SPOT_PCT",
            "SPOT_PPP",
            "PUTBACK_PCT",
            "PUTBACK_PPP",
        ]
        player_df = player_df.groupby("TEAM_ABBREVIATION")[["POS", *numeric_cols]].apply(
            lambda x: x
        )
        player_df[numeric_cols] = player_df[numeric_cols].fillna(0)
        player_df = {level: player_df.xs(level).T.to_dict() for level in player_df.index.levels[0]}
        self._merge_season_roster(self.season, player_df)

    def _fetch_game_logs(self, params, include_playin, include_playoffs):
        """Pull player/team game logs (base/advanced/usage/scoring) for the window.

        Returns ``(nba_gamelog, adv_gamelog, usg_gamelog, teamlog, sco_teamlog,
        adv_teamlog)``; all empty on API error (a partial pull would mix
        populated and empty logs).
        """

        def _player_logs(measure=None):
            extra = {} if measure is None else {"measure_type_player_game_logs_nullable": measure}
            return nba_client.fetch(
                nba.playergamelogs.PlayerGameLogs, **(params | extra)
            ).get_normalized_dict()["PlayerGameLogs"]

        def _team_logs(measure=None):
            extra = {} if measure is None else {"measure_type_player_game_logs_nullable": measure}
            return nba_client.fetch(
                nba.teamgamelogs.TeamGameLogs, **(params | extra)
            ).get_normalized_dict()["TeamGameLogs"]

        nba_gamelog, adv_gamelog, usg_gamelog = [], [], []
        teamlog, sco_teamlog, adv_teamlog = [], [], []
        # (postfix label, target list, log fn, measure)
        base_calls = [
            ("PlayerGameLogs:Base", nba_gamelog, _player_logs, None),
            ("PlayerGameLogs:Advanced", adv_gamelog, _player_logs, "Advanced"),
            ("PlayerGameLogs:Usage", usg_gamelog, _player_logs, "Usage"),
            ("TeamGameLogs:Base", teamlog, _team_logs, None),
            ("TeamGameLogs:Scoring", sco_teamlog, _team_logs, "Scoring"),
            ("TeamGameLogs:Advanced", adv_teamlog, _team_logs, "Advanced"),
        ]
        season_types = [None]
        if include_playin:
            season_types.append("PlayIn")
        if include_playoffs:
            season_types.append("Playoffs")
        try:
            with tqdm(
                total=len(season_types) * len(base_calls),
                desc="NBA player/team gamelogs",
                unit="endpoint",
                leave=False,
            ) as pbar:
                for season_type in season_types:
                    if season_type is not None:
                        params.update({"season_type_nullable": season_type})
                    prefix = "" if season_type is None else f"{season_type}:"
                    for label, target, fn, measure in base_calls:
                        pbar.set_postfix_str(f"{prefix}{label}")
                        target.extend(fn(measure))
                        pbar.update(1)
        except NBAStatsError:
            return [], [], [], [], [], []
        return nba_gamelog, adv_gamelog, usg_gamelog, teamlog, sco_teamlog, adv_teamlog

    @staticmethod
    def _merge_team_logs(teamlog, adv_idx, sco_idx):
        """Fold advanced + scoring team-log rows into the base rows in place."""
        for i, row in enumerate(teamlog):
            key = (row["TEAM_ID"], row["GAME_ID"])
            merged = row
            if adv := adv_idx.get(key):
                merged = merged | adv
            if sco := sco_idx.get(key):
                merged = merged | sco
            teamlog[i] = merged

    def _pair_team_rows(self, teamlog):
        """Pair consecutive team rows into opponent-annotated records."""
        team_cols = self.teamlog.columns
        team_key = self.log_strings["team"]
        team_df = []
        for team1, team2 in zip(*[iter(teamlog)] * 2, strict=False):
            team1.update(
                {
                    "FTR": (team1["FTM"] / team1["FGA"]) if team1["FGA"] > 0 else 0,
                    "BLK_RATIO": (team1["BLK"] / team1["BLKA"]) if team1["BLKA"] > 0 else 0,
                    "OPP": team2[team_key],
                }
            )
            team2.update(
                {
                    "FTR": (team2["FTM"] / team2["FGA"]) if team2["FGA"] > 0 else 0,
                    "BLK_RATIO": (team2["BLK"] / team2["BLKA"]) if team2["BLKA"] > 0 else 0,
                    "OPP": team1[team_key],
                }
            )
            team1.update({"OPP_" + k: v for k, v in team2.items() if "OPP_" + k in team_cols})
            team2.update({"OPP_" + k: v for k, v in team1.items() if "OPP_" + k in team_cols})
            team_df.append(team1)
            team_df.append(team2)
        return team_df

    def _resolve_player_position(self, game, position_map):
        """Resolve a player's POS from history, falling back to a live API call."""
        name = game["PLAYER_NAME"]
        team_abbr = game["TEAM_ABBREVIATION"]
        position = None
        for season in reversed(list(self.players.keys())):
            if not isinstance(position, str):
                position = self.players[season].get(team_abbr, {}).get(name, {}).get("POS")
            if not isinstance(position, str):
                for team in self.players[season]:
                    position = self.players[season][team].get(name, {}).get("POS")
        if not isinstance(position, str):
            position = None
        if position is None:
            try:
                position = (
                    nba_client.fetch(
                        nba.commonplayerinfo.CommonPlayerInfo, player_id=game["PLAYER_ID"]
                    )
                    .get_normalized_dict()["CommonPlayerInfo"][0]
                    .get("POSITION")
                )
            except NBAStatsError:
                position = "Forward-Guard"
            position = position_map.get(position, "W")
        return position

    def _skip_game(self, game, included_games):
        return (
            game["MIN"] < self.min_logged_minutes
            or not game["TEAM_ABBREVIATION"]
            or (game["PLAYER_ID"], game["GAME_ID"]) in included_games
        )

    @staticmethod
    def _compute_derived_player_stats(game):
        """Add PRA/PR/PA/RA/BLST, fantasy scores, ratios, and per-48 rates to ``game``."""
        game["PRA"] = game["PTS"] + game["REB"] + game["AST"]
        game["PR"] = game["PTS"] + game["REB"]
        game["PA"] = game["PTS"] + game["AST"]
        game["RA"] = game["REB"] + game["AST"]
        game["BLST"] = game["BLK"] + game["STL"]
        game["fantasy points prizepicks"] = (
            game["PTS"] + game["REB"] * 1.2 + game["AST"] * 1.5 + game["BLST"] * 3 - game["TOV"]
        )
        game["fantasy points underdog"] = (
            game["PTS"] + game["REB"] * 1.2 + game["AST"] * 1.5 + game["BLST"] * 3 - game["TOV"]
        )
        game["fantasy points parlay"] = game["PRA"] + game["BLST"] * 2 - game["TOV"]
        game["FTR"] = (game["FTM"] / game["FGA"]) if game["FGA"] > 0 else 0
        game["FG3_RATIO"] = (game["FG3A"] / game["FGA"]) if game["FGA"] > 0 else 0
        game["BLK_PCT"] = (game["BLK"] / game["BLKA"]) if game["BLKA"] > 0 else 0
        game["FGA_48"] = game["FGA"] / game["MIN"] * _REGULATION_MINUTES
        game["FG3A_48"] = game["FG3A"] / game["MIN"] * _REGULATION_MINUTES
        game["REB_48"] = game["REB"] / game["MIN"] * _REGULATION_MINUTES
        game["OREB_48"] = game["OREB"] / game["MIN"] * _REGULATION_MINUTES
        game["DREB_48"] = game["DREB"] / game["MIN"] * _REGULATION_MINUTES
        game["AST_48"] = game["AST"] / game["MIN"] * _REGULATION_MINUTES
        game["TOV_48"] = game["TOV"] / game["MIN"] * _REGULATION_MINUTES
        game["BLKA_48"] = game["BLKA"] / game["MIN"] * _REGULATION_MINUTES
        game["STL_48"] = game["STL"] / game["MIN"] * _REGULATION_MINUTES

    def _assemble_player_rows(self, nba_gamelog, adv_idx, usg_idx, position_map):
        """Build per-player gamelog rows, resolving POS and derived stats per game."""
        nba_df = []
        included_games = set(
            self.gamelog[["PLAYER_ID", "GAME_ID"]].itertuples(index=False, name=None)
        )
        for game in tqdm(nba_gamelog, desc="Getting NBA stats", unit="player"):
            if self._skip_game(game, included_games):
                continue
            included_games.add((game["PLAYER_ID"], game["GAME_ID"]))
            game["PLAYER_NAME"] = remove_accents(game["PLAYER_NAME"])
            team_abbr = game["TEAM_ABBREVIATION"]
            adv_game = adv_idx.get((game["PLAYER_ID"], game["GAME_ID"]), {})
            usg_game = usg_idx.get((game["PLAYER_ID"], game["GAME_ID"]), {})

            self.players[self.season].setdefault(team_abbr, {})
            existing_pos = (
                self.players[self.season][team_abbr].get(game["PLAYER_NAME"], {}).get("POS")
            )
            if game["PLAYER_NAME"] not in self.players[self.season][team_abbr] or not isinstance(
                existing_pos, str
            ):
                self.players[self.season][team_abbr].setdefault(game["PLAYER_NAME"], {})["POS"] = (
                    self._resolve_player_position(game, position_map)
                )

            game["POS"] = (
                self.players[self.season][team_abbr].get(game["PLAYER_NAME"], {}).get("POS")
            )
            game["HOME"] = "vs." in game["MATCHUP"]
            teams = game["MATCHUP"].replace("vs.", "@").split(" @ ")
            for team in teams:
                if team != team_abbr:
                    game["OPP"] = team

            self._compute_derived_player_stats(game)
            # The Advanced and Usage rows carry the raw name; offers and the roster key by this one.
            game.update({**adv_game, **usg_game, "PLAYER_NAME": game["PLAYER_NAME"]})
            nba_df.append(game)
        return nba_df

    def _canonicalize_team_abbrevs(self, df):
        team, opp = self.log_strings["team"], self.log_strings["opponent"]
        df[team] = df[team].replace(TEAM_ABBR_FIXUPS)
        df[opp] = df[opp].replace(TEAM_ABBR_FIXUPS)

    def get_volume_stats(self, offers, date):
        """Predict minutes and normalize projections against the team-game minute budget.

        Scores each player in ``offers`` with the trained MIN model, then rescales
        the per-team projections so they sum to the expected team-game minute budget
        (regulation + OT premium). Writes proj columns back into self.playerProfile
        in place.
        """
        market = "MIN"
        if not load_volume_model_params(self, offers, market, date):
            return

        # Budget parameters derived from historical gamelogs (methodology in
        # scale_team_volume_to_budget docstring):
        #   typical_rotation : median players logging >3 min per team per game
        #   ot_rate          : fraction of games going to OT (6% NBA, 3.9% WNBA)
        #   avg_unmodeled_min: mean min for players ranked beyond the modeled tier
        #   per_player_floor : 5th-pct min for top-7 tier players
        #   per_player_cap   : regulation max + one 5-min OT period (hard rule)
        if self.league == "NBA":
            reg_minutes = 240  # 5 players × 48 min regulation
            ot_per_period = 25  # 5 players × 5 min per OT period
            ot_rate = 0.06  # measured: 6% of NBA games go to OT
            typical_rotation = 10  # measured: median active players per team-game
            avg_unmodeled_min = 11  # measured: mean min for players ranked 8-10
            per_player_floor = 18  # measured: 5th-pct min for top-7 tier players
            per_player_cap = 53  # hard rule: 48 min regulation + 1 OT period
        else:  # WNBA
            reg_minutes = 200  # 5 players × 40 min regulation
            ot_per_period = 25  # 5 players × 5 min per OT period
            ot_rate = 0.039  # measured: 3.9% of WNBA games go to OT
            typical_rotation = 9  # measured: median active players per team-game
            avg_unmodeled_min = 8.5  # measured: mean min for players ranked 8-9
            per_player_floor = 13  # measured: 5th-pct min for top-7 tier players
            per_player_cap = 45  # hard rule: 40 min regulation + 1 OT period

        # Expected total team minutes including OT (geometric series)
        ot_expected = ot_per_period * ot_rate / (1.0 - ot_rate)
        budget_mean = reg_minutes + ot_expected

        # The budget kwargs are computed above from league-specific physics
        # (NBA/WNBA basketball minutes with an OT geometric series; NHL uses a
        # different ice-time model), so only the call shape repeats across
        # leagues. Absorbing it into a base method would be a pure forwarder,
        # which the no-wrapper rule bans -- the parallel call stays, justified.
        # pylint: disable=duplicate-code
        scale_team_volume_to_budget(
            self.playerProfile,
            market,
            budget_mean=budget_mean,
            typical_rotation=typical_rotation,
            avg_unmodeled_min=avg_unmodeled_min,
            per_player_floor=per_player_floor,
            per_player_cap=per_player_cap,
        )
        # pylint: enable=duplicate-code

        self.playerProfile.fillna(0, inplace=True)

    def _fantasy_combo_spec(self, market, player):
        if market in ("fantasy points prizepicks", "fantasy points underdog"):
            return ComboSpec(
                marginals=NBA_FANTASY_WEIGHTS,
                assumable=NBA_ASSUMABLE_FANTASY_COMPONENTS,
            )
        return None

    def check_combo_markets(self, market, player, date):
        """Return an EV estimate for derived markets (combo, OREB/DREB split, fantasy) from archive."""
        player_games = self.short_gamelog.loc[
            self.short_gamelog[self.log_strings["player"]] == player
        ]
        cv = stat_cv.get(self.league, {}).get(market, 1)
        dist = stat_dist.get(self.league, {}).get(market, "Gamma")
        if not isinstance(date, str):
            date = date.strftime("%Y-%m-%d")
        if market in combo_props:
            ev = self._combo_market_ev(market, date, player, dist, cv)
        elif market in ["DREB", "OREB"]:
            ev = (
                (
                    archive.get_ev(self.league, "REB", date, player)
                    * player_games[market].sum()
                    / player_games["REB"].sum()
                )
                if player_games["REB"].sum()
                else 0
            )
        elif "fantasy" in market:
            ev = 0
            book_odds = False
            for submarket, weight in NBA_FANTASY_WEIGHTS:
                v, subline, sub_cv, sub_dist = self._submarket_ev(submarket, date, player, dist, cv)
                contribution, from_book = self._fantasy_default_contribution(
                    submarket, weight, v, subline, sub_cv, sub_dist, player_games
                )
                ev += contribution
                book_odds |= from_book
            if not book_odds:
                ev = 0
        else:
            ev = 0
        return 0 if np.isnan(ev) else ev
