"""Stats base class: shared data loading, feature engineering, and prediction API."""

import dataclasses
import importlib.resources as pkg_resources
import os.path
import pickle
import warnings
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from functools import cached_property, partial
from pathlib import Path

import line_profiler
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.collectors.weather_capture import WEATHER_LEAGUES
from sportstradamus.helpers import (
    ABBR_MAP,
    LazyArchive,
    Scrape,
    book_weights,
    combo_props,
    feature_filter,
    get_ev,
    get_odds,
    odds_budget,
    predictive_std,
    remove_accents,
    set_model_start_values,
    stat_cv,
    stat_dist,
)
from sportstradamus.helpers.archive import GAME_LINE_TRAINING_CUTOFF, TRAINING_LOOKBACK
from sportstradamus.helpers.combined_markets import (
    ComboComponent,
    combo_sum_quote,
    load_same_player_rho,
)
from sportstradamus.helpers.io import read_gamelog
from sportstradamus.helpers.training_quotes import (
    COMBO_SUM_SOURCE,
    DERIVED,
    DFS_PLATFORM_BOOKS,
    DIRECT_SOURCES,
    PROVENANCE_COLUMNS,
    TrainingQuote,
    archive_ev_is_runaway,
    quote_pricing_params,
    resolve_training_quote,
)
from sportstradamus.spiderLogger import logger
from sportstradamus.stats import game_starts, nba_client, weather_features
from sportstradamus.stats.collector_snapshots import DatedSnapshotStore, load_asof_features
from sportstradamus.stats.model_dependencies import DEPENDENCY_NAMESPACE, load_model_dependency
from sportstradamus.stats.nba_client import NBAStatsError

# Safety ceiling for comp z-scores. Anything beyond ±5σ is already noise;
# ±10 is generous and acts as a guard against near-zero (but non-NaN) stds
# produced by 2-comp players whose means nearly coincide. See profile_market.
_COMP_Z_CLIP: float = 10.0

# Empirical-Bayes prior count for the ``comps mean (EB)`` shrinkage. The
# shrinkage weight is ``K / (K + n_eff)`` where ``n_eff`` is the sum of
# distance-weighted comp memberships (Efron & Morris 1975 JASA). At the
# NFL-weekly granularity Albert (2008) and the comp-research brief
# recommend K in the 8-12 band; 10 is the middle of that band.
_COMP_EB_PRIOR_K: float = 10.0

# Empirical-Bayes prior count for the career expanding-mean shrinkage toward the
# per-position baseline (same K/(K+n) Efron-Morris form as _COMP_EB_PRIOR_K). K is
# the game count at which a player's own career mean and the position prior carry
# equal weight. Cross-validated 2026-06-20 (held-out purged GroupKFold OOF +
# deterministic model confirm): NFL -> 1 (the fitted gates prefer the lighter
# shrinkage; carries min_gate_slack +2.96 vs K=10), other leagues keep 10 (WNBA's
# gates prefer the heavier prior, NBA near-inert). Per-league override below.
_EXPANDING_EB_PRIOR_K: float = 10.0
_EXPANDING_EB_PRIOR_K_BY_LEAGUE: dict[str, float] = {"NFL": 1.0}

# Quantile bands for the ``comps p25`` / ``comps p75`` signals. Use the
# distance-weighted comp distribution rather than the raw comp set: a
# closer comp gets more vote, matching how ``comps mean`` is built.
_COMP_QUANTILE_LO: float = 0.25
_COMP_QUANTILE_HI: float = 0.75

# Half-life (days) for recency-weighting comp (comp, opponent) outcomes in the
# matchup-conditional comp lookup. A comp's game decays as
# ``exp(-days_ago / halflife)`` so recent matchups dominate the raw/z estimate.
# Cross-validated 2026-06-20 (held-out OOF): inert -- ``Player comps z recent`` is a
# recency-reweighted convex combination, so H only re-weights within the mean (OOF
# R² spread <= 0.0006 across H in {14..180}, all leagues); kept at 45.
_COMP_RECENCY_HALFLIFE_DAYS: float = 45.0

# Clip bounds for per-player projection scale ratios in get_volume_stats.
# Floor prevents shrinking a player below 10% of their mean; cap prevents
# inflating beyond 10×. Shared across NBA, WNBA, NHL, and NFL volume models.
_VOLUME_SCALE_RATIO_FLOOR: float = 0.1
_VOLUME_SCALE_RATIO_CAP: float = 10.0

# Players with fewer than this many games get a zero trend — the trailing-window
# slope is too noisy on so few points.
_MIN_GAMES_FOR_TRENDS: int = 3

# A player's most recent games, the window of the profile's " short" means and " growth"
# slopes; league profiles that add their own short columns read it too.
PROFILE_SHORT_GAMES: int = 5

# Participation floor for defense/usage profiling: keep only players whose
# market hit-rate (per-game value clipped to [0, 1], averaged) clears this.
# Below it the player barely sees the market and only adds profile noise.
_MIN_PARTICIPATION_RATE: float = 0.1

# Month (1-12) on/after which a league's season is labeled by the starting
# calendar year. Aug+ rolls the season year forward for fall/winter leagues.
_SEASON_ROLLOVER_MONTH: int = 8

# No league's season, playoffs included, runs this long: a feed opener further than this past
# the season start a class holds opens a new season, a nearer one is a mid-season capture, and
# a season start further than this behind today belongs to a season that is over.
SEASON_MAX_DAYS: int = 300

# Days ahead (including today) that the NBA, WNBA and MLB schedule fetches cover.
# Three days covers today + tomorrow + day-after so late-night runs don't miss
# next-day tip-offs, and an offer dated a day or two ahead finds its own game.
_SCHEDULE_LOOKAHEAD_DAYS: int = 3

# A "blowout" is a game lopsided enough to suppress a starter's volume. Each
# threshold is the |implied spread| (own minus opponent implied total, league
# units) at which per-player-normalized starter playing time first drops >~4%
# and keeps falling. Derived from the gamelog: the effect is FAVORITE-ONLY (the
# favorite rests starters; underdog starters play full/more minutes chasing) —
# the signed Spread feature carries that asymmetry, so this stays |spread|-based
# as a sign-agnostic regime flag. NBA/WNBA knee ~10 pts (≈ p80 spread); NFL ~11
# (snaps resist past p80). NHL shows no playing-time effect (TimeShare flat/rising
# in blowouts) so its value is a nominal lopsidedness marker (~p90, expect Blowout
# inert and reverted at validation); MLB has no local line history to fit, so 2.5
# runs is a reasoned default, not derived.
_BLOWOUT_SPREAD_THRESHOLD: dict[str, float] = {
    "NBA": 10.0,
    "WNBA": 10.0,
    "NFL": 11.0,
    "NHL": 1.5,
    "MLB": 2.5,
}

# Postseason decode for the leagues whose native game ID encodes the season type
# (verified against the cached gamelogs): NBA/WNBA carry it in the 3rd character,
# NHL in characters 5-6. The value is ``(slice_start, slice_stop, postseason_codes)``.
# Postseason codes: NBA playoffs(4) + play-in(5); WNBA playoffs(4) only -- its 5 is
# the Commissioner's Cup, not a bracket game; NHL playoffs(03). Every other code is
# regular or exhibition (preseason, All-Star, NBA Cup, 4 Nations) and flags 0, which
# is exactly the exclusion we want. NFL/MLB carry no such ID and override _playoff_flag.
_PLAYOFF_GAMEID_CODE: dict[str, tuple[int, int, frozenset[str]]] = {
    "NBA": (2, 3, frozenset({"4", "5"})),
    "WNBA": (2, 3, frozenset({"4"})),
    "NHL": (4, 6, frozenset({"03"})),
}

# Series context (playoff contention). The within-series W-L record is tallied from
# prior playoff teamlog games against the same opponent inside this lookback window;
# a best-of-7 spans ~2 weeks, so 30 days isolates the current series from any
# prior-season meeting against the same team (two teams meet in at most one series
# per postseason, so no same-postseason cross-round collision).
_SERIES_LOOKBACK_DAYS: int = 30
# Wins to clinch the default playoff series: NBA and NHL are best-of-7 every round.
# WNBA (round-dependent) and MLB (round-dependent) override _series_games_to_win.
_SERIES_DEFAULT_GAMES_TO_WIN: int = 4
_SERIES_FEATURE_COLS = ("SeriesWins", "SeriesLosses", "FacingElimination", "CanClinch")

# trim_gamelog keeps this many most-recent usable player-rows as the training
# window; rows/day differ wildly per league, so equal rows != equal seasons.
# Targets ~2 seasons each: NFL ~50k (few games, many players/game), MLB ~95k,
# NHL ~110k (dense daily slates). Other leagues keep the historical 21,500
# (~1 season NBA). min(ROWS, usable) self-clamps on shallow gamelogs.
_TRAINING_WINDOW_ROWS = {"NFL": 50_000, "MLB": 95_000, "NHL": 110_000}
_TRAINING_WINDOW_ROWS_DEFAULT = 21_500

# get_training_matrix builds rows for gamedays up to this many days before today when its
# caller passes no cutoff_date.
_TRAINING_WINDOW_DAYS: int = 850

# A player-row counts as usable (trim_gamelog's window, and the bar an unquoted training row
# clears in get_training_matrix) above this quantile of the league's usage stat.
_USAGE_FLOOR_QUANTILE: float = 0.15

# Days of logs before a date that its profile and rolling features read; trim_gamelog cuts
# the gamelog this many days before the first training day so that day keeps its window.
_SHORT_LOG_WINDOW_DAYS: int = 300

# Four years of gamelog (4 * 365 + 1): the NBA, MLB and the NHL prune older rows on each
# update to bound the file. The NFL keeps six, by its own constant.
GAMELOG_RETENTION_DAYS: int = 1461


# Columns of the empty per-player feature frame get_stats seeds before populating
# rows -- and the frame it returns when no requested player has game history.
_BASE_STAT_COLUMNS = [
    "Avg1",
    "Avg3",
    "Avg5",
    "Avg10",
    "AvgYr",
    "AvgH2H",
    "Mean10",
    "MeanYr",
    "MeanYr_nonzero",
    "MeanYr_expanding_shifted",
    "MeanYr_expanding_eb",
    "MeanYr_expanding_vsopp",
    "MeanH2H",
    "STD10",
    "STDYr",
    "ZeroYr",
    "DaysOff",
    "DaysIntoSeason",
    "GamesPlayed",
    "H2HPlayed",
    "Home",
    "Moneyline",
    "Total",
    "OppTotal",
    "Spread",
    "GameTotal",
    "Blowout",
    "Playoff",
    "SeriesWins",
    "SeriesLosses",
    "FacingElimination",
    "CanClinch",
]
# LazyArchive defers DuckDB lock acquisition until the first attribute
# access so processes that merely import this module — most importantly
# the long-lived Streamlit dashboard — do not hold the archive lock for
# their entire lifetime. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()
scraper = Scrape()

# When True, every league's update runs its whole-gamelog clean pass (see
# Stats._full_clean_due). Flipped by hand to repair a gamelog.
clean_data = False
pd.set_option("future.no_silent_downcasting", True)


def _profile_rows_for_teams(profile: pd.DataFrame, team_keys: pd.Index | list[str]) -> pd.DataFrame:
    """Look up ``profile`` rows for ``team_keys``, tolerating any absent team.

    A mid-season expansion franchise (the 2025 Golden State Valkyries, the 2026
    Toronto Tempo) shows up in the gamelog before it accrues the teamlog history
    that builds ``teamProfile`` / ``defenseProfile``; a plain ``.loc`` lookup then
    raises ``KeyError``. ``reindex`` substitutes an all-NaN row, which LightGBM
    consumes as a missing feature — the honest representation for a team with no
    history. Replaces the former per-team hardcoded ``"GSV"`` guards.
    """
    return profile.reindex(team_keys)


def _zscore_within_player(df: pd.DataFrame, player_col: str, market: str) -> pd.Series:
    """Z-score each row's ``market`` value against that player's own mean and std.

    Players with zero spread map to NaN before the divide and then fill 0, so a
    player with a flat history contributes a neutral score rather than a divide-by-
    zero. Casts ``df[market]`` to float in place; returns the z-scored series.
    """
    df[market] = df[market].astype(float)
    groups = df.groupby(player_col)[market]
    std = groups.transform("std").replace(0, np.nan)
    return ((df[market] - groups.transform("mean")) / std).fillna(0)


def _opening_day(day: date, season_start: date, game_dates: pd.Series) -> date:
    """The opening day of the season ``day`` falls in.

    ``season_start``, the opener a class holds, while ``day`` is at most ``SEASON_MAX_DAYS``
    past it, so serving and the current season never scan the gamelog. Otherwise (a training
    row of an earlier season) the latest season start in ``game_dates`` on or before ``day``:
    the log's first game day, or one after more than ``odds_budget.OFFSEASON_GAP_DAYS``
    without a game.
    """
    if 0 <= (day - season_start).days <= SEASON_MAX_DAYS:
        return season_start
    days = pd.to_datetime(game_dates.drop_duplicates()).dt.normalize().sort_values()
    gaps = days.diff()
    starts = days[gaps.isna() | (gaps > pd.Timedelta(days=odds_budget.OFFSEASON_GAP_DAYS))]
    return starts[starts <= pd.Timestamp(day)].iloc[-1].date()


# Substrings that mark an MLB market as pitcher-side ("earned runs allowed",
# "pitches thrown", "1st inning allowed", ...) rather than batter-side. Shared
# by every MLB pitcher/batter branch point across base.py and mlb.py.
_MLB_PITCHER_MARKET_TOKENS: tuple[str, ...] = ("allowed", "pitch")


def is_mlb_pitcher_market(market: str) -> bool:
    """Return True if ``market`` is an MLB pitcher-side stat, False for batter-side."""
    return any(token in market for token in _MLB_PITCHER_MARKET_TOKENS)


def flatten_offers(offers: dict | list, market: str) -> dict | list:
    """Flatten a nested ``{group: {player: ...}}`` offers mapping to ``{player: ...}``.

    Merges every group's player dict, then re-applies the market-keyed group last
    so its entries win. A non-dict ``offers`` (already flat) is returned unchanged.
    """
    if not isinstance(offers, dict):
        return offers
    flat: dict = {}
    for players in offers.values():
        flat.update(players)
    flat.update(offers.get(market, {}))
    return flat


def earliest_last(offers: Iterable[dict]) -> list[dict]:
    """Order ``offers`` so a dict built over them keeps each key's earliest game.

    A feature row is one per player and call, so a player offered on two dates is
    built for the earlier one, and every per-player or per-team map has to pick
    that same game. Later dates come first (``Date`` is ``YYYY-MM-DD`` text, which
    orders as dates do), and before them an offer with no date, which so stands
    only where no dated one does.
    """
    return sorted(
        offers, key=lambda offer: (not offer.get("Date"), offer.get("Date") or ""), reverse=True
    )


def earliest_game_dates(offers: Iterable[dict]) -> dict[str, str | None]:
    """Each offered player's earliest game date; a combo leg dates each of its players."""
    dates = {}
    for offer in earliest_last(offers):
        for name in offer["Player"].replace(" vs. ", " + ").split(" + "):
            dates[name] = offer.get("Date")
    return dates


def apply_volume_budget(
    player_profile: pd.DataFrame,
    market: str,
    index: pd.Index,
    *,
    target: float,
    per_player_cap: float,
) -> None:
    """Redistribute one team's volume projections onto ``target``, in place.

    The precision-weighted adjustment is the minimum-information-loss solution to:
        minimise  sum_i (d_i / sigma_i)^2
        subject to  sum_i (mu_i + d_i) = target
        -> d_i = sigma_i^2 / sum_j(sigma_j^2) * (target - total)
    Players we are most uncertain about absorb the correction; confidently
    projected players are left largely untouched. Each new mean is clipped to
    ``per_player_cap``, and the SD is scaled by the same ratio so every player's
    coefficient of variation survives. A team already projecting zero total volume
    has no shares to redistribute and is left alone.

    Args:
        player_profile: Frame carrying ``"proj {market} mean"`` and
            ``"proj {market} std"``; both are written back for ``index``.
        market: Stat name used to construct the column key (e.g. ``"MIN"``).
        index: The team's player rows.
        target: Total volume the team's projections should sum to.
        per_player_cap: Hard ceiling clipped onto each player's new mean before
            the ratio rescale.
    """
    means = player_profile.loc[index, f"proj {market} mean"]
    stds = player_profile.loc[index, f"proj {market} std"]

    total = means.sum()
    if total <= 0:
        return

    variances = stds**2
    total_var = variances.sum()
    if total_var > 0:
        adjustments = variances / total_var * (target - total)
    else:
        adjustments = means / total * (target - total)

    new_means = (means + adjustments).clip(lower=0, upper=per_player_cap)
    ratio = (
        (new_means / means.replace(0, np.nan))
        .fillna(1.0)
        .clip(lower=_VOLUME_SCALE_RATIO_FLOOR, upper=_VOLUME_SCALE_RATIO_CAP)
    )

    player_profile.loc[index, f"proj {market} mean"] = new_means
    player_profile.loc[index, f"proj {market} std"] = stds * ratio


def scale_team_volume_to_budget(
    player_profile: pd.DataFrame,
    market: str,
    *,
    budget_mean: float,
    typical_rotation: int,
    avg_unmodeled_min: float,
    per_player_floor: float,
    per_player_cap: float,
) -> None:
    """Rescale per-player volume projections to a team minutes budget.

    Shared by the NBA and NHL volume models, which differ only in the per-league
    ``budget_mean`` derivation and the rotation/floor/cap parameters. Rows with
    ``team == 0`` are unassigned players and are skipped.

    Two real-world constraints complicate a simple minutes cap:

    1. Overtime: games sometimes go beyond regulation. With probability p_ot per
       period, each OT adds ot_per_period player-minutes. Modelling this as a
       geometric process gives:
           budget_mean = reg_minutes + ot_per_period * p_ot / (1 - p_ot)

    2. Unmodeled players: incomplete roster coverage (rookies, fringe benchwarmers)
       means some minutes go to players we have no projection for. We reserve:
           unmodeled_reserve = max(0, typical_rotation - N) * avg_unmodeled_min

    Args:
        player_profile: DataFrame with a ``"team"`` column plus the projection
            columns :func:`apply_volume_budget` reads and writes.
        market: Stat name used to construct the column key (e.g. ``"MIN"``).
        budget_mean: Expected total team volume (minutes or TOI) per game,
            including overtime expectation.  Units match ``per_player_cap``.
        typical_rotation: Median number of modeled players per team per game;
            used to size the unmodeled reserve.
        avg_unmodeled_min: Mean volume for players outside the modeled tier;
            units match ``budget_mean``.
        per_player_floor: Minimum per-player volume used to set the lower target
            (``N * per_player_floor``).  Units match ``budget_mean``.
        per_player_cap: Hard ceiling clipped onto each player's new mean before
            ratio rescaling.
    """
    teams = player_profile.loc[player_profile["team"] != 0].groupby("team")
    for _team, team_df in teams:
        modeled = len(team_df)
        unmodeled_reserve = max(0, typical_rotation - modeled) * avg_unmodeled_min
        apply_volume_budget(
            player_profile,
            market,
            team_df.index,
            target=max(budget_mean - unmodeled_reserve, modeled * per_player_floor),
            per_player_cap=per_player_cap,
        )


def fetch_upcoming_games(
    league: str, season: str | int, today: date
) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """Map each team to its next matchup, and to each matchup by day, from the league schedule.

    Reads ``ScheduleLeagueV2``, which lists every game of the season. The broadcast
    schedule endpoint lists televised games only, so most home teams would be served as
    away. Shared by the NBA and WNBA ``update`` paths; ``season`` is the endpoint's
    (``"2026-27"`` for the NBA, the year for the WNBA). Returns
    ``{team_abbr: {"Opponent": str, "Home": bool}}`` for each team's first game from
    ``today`` through the look-ahead window, then the same entries for every game in the
    window, keyed ``(team_abbr, "YYYY-MM-DD")`` by the game's US Eastern date. Teams carry
    the offers' codes (``ABBR_MAP``: the schedule's NOP and PDX are our NO and POR).

    A fetch that fails every retry leaves both maps empty, so the league's rows read as
    away games instead of the league dropping off the board.
    """
    try:
        games = nba_client.schedule_games(league, season)
    except NBAStatsError:
        logger.warning(f"{league} schedule unavailable: every {league} row reads as away")
        return {}, {}

    window = {
        (today + timedelta(days=offset)).isoformat() for offset in range(_SCHEDULE_LOOKAHEAD_DAYS)
    }
    upcoming_games: dict[str, dict] = {}
    games_by_date: dict[tuple[str, str], dict] = {}
    # Games come in date order, so the first game a team is seen in is its next one.
    for game in games:
        day = game["gameDateEst"][:10]
        home, away = game["homeTeam"]["teamTricode"], game["awayTeam"]["teamTricode"]
        # A knockout game names no teams until its bracket settles (NBA Cup placeholders).
        if day not in window or not (home and away):
            continue
        home, away = ABBR_MAP.get(home, home), ABBR_MAP.get(away, away)
        identity = (
            {"Game ID": game["gameId"], "Commence": game["gameDateTimeUTC"]}
            if "gameId" in game
            else {}
        )
        games_by_date[home, day] = {"Opponent": away, "Home": True, **identity}
        games_by_date[away, day] = {"Opponent": home, "Home": False, **identity}
        upcoming_games.setdefault(home, games_by_date[home, day])
        upcoming_games.setdefault(away, games_by_date[away, day])
    return upcoming_games, games_by_date


@dataclasses.dataclass(frozen=True)
class ComboSpec:
    """Pure config for one derived market: no instance data access at build time."""

    marginals: tuple[tuple[str, float], ...]  # book-quoted components: (submarket, weight)
    sampled: tuple[str, ...] = ()  # book-quoted, weight-0 (post-visible only)
    bernoulli: tuple[tuple[str, float], ...] = ()  # (name, weight); p via _combo_bernoulli_p
    assumable: frozenset[str] = frozenset()  # marginals allowed to fall back to a trailing rate
    post_builder: Callable | None = None  # (stats_obj, player, date) -> post fn | None
    analytics: tuple[str, ...] = ()  # provenance labels (e.g. "hit_shares", "win_map", "hbp")


# A sum still counts as a book quote while at most a quarter of its component markets are
# carried by `Stats._assumed_component` rather than priced. Past that the book information
# no longer dominates and the result is a model, which belongs to the component-model blend
# lane and its scorecard, not to this layer's quote ladder.
_MAX_ASSUMED_COMPONENT_SHARE: float = 0.25


def _relocated_under_prob(under_prob: Callable, shift: float, line: float) -> float:
    """The component sum's CDF moved to a new location: ``F_new(x) = F(x - shift)``."""
    return under_prob(line - shift)


class Stats:
    """A parent class for handling and analyzing sports statistics.

    Attributes:
        gamelog (pd.DataFrame): Player game logs.
        players (dict): Player specific data; a DataFrame in the NFL class.
        season_start (date): The start date of the season.

    Methods:
        parse_game(game): Hook: parses one game. No-op on base.
        load(): Loads game logs from a file.
        update(): Updates the gamelog with new game data.
        get_stats(market, offers, date): Builds the feature rows for the offered players.
        get_training_matrix(market, cutoff_date): Builds the training matrix for a market.
    """

    # The columns base_profile starts each profile with; a league leaves out those it never fills.
    player_profile_seed: tuple[str, ...] = (
        "team",
        "age",
        "position",
        "depth",
        "z",
        "position z",
        "home",
        "moneyline gain",
        "totals gain",
    )
    defense_profile_seed: tuple[str, ...] = (
        "avg",
        "home",
        "moneyline gain",
        "totals gain",
        "position",
        "comps",
    )

    def __init__(self):
        self.gamelog = pd.DataFrame()
        self.teamlog = pd.DataFrame()
        self.archive = {}
        self.players = {}
        self.season_start = datetime(year=1900, month=1, day=1).date()
        self.playerStats = {}
        self.edges = {}
        self.positions = []
        self.dvp_index = {}
        self.dvpoa_latest_date = datetime(year=1900, month=1, day=1).date()
        self.bucket_latest_date = datetime(year=1900, month=1, day=1).date()
        self.bucket_market = ""
        self.profile_latest_date = datetime(year=1900, month=1, day=1).date()
        self.profiled_market = ""
        self.volume_stats = []
        # Markets whose combo quote reads the position get_depth writes to playerProfile
        # (NFL's fantasy hook); inject_backfilled_odds runs get_depth only for these.
        self.depth_quoted_markets: frozenset[str] = frozenset()
        self.playerProfile = pd.DataFrame()
        self.defenseProfile = pd.DataFrame()
        self.teamProfile = pd.DataFrame()
        self.upcoming_games = {}
        # Every scheduled game the league's update saw, by (team, "YYYY-MM-DD"): the map
        # above holds one game a team, so a later-dated offer cannot read its own there.
        self.upcoming_games_by_date: dict[tuple[str, str], dict] = {}
        # Archived moneylines and totals of upcoming games, by (reader, date, team): every
        # market's features read them, and nothing writes the archive while a run scores.
        self._upcoming_team_lines: dict[tuple[str, str, str], float] = {}
        self.usage_stat = ""
        self.tiebreaker_stat = ""
        self.comps = {}
        # Per-week comp cache (training matrix path). ``_ensure_comps(date)``
        # routes the active ``self.comps`` to the entry keyed by the
        # ``(season, week-of-Wednesday)`` bucket that contains ``date``, and
        # rebuilds on cache miss.
        self._comps_by_week: dict = {}
        self._current_comps_key = None
        # Per-comp-pool cache of the static (player, comp, position, dist,
        # weight) pairs DataFrame. Keyed by ``_current_comps_key`` so it
        # invalidates in lockstep with ``self.comps``. Lets ``base_profile``
        # and ``get_stats`` skip the Python tuple-loop rebuild per gameday.
        self._comp_pairs_cache: dict = {}
        self.model_dependency_root: Path | None = None
        self.model_dependency_namespace = DEPENDENCY_NAMESPACE
        self.snapshot_only_rebuild = False
        self.model_dependency_inventory: dict[str, str] = {}
        # A training matrix build revisits the same immutable gamelog for every slate, as an
        # NHL cold rebuild does. Cache normalized dates, player names and the active gameday
        # only then; live serving stays uncached so in-place collector updates are visible.
        self._logs_frozen = False
        self._snapshot_date_cache: dict[str, tuple[tuple[int, int, str], pd.Series]] = {}
        self._snapshot_gameday_cache: tuple[tuple[int, int, str, date], pd.DataFrame] | None = None
        self._snapshot_player_name_cache: tuple[tuple[int, int, str], pd.Series] | None = None

    def _reuse_log_caches(self) -> bool:
        """Whether the logs hold still: inside a matrix build, or an NHL cold rebuild."""
        return self._logs_frozen or (self.league == "NHL" and self.snapshot_only_rebuild)

    def _normalized_log_dates(self, frame: pd.DataFrame, *, cache_name: str) -> pd.Series:
        """Return normalized log dates, cached while the logs hold still."""
        date_column = self.log_strings["date"]
        if not self._reuse_log_caches():
            return pd.to_datetime(frame[date_column]).dt.normalize()

        key = (id(frame), len(frame), date_column)
        cached = self._snapshot_date_cache.get(cache_name)
        if cached is None or cached[0] != key:
            cached = (key, pd.to_datetime(frame[date_column]).dt.normalize())
            self._snapshot_date_cache[cache_name] = cached
            if cache_name == "gamelog":
                self._snapshot_gameday_cache = None
        return cached[1]

    def _gamelog_dates(self) -> pd.Series:
        """Return normalized gamelog dates."""
        return self._normalized_log_dates(self.gamelog, cache_name="gamelog")

    def _teamlog_dates(self) -> pd.Series:
        """Return normalized team-log dates."""
        return self._normalized_log_dates(self.teamlog, cache_name="teamlog")

    def _gamelog_on(self, target_date: date) -> pd.DataFrame:
        """Return one historical gameday, reused while the logs hold still.

        Its names are accent-free, as offers, the roster and the short gamelog carry them: NBA
        rows stored before mid-November 2026 hold raw ones ("Nikola Jokić"), which match no offer.
        """
        reuse = self._reuse_log_caches()
        key = (id(self.gamelog), len(self.gamelog), self.log_strings["date"], target_date)
        cached = self._snapshot_gameday_cache
        if not reuse or cached is None or cached[0] != key:
            player_col = self.log_strings["player"]
            frame = self.gamelog.loc[self._gamelog_dates() == pd.Timestamp(target_date)]
            frame = frame.assign(**{player_col: frame[player_col].map(remove_accents)})
            if not reuse:
                return frame
            cached = (key, frame)
            self._snapshot_gameday_cache = cached
        # Callers may replace the index; keep the cached frame structurally immutable.
        return cached[1].copy(deep=False)

    def _normalized_gamelog_players(self) -> pd.Series:
        """Return accent-normalized player names, cached while the logs hold still."""
        player_column = self.log_strings["player"]
        if not self._reuse_log_caches():
            return self.gamelog[player_column].apply(remove_accents)

        key = (id(self.gamelog), len(self.gamelog), player_column)
        if self._snapshot_player_name_cache is None or self._snapshot_player_name_cache[0] != key:
            players = self.gamelog[player_column].apply(remove_accents)
            self._snapshot_player_name_cache = (key, players)
        return self._snapshot_player_name_cache[1]

    def parse_game(self, game):
        """Parse a single game API response and update ``self.gamelog``.

        Args:
            game (dict): A dictionary representing a game.

        Returns:
            None
        """

    def load(self):
        """Read cached gamelog / teamlog / players artifacts for this league.

        The on-disk shape is uniform across leagues (one parquet/JSON bundle
        per league, see :mod:`sportstradamus.helpers.io`). Subclasses with
        league-specific post-processing (NFL roster validation, MLB
        affinity CSVs) override and either replace this body entirely or
        call ``super().load()`` first. The league key is derived from
        ``self.league`` so a single base implementation serves NBA, WNBA,
        and NHL — see :ref:`STYLE_GUIDE §2.6 <three-occurrences>`.
        """
        league_data = read_gamelog(self.league.lower())
        self.gamelog = league_data["gamelog"]
        self.teamlog = league_data["teamlog"]
        self.players = league_data["players"]

    def _set_season_start(self, day):
        """Adopt a season start date. Leagues with a derived season label
        (NBA's ``"2025-26"`` string, WNBA's year) override to re-derive it.
        """
        self.season_start = day

    def adopt_feed_opener(self) -> None:
        """Move ``season_start`` to the feed's opening night when that opens a new season.

        When the activity feed has observed an opening night
        (:func:`odds_budget.season_opener`) more than ``SEASON_MAX_DAYS``
        after the season start held, it opens a new season and is adopted —
        season-year API params and ``DaysIntoSeason`` then track the real
        calendar without an annual code edit. A nearer one falls inside the
        season already held and is ignored: it was captured mid-season, when
        a league came back from a break. ``SPORTSTRADAMUS_FORCE_UPDATE=1``
        pins ``season_start``, so replay tools keep manual control.

        :meth:`update` calls it before fetching. ``meditate --full-rebuild``
        skips ``update`` and calls it after :meth:`load`, so rebuilt rows count
        ``DaysIntoSeason`` from the same opener served rows do.
        """
        if os.environ.get("SPORTSTRADAMUS_FORCE_UPDATE"):
            return
        opener = odds_budget.season_opener(self.league)
        if opener is not None and (opener - self.season_start).days > SEASON_MAX_DAYS:
            self._set_season_start(opener)

    def update(self) -> None:
        """Fetch new game data from the league API and append to ``self.gamelog``.

        Skipped outside the league's season window — open from 10 days
        before the next scheduled game to 10 days after the last one, per
        the feed-derived :func:`odds_budget.update_window_open`. Set
        ``SPORTSTRADAMUS_FORCE_UPDATE=1`` to run an offseason update anyway
        (gamelog rebuilds, historical backfills). Inside the window it adopts
        the feed's season opener (:meth:`adopt_feed_opener`) before fetching.
        """
        if not odds_budget.update_window_open(self.league, self.season_start):
            logger.info(f"{self.league} update skipped: outside season window")
            return
        self.adopt_feed_opener()
        self._update()

    def _update(self):
        """League-specific fetch behind the :meth:`update` season gate."""

    def _full_clean_due(self) -> bool:
        """Whether an update runs the league's clean pass over its whole gamelog.

        Due once the season held is over (it began more than ``SEASON_MAX_DAYS`` ago),
        or at any time while ``clean_data`` is set.
        """
        oldest_live_start = datetime.today().date() - timedelta(days=SEASON_MAX_DAYS)
        return self.season_start < oldest_live_start or clean_data

    def _enrich_team_markets(
        self,
        df: pd.DataFrame,
        *,
        date_col: str = "gameday",
        team_col: str = "team",
        mask: "np.ndarray | None" = None,
    ) -> None:
        """In-place: populate ``moneyline`` / ``totals`` columns from the archive.

        Two bulk DuckDB queries (one per market) replace the per-row
        ``archive.get_moneyline`` / ``archive.get_total`` ``DataFrame.apply``
        loops that previously dominated ``update()`` wall time — point
        lookups across a full-history gamelog ran into the millions of
        serial queries and took minutes. The bulk path is two queries plus
        an in-Python dict lookup per row.

        Lines are read as of :data:`GAME_LINE_TRAINING_CUTOFF` on each row's
        game date. The newest quote the archive holds for a finished game is
        often one taken during play, which serving never sees.

        Args:
            df: Frame to enrich. Must have a date column and a team column;
                values are written back via ``df.loc[mask, col]``.
            date_col: Name of the date column (``gameday`` for NFL/MLB
                shaped frames, ``gameDate`` for MLB game logs,
                ``GAME_DATE`` for NBA-shaped frames).
            team_col: Name of the team column.
            mask: Optional boolean mask scoping enrichment to a subset.
                ``None`` enriches the whole frame.

        Fallback values match the per-row helpers: ``0.5`` for moneyline,
        :attr:`Archive.default_totals` per league for totals.
        """
        if df.empty:
            return
        if mask is None:
            mask = np.ones(len(df), dtype=bool)
        if not mask.any():
            return
        subset = df.loc[mask]
        unique_dates = subset[date_col].unique()
        ml_map = archive.get_team_market_map(
            self.league, "Moneyline", dates=unique_dates, cutoff=GAME_LINE_TRAINING_CUTOFF
        )
        tot_map = archive.get_team_market_map(
            self.league, "Totals", dates=unique_dates, cutoff=GAME_LINE_TRAINING_CUTOFF
        )
        default_total = archive.default_totals.get(self.league, 1)
        keys = list(zip(subset[date_col].astype(str).str[:10], subset[team_col], strict=False))
        df.loc[mask, "moneyline"] = [ml_map.get(k, 0.5) for k in keys]
        df.loc[mask, "totals"] = [tot_map.get(k, default_total) for k in keys]

    @staticmethod
    def _build_comps(knn, profile_df, min_comps=5, max_comps=20):
        """Build comp lists with distances using a hybrid k-NN + radius approach.
        Guarantees at least min_comps and caps at max_comps per player.
        Results are sorted by distance (closest first).
        """
        n_players = len(profile_df)
        # +1 to k-NN query to account for self being excluded
        k_floor = min(min_comps + 1, n_players)
        k_ceil = min(max_comps, n_players - 1)

        # Step 1: k-NN to get guaranteed minimum comps (includes self at distance 0)
        d_knn, i_knn = knn.query(profile_df.values, k=k_floor)
        # Step 2: radius from median of k-NN max distances
        r = np.quantile(np.max(d_knn, axis=1), 0.5)
        i_rad, d_rad = knn.query_radius(
            profile_df.values, r, sort_results=True, return_distance=True
        )

        players = profile_df.index
        comps = {}
        for j in range(n_players):
            # Merge k-NN and radius results, deduplicate, exclude self
            seen = {}
            for idx, dist in zip(i_knn[j], d_knn[j], strict=False):
                if idx != j:
                    seen[idx] = dist
            for idx, dist in zip(i_rad[j], d_rad[j], strict=False):
                if idx != j and (idx not in seen or dist < seen[idx]):
                    seen[idx] = dist
            sorted_pairs = sorted(seen.items(), key=lambda x: x[1])[:k_ceil]
            comps[players[j]] = {
                "comps": [str(players[idx]) for idx, _ in sorted_pairs],
                "distances": [round(float(dist), 4) for _, dist in sorted_pairs],
            }
        return comps

    def update_player_comps(self) -> None:
        """League hook: refresh external data the comp build reads. Default no-op.

        Only MLB overrides it — its comps come from downloaded Statcast affinity
        tables rather than a BallTree fitted from the gamelog.
        """

    def _compute_comps(self, target_game_date: "date | None" = None) -> None:
        """Build comps from loaded data. Override in subclass.

        Args:
            target_game_date: Optional date the comps should reflect "as of".
                Subclasses with point-in-time profile assembly (currently NFL)
                use it to bound the comp pool to games strictly before this
                date. Subclasses that don't accept it must still tolerate the
                keyword argument so the training-matrix caller can pass it
                uniformly; for those leagues the comps remain today()-bound
                and the legacy lookahead leakage is not yet addressed.
        """

    def _comp_target_key(self, date: "date") -> int:
        """Cache key for the comp pool active at ``date``.

        Default heuristic: the week index of the most-recent Wednesday on or
        before ``date``. Wednesday is the operator-confirmed retrain boundary;
        within a Wed→Wed window all gamedays share the same comp pool,
        matching live retrain cadence. Subclasses with schedule semantics
        (NFL) may override to return a (season, schedule-week) tuple.
        """
        wed_offset = (date.weekday() - 2) % 7  # Monday=0..Sunday=6; Wednesday=2
        most_recent_wed = date - timedelta(days=wed_offset)
        return most_recent_wed.toordinal() // 7

    def _ensure_comps(self, date: "date") -> None:
        """Materialize ``self.comps`` for the comp pool active at ``date``.

        Routes ``self.comps`` to the per-week cache entry containing ``date``,
        keyed by :meth:`_comp_target_key`. The first visit to a (season, week)
        bucket calls :meth:`_compute_comps` with the date so per-league code can
        bound the comp pool point-in-time; later visits to the same bucket are
        O(1) swaps. This eliminates the look-ahead leakage where a 2023 training
        row's comps "know" the 2025 player population. Inference passes
        ``today()``, so it builds one pool per process and reuses it.
        """
        # TODO(comp-leakage-mlb): StatsNFL, StatsNBA, StatsWNBA, and StatsNHL
        # all honor ``target_game_date`` and gate their comp pool on the
        # appropriate season-cut. StatsMLB still relies on the today() affinity
        # match-score CSVs (``affinity_pitchersBySHV_matchScores.csv`` /
        # ``affinity_hittersByHittingProfile_matchScores.csv``) loaded in
        # ``StatsMLB.load`` and has no ``_compute_comps`` override; the
        # training matrix path therefore reuses that fixed snapshot across
        # every gameday. A true fix needs historical baseballsavant exports
        # (the published CSV is current-state only) so this leakage stays
        # open until that data source is wired in.
        target_key = self._comp_target_key(date)
        if self._current_comps_key == target_key and self.comps:
            return

        cached = self._comps_by_week.get(target_key)
        if cached is not None:
            self.comps = cached
            self._current_comps_key = target_key
            return

        self._compute_comps(target_game_date=date)
        self._comps_by_week[target_key] = self.comps
        self._current_comps_key = target_key

    @staticmethod
    def _flatten_comp_records(comps: dict) -> list[tuple]:
        """Flatten ``{position: {player: {comps, distances}}}`` to
        (player, comp, position, dist, weight) records, weight = 1/(1+dist).

        Skips non-dict levels and MLB-style list comp structures (which yield no
        records here). The Python tuple-loop runs once per comp-pool swap via the
        ``_comp_pairs`` cache, not once per gameday.
        """
        records = []
        for position, pos_comps in comps.items():
            if not isinstance(pos_comps, dict):
                continue
            for player, comp_data in pos_comps.items():
                if not isinstance(comp_data, dict):
                    continue
                comps_list = comp_data.get("comps")
                dist_list = comp_data.get("distances")
                if not comps_list or dist_list is None:
                    continue
                for comp, dist in zip(comps_list, dist_list, strict=False):
                    if comp == player:
                        continue
                    d = float(dist)
                    records.append((player, comp, position, d, 1.0 / (1.0 + d)))
        return records

    def _comp_pairs(self) -> pd.DataFrame:
        """Return the static (player, comp, position, dist, weight) pairs DataFrame.

        Cached per ``_current_comps_key`` so the Python tuple-loop that flattens
        ``self.comps`` only runs once per comp-pool swap (i.e. once per training
        week), not once per gameday. ``base_profile`` and ``get_stats`` consume
        this to derive the per-day comp features via vectorized ops.

        MLB-style comp structures (``{"pitchers": {pid: [id1, id2, ...]}}`` --
        lists rather than ``{"comps": ..., "distances": ...}`` dicts) yield an
        empty frame here; the MLB code path in ``get_stats`` operates directly
        on ``self.comps`` and does not call into this helper.
        """
        key = self._current_comps_key
        cached = self._comp_pairs_cache.get(key)
        if cached is not None:
            return cached

        records = self._flatten_comp_records(self.comps)
        if not records:
            pairs = pd.DataFrame(columns=["player", "comp", "position", "dist", "weight"])
        else:
            pairs = pd.DataFrame.from_records(
                records, columns=["player", "comp", "position", "dist", "weight"]
            )
        self._comp_pairs_cache[key] = pairs
        return pairs

    @staticmethod
    def _vectorized_weighted_quantiles(
        df_sorted: pd.DataFrame, qs: list[float]
    ) -> dict[float, pd.Series]:
        """Per-player distance-weighted quantile of ``comp_mean``.

        Replaces the per-group ``DataFrame.groupby.apply(_weighted_q)`` recipe
        with a single sort + cumsum + np.interp pass. ``df_sorted`` must hold
        ``['player', 'comp_mean', 'weight']`` already ordered by
        ``('player', 'comp_mean')``. Returns ``{q: Series(indexed by player)}``.
        """
        if df_sorted.empty:
            return {q: pd.Series(dtype=float) for q in qs}

        grouper = df_sorted.groupby("player", sort=False)
        group_sizes = grouper.size()
        players_idx = group_sizes.index
        sizes = group_sizes.to_numpy()
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        ends = starts + sizes

        cum_w = grouper["weight"].cumsum().to_numpy()
        total_w = grouper["weight"].transform("sum").to_numpy()
        cum_norm = np.divide(cum_w, total_w, out=np.zeros_like(cum_w), where=total_w > 0)
        vals = df_sorted["comp_mean"].to_numpy()

        results: dict[float, pd.Series] = {}
        for q in qs:
            out = np.full(len(players_idx), np.nan, dtype=np.float64)
            for i, (s, e) in enumerate(zip(starts, ends, strict=False)):
                if total_w[s] <= 0:
                    continue
                out[i] = np.interp(q, cum_norm[s:e], vals[s:e])
            results[q] = pd.Series(out, index=players_idx)
        return results

    def _join_fp_team_features(self, date) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        """League hook: return ``(team_features, defense_features)`` for ``date``.

        Default no-op returns ``(None, None)``. Override on a league subclass
        to plug an external team-grain data source into ``teamProfile`` /
        ``defenseProfile``. The frames must be indexed by the same key the
        gamelog uses for the team / opponent columns (abbreviation for NFL).
        ``base_profile`` join-left-merges them after the existing teamlog
        aggregation so absent teams degrade to NaN-then-zero downstream.
        """
        return None, None

    def _join_fp_player_features(self, date) -> pd.DataFrame | None:
        """League hook: return season-to-date per-player FP feature frame for ``date``.

        Default no-op returns ``None``. Override on a league subclass to plug an
        external player-grain data source into ``playerstats``. The frame must
        be indexed by the same key ``base_profile``'s ``playerstats`` uses
        (``log_strings['player']`` value, post-``remove_accents``). Column
        names should be RAW ``{name}_asof`` (no ``Player`` prefix) — the
        ``add_prefix("Player ")`` step downstream in ``get_stats`` /
        ``get_feature_columns`` prepends the namespace once, producing the
        ``Player {name}_asof`` keys the feature filter expects.
        """
        return None

    def _collector_asof_features(
        self, grain_dir, key_col, meta_cols, season, date, *, key_transform=remove_accents
    ):
        """Cached as-of collector feature frame for one grain (player or team).

        Shared body for the CTG (NBA) / savant (MLB) hook overrides: builds a
        :class:`DatedSnapshotStore` for ``grain_dir`` and returns the merged
        ``{col}_asof`` frame from :func:`load_asof_features`, memoized per
        ``(grain_dir, season, date)`` like the NFL FP as-of cache. An unset
        ``key_col`` (join schema not yet captured for the source) short-circuits
        inside ``load_asof_features`` to ``None`` — gamelog-only features.
        """
        if getattr(self, "_collector_asof_cache", None) is None:
            self._collector_asof_cache: dict = {}
        cache_key = (grain_dir, season, str(date))
        if cache_key not in self._collector_asof_cache:
            store = DatedSnapshotStore(grain_dir, grain_dir)
            self._collector_asof_cache[cache_key] = load_asof_features(
                store, season, date, key_col, meta_cols, key_transform=key_transform
            )
        return self._collector_asof_cache[cache_key]

    def _profile_stat_types(self):
        if self.league in ("NBA", "WNBA"):
            stat_types = self.stat_types
            team_stat_types = self.team_stat_types
        elif self.league == "NFL":
            stat_types = (
                self.stat_types["passing"]
                + self.stat_types["rushing"]
                + self.stat_types["receiving"]
            )
            team_stat_types = list(
                dict.fromkeys(self.stat_types["offense"] + self.stat_types["defense"])
            )
        elif self.league == "MLB":
            stat_types = self.stat_types["pitching"] + self.stat_types["batting"]
            team_stat_types = (
                self.stat_types["fielding"]
                + self.stat_types["pitching"]
                + self.stat_types["batting"]
            )
        elif self.league == "NHL":
            stat_types = self.stat_types["skater"] + self.stat_types["goalie"]
            team_stat_types = self.team_stat_types
        return stat_types, team_stat_types

    def _player_recent_slope(self, frame, value_cols):
        """Per-player OLS slope of each value col over his last ``PROFILE_SHORT_GAMES`` games.

        Rank-indexed least-squares slope, zeroed for players with fewer than
        ``_MIN_GAMES_FOR_TRENDS`` total games. Shared by the efficiency-stat
        ``growth`` profile columns and the comp-trend market signal.
        """
        _pc = self.log_strings["player"]
        recent = frame.groupby(_pc).tail(PROFILE_SHORT_GAMES).copy()
        recent["_rank"] = recent.groupby(_pc).cumcount()
        grp = recent.groupby(_pc)
        n = grp.size()
        sum_r = grp["_rank"].sum()
        sum_r2 = (recent["_rank"] ** 2).groupby(recent[_pc]).sum()
        denom = (n * sum_r2 - sum_r**2).replace(0, np.nan)
        valid = [c for c in value_cols if c in recent.columns]
        sum_y = grp[valid].sum()
        iy = recent[valid].multiply(recent["_rank"], axis=0)
        sum_iy = iy.groupby(recent[_pc]).sum()
        slopes = (sum_iy.multiply(n, axis=0) - sum_y.multiply(sum_r, axis=0)).div(denom, axis=0)
        total = frame.groupby(_pc).size()
        slopes.loc[total < _MIN_GAMES_FOR_TRENDS] = 0.0
        return slopes.fillna(0).infer_objects(copy=False)

    def _build_player_profile_stats(self, stat_types, date):
        _filled_gl = self.short_gamelog.fillna(0).infer_objects(copy=False)
        _player_col = self.log_strings["player"]
        # Intersect stat_types with available gamelog columns so partial fixtures
        # (e.g. tests/integration's cached parquets that don't reload the full
        # gamelog) don't KeyError. Production runs have all expected columns
        # after Stats.update(); this is purely defensive for fixture mode.
        _avail_stats = [s for s in stat_types if s in _filled_gl.columns]
        playerstats = _filled_gl.groupby(_player_col)[_avail_stats].mean(numeric_only=True)

        _recent = _filled_gl.groupby(_player_col).tail(PROFILE_SHORT_GAMES)
        playershortstats = (
            _recent.groupby(_recent[_player_col])[_avail_stats]
            .mean()
            .fillna(0)
            .infer_objects(copy=False)
            .add_suffix(" short", 1)
        )

        playertrends = self._player_recent_slope(_filled_gl, stat_types).add_suffix(" growth", 1)

        playerstats = playerstats.join(playershortstats)
        playerstats = playerstats.join(playertrends)

        # League hook: external player-grain feature source (e.g. NFL
        # season-to-date FP aggregates from `load_through_one_year`). Override
        # ``_join_fp_player_features`` to return a frame indexed by the same
        # player-name key as ``playerstats``, with columns already prefixed
        # ``Player {name}_asof`` — joined left so missing players degrade to
        # NaN-then-zero downstream.
        fp_player_features = self._join_fp_player_features(date)
        if fp_player_features is not None and not fp_player_features.empty:
            playerstats = playerstats.join(fp_player_features, how="left")
        return playerstats

    def _build_team_defense_profile(self, team_stat_types, date):
        _team_col = self.log_strings["team"]
        _team_last10 = self.short_teamlog.groupby(_team_col).tail(10)
        teamstats = _team_last10.groupby(_team_last10[_team_col])[team_stat_types].mean()

        # League hook: per-league augmentation of teamstats / defenseProfile with
        # external-data-source features (e.g. NFL FP team-grain weekly snapshots).
        # Default no-op returns ``None``; NFL overrides return abbreviation-indexed
        # ``(team_features, defense_features)`` frames merged in below.
        fp_team_features, fp_defense_features = self._join_fp_team_features(date)
        if fp_team_features is not None and not fp_team_features.empty:
            teamstats = teamstats.join(fp_team_features, how="left")

        self.defenseProfile = (
            self.defenseProfile.join(teamstats, how="right").fillna(0).infer_objects(copy=False)
        )
        self.defenseProfile.index.name = self.log_strings["opponent"]
        if fp_defense_features is not None and not fp_defense_features.empty:
            self.defenseProfile = (
                self.defenseProfile.join(fp_defense_features, how="left")
                .fillna(0)
                .infer_objects(copy=False)
            )

        self.teamProfile = teamstats

    @line_profiler.profile
    def window_short_logs(self, date):
        """Slice the player and team logs to the 300-day as-of window before ``date``.

        The cheap prefix of ``base_profile``: quote resolution and the combo-market
        fallbacks need only this window, not the profile frames built from it.
        """
        window_start = pd.Timestamp(date - timedelta(days=_SHORT_LOG_WINDOW_DAYS))
        target_date = pd.Timestamp(date)

        gameDates = self._gamelog_dates()
        short_mask = (window_start <= gameDates) & (gameDates < target_date)
        self.short_gamelog = self.gamelog[short_mask].copy()
        _pc = self.log_strings["player"]
        self.short_gamelog[_pc] = self._normalized_gamelog_players().loc[short_mask].to_numpy()
        gameDates = self._teamlog_dates()
        self.short_teamlog = self.teamlog[
            (window_start <= gameDates) & (gameDates < target_date)
        ].copy()

    def base_profile(self, date=datetime.today().date()):
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d").date()
        elif isinstance(date, datetime):
            date = date.date()
        if date == self.profile_latest_date:
            return

        self.profile_latest_date = date
        # The frames rebuilt below hold no market's columns, so the market profiled last must
        # be profiled again, also when a caller other than profile_market moved the date.
        self.profiled_market = ""

        self.playerProfile = pd.DataFrame(columns=list(self.player_profile_seed))
        self.defenseProfile = pd.DataFrame(columns=[*self.defense_profile_seed, *self.positions])

        self.window_short_logs(date)

        stat_types, team_stat_types = self._profile_stat_types()
        playerstats = self._build_player_profile_stats(stat_types, date)
        self._build_team_defense_profile(team_stat_types, date)

        self.playerProfile = (
            self.playerProfile.join(playerstats, how="right").fillna(0).infer_objects(copy=False)
        )
        self.playerProfile.drop_duplicates(inplace=True)

    def _apply_position_z(self, market):
        for position in self.positions:
            positionLogs = self.short_gamelog.loc[
                self.short_gamelog[self.log_strings["position"]] == position
            ]
            positionGroups = positionLogs.groupby(self.log_strings["player"])
            positionAvg = positionGroups[market].mean().mean()
            positionStd = positionGroups[market].mean().std()
            if positionAvg == 0 or positionStd == 0:
                continue
            idx = sorted(
                set(positionGroups.groups.keys()).intersection(set(self.playerProfile.index))
            )
            self.playerProfile.loc[idx, "position z"] = (
                (positionGroups[market].mean() - positionAvg).div(positionStd).astype(float)
            )
            positionGroups = positionLogs.groupby(
                [self.log_strings["opponent"], self.log_strings["game"]]
            )
            positionGames = positionGroups[market].sum()
            positionGroups = positionGames.groupby(self.log_strings["opponent"])
            leagueavg = positionGroups.mean().mean()
            if leagueavg == 0:
                self.defenseProfile[position] = 0
            else:
                self.defenseProfile[position] = positionGroups.mean().div(leagueavg) - 1

    def _apply_comp_features(self, date, market, _all_mean, _all_trend):
        # Pass ``date`` so the training-matrix iteration rebuilds the comp
        # pool whenever the advancing date crosses into a new Wednesday-keyed
        # week (see :meth:`_ensure_comps`). The inference / cron path passes
        # today(), so it builds one pool on the first market and reuses it.
        self._ensure_comps(date=date)
        _pairs = self._comp_pairs()
        if not _pairs.empty:
            # Per-day dynamic step: bind market-specific ``_all_mean`` to the
            # cached static pairs. The Python tuple-loop that flattens
            # ``self.comps`` lives in ``_comp_pairs`` and only runs on
            # comp-pool swap (per training week), not per gameday.
            _cp_df_p = _pairs.loc[
                _pairs["player"].isin(_all_mean.index), ["player", "comp", "weight"]
            ].copy()
            _cp_df_p["comp_mean"] = _cp_df_p["comp"].map(_all_mean)
            _cp_df_p = _cp_df_p.dropna(subset=["comp_mean"])
            if not _cp_df_p.empty:
                _wsum_p = (
                    (_cp_df_p["comp_mean"] * _cp_df_p["weight"]).groupby(_cp_df_p["player"]).sum()
                )
                _wcnt_p = _cp_df_p["weight"].groupby(_cp_df_p["player"]).sum()
                _comp_wmean = (_wsum_p / _wcnt_p).reindex(self.playerProfile.index)
                self.playerProfile["comps mean"] = _comp_wmean

                # Empirical-Bayes shrinkage of the comp mean toward the
                # position baseline. ``_comp_wmean`` is the distance-
                # weighted estimator; ``n_eff`` (weight mass) substitutes
                # for sample size in the K/(K+n) shrinkage factor. The
                # baseline is the population mean of comp means rather
                # than the global market mean -- that's the right anchor
                # because the comp pool already filters on the position's
                # usage band.
                _baseline = float(_cp_df_p["comp_mean"].mean())
                _shrinkage = _wcnt_p / (_wcnt_p + _COMP_EB_PRIOR_K)
                _comp_eb = (_shrinkage * _comp_wmean + (1.0 - _shrinkage) * _baseline).reindex(
                    self.playerProfile.index
                )
                self.playerProfile["comps mean (EB)"] = _comp_eb

                # Distance-weighted comp p25 / p75: np.interp(q, cum_w_norm, sorted_vals)
                # vectorized across all players via :meth:`_vectorized_weighted_quantiles`.
                _sorted = (
                    _cp_df_p[["player", "comp_mean", "weight"]]
                    .sort_values(["player", "comp_mean"])
                    .reset_index(drop=True)
                )
                _qs = self._vectorized_weighted_quantiles(
                    _sorted, [_COMP_QUANTILE_LO, _COMP_QUANTILE_HI]
                )
                self.playerProfile["comps p25"] = _qs[_COMP_QUANTILE_LO].reindex(
                    self.playerProfile.index
                )
                self.playerProfile["comps p75"] = _qs[_COMP_QUANTILE_HI].reindex(
                    self.playerProfile.index
                )

                # Wide comp spread flags an unreliable ``comps mean`` anchor.
                _dev = _cp_df_p["comp_mean"] - _cp_df_p["player"].map(_comp_wmean)
                _wvar = (_dev**2 * _cp_df_p["weight"]).groupby(_cp_df_p["player"]).sum() / _wcnt_p
                self.playerProfile["comps std"] = np.sqrt(_wvar).reindex(self.playerProfile.index)

                # Distance-weighted mean of comps' recent market slope -- mirrors
                # comps mean but over the per-player trend (_all_trend) rather
                # than the level (_all_mean).
                _cg = _cp_df_p.assign(comp_trend=_cp_df_p["comp"].map(_all_trend)).dropna(
                    subset=["comp_trend"]
                )
                _g_wsum = (_cg["comp_trend"] * _cg["weight"]).groupby(_cg["player"]).sum()
                _g_wcnt = _cg["weight"].groupby(_cg["player"]).sum()
                self.playerProfile["comps trend"] = (_g_wsum / _g_wcnt).reindex(
                    self.playerProfile.index
                )

    def _begin_profile_market(self, market, date) -> "date | None":
        """Normalize ``date``, refresh the base profile for ``market``, and return it.

        Returns ``None`` when ``(market, date)`` is already the active profile and
        the caller should return early; otherwise runs :meth:`base_profile`, records
        ``market`` as current, and returns the normalized ``date`` for the caller to
        reuse downstream (the comp path needs a real ``date``, not a ``str``). The
        subclass ``profile_market`` overrides share this guard.
        """
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d").date()
        elif isinstance(date, datetime):
            date = date.date()
        if market == self.profiled_market and date == self.profile_latest_date:
            return None

        self.base_profile(date)
        self.profiled_market = market
        return date

    @line_profiler.profile
    def profile_market(self, market, date=datetime.today().date()):
        date = self._begin_profile_market(market, date)
        if date is None:
            return

        # Participation filter as two grouped reductions: a Python lambda per player group is slow.
        _pc = self.log_strings["player"]
        _played = self.short_gamelog[market]
        _player = self.short_gamelog[_pc]
        _agg = pd.DataFrame(
            {
                "count": _played.groupby(_player).count(),
                "clipped_mean": _played.clip(0, 1).groupby(_player).mean(),
            }
        )
        _valid_players = _agg[
            (_agg["clipped_mean"] > _MIN_PARTICIPATION_RATE) & (_agg["count"] > 1)
        ].index
        _filtered = self.short_gamelog[self.short_gamelog[_pc].isin(_valid_players)]
        playerGroups = _filtered.groupby(_pc)

        leagueavg = playerGroups[market].mean().mean()
        leaguestd = playerGroups[market].mean().std()
        if np.isnan(leagueavg) or np.isnan(leaguestd):
            return

        self.playerProfile[
            [
                "z",
                "home",
                "moneyline gain",
                "totals gain",
                "position z",
                "comps mean",
                "comps z",
                "comps raw",
                "comps z recent",
                "comps std",
                "comps trend",
            ]
        ] = 0.0
        self.playerProfile["z"] = (playerGroups[market].mean() - leagueavg).div(leaguestd)

        # Vectorized home split — avoids per-group .apply()
        _home_col = self.log_strings["home"]
        _home_mask = _filtered[_home_col].astype(bool)
        _home_mean = _filtered.loc[_home_mask].groupby(_pc)[market].mean()
        _all_mean = playerGroups[market].mean()
        _all_trend = self._player_recent_slope(_filtered, [market])[market]
        self.playerProfile["home"] = _home_mean / _all_mean - 1

        defenseGroups = self.short_gamelog.groupby(
            [self.log_strings["opponent"], self.log_strings["game"]]
        )
        defenseGames = defenseGroups[[market, self.log_strings["home"], "moneyline", "totals"]].agg(
            {
                market: "sum",
                self.log_strings["home"]: lambda x: np.mean(x) > 0.5,
                "moneyline": "mean",
                "totals": "mean",
            }
        )
        defenseGroups = defenseGames.groupby(self.log_strings["opponent"])

        self.defenseProfile[
            [
                "avg",
                "home",
                "moneyline gain",
                "totals gain",
                "position",
                "comp n",
                "comp distance",
            ]
        ] = 0.0
        leagueavg = defenseGroups[market].mean().mean()
        leaguestd = defenseGroups[market].mean().std()
        self.defenseProfile["avg"] = defenseGroups[market].mean().div(leagueavg) - 1

        _def_home_mask = defenseGames[self.log_strings["home"]].astype(bool)
        _def_home_mean = (
            defenseGames.loc[_def_home_mask]
            .groupby(self.log_strings["opponent"])[market]
            .mean()
            .clip(0.1)
        )
        _def_all_mean = defenseGroups[market].mean().clip(0.1)
        self.defenseProfile["home"] = _def_home_mean / _def_all_mean - 1

        self._apply_position_z(market)

        # slope = (N*Σ(X*Y) - ΣX*ΣY) / (N*ΣX² - (ΣX)²)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            _ml_filled = _filtered["moneyline"].fillna(0.5).astype(float)
            _ml_mean_p = _ml_filled.groupby(_filtered[_pc]).transform("mean")
            _mkt_vals = _filtered[market].astype(float)
            _mkt_mean_p = _mkt_vals.groupby(_filtered[_pc]).transform("mean")
            _X_ml = _ml_filled / 0.5 - _ml_mean_p
            _Y_p = _mkt_vals / _mkt_mean_p.replace(0, np.nan) - 1
            _n_p = _filtered.groupby(_pc).size()
            _SXY = (_X_ml * _Y_p).groupby(_filtered[_pc]).sum()
            _SX = _X_ml.groupby(_filtered[_pc]).sum()
            _SY = _Y_p.groupby(_filtered[_pc]).sum()
            _SX2 = (_X_ml**2).groupby(_filtered[_pc]).sum()
            _denom = (_n_p * _SX2 - _SX**2).replace(0, np.nan)
            self.playerProfile["moneyline gain"] = (_n_p * _SXY - _SX * _SY) / _denom

            _tot_filled = _filtered["totals"].fillna(self.default_total).astype(float)
            _tot_mean_p = _tot_filled.groupby(_filtered[_pc]).transform("mean")
            _X_tot = _tot_filled / self.default_total - _tot_mean_p
            _SXY_t = (_X_tot * _Y_p).groupby(_filtered[_pc]).sum()
            _SX_t = _X_tot.groupby(_filtered[_pc]).sum()
            _SX2_t = (_X_tot**2).groupby(_filtered[_pc]).sum()
            _denom_t = (_n_p * _SX2_t - _SX_t**2).replace(0, np.nan)
            self.playerProfile["totals gain"] = (_n_p * _SXY_t - _SX_t * _SY) / _denom_t

            _opp_col = self.log_strings["opponent"]
            _dg = defenseGames.reset_index()
            _def_ml = _dg["moneyline"].fillna(0.5).astype(float)
            _def_ml_mean = _def_ml.groupby(_dg[_opp_col]).transform("mean")
            _def_mkt = _dg[market].astype(float)
            _def_mkt_mean = _def_mkt.groupby(_dg[_opp_col]).transform("mean")
            _X_def_ml = _def_ml / 0.5 - _def_ml_mean
            _Y_def = _def_mkt / _def_mkt_mean.replace(0, np.nan) - 1
            _n_def = _dg.groupby(_opp_col).size()
            _SXY_def = (_X_def_ml * _Y_def).groupby(_dg[_opp_col]).sum()
            _SX_def = _X_def_ml.groupby(_dg[_opp_col]).sum()
            _SY_def = _Y_def.groupby(_dg[_opp_col]).sum()
            _SX2_def = (_X_def_ml**2).groupby(_dg[_opp_col]).sum()
            _denom_def = (_n_def * _SX2_def - _SX_def**2).replace(0, np.nan)
            self.defenseProfile["moneyline gain"] = (
                _n_def * _SXY_def - _SX_def * _SY_def
            ) / _denom_def

            _def_tot = _dg["totals"].fillna(self.default_total).astype(float)
            _def_tot_mean = _def_tot.groupby(_dg[_opp_col]).transform("mean")
            _X_def_tot = _def_tot / self.default_total - _def_tot_mean
            _SXY_dt = (_X_def_tot * _Y_def).groupby(_dg[_opp_col]).sum()
            _SX_dt = _X_def_tot.groupby(_dg[_opp_col]).sum()
            _SX2_dt = (_X_def_tot**2).groupby(_dg[_opp_col]).sum()
            _denom_dt = (_n_def * _SX2_dt - _SX_dt**2).replace(0, np.nan)
            self.defenseProfile["totals gain"] = (_n_def * _SXY_dt - _SX_dt * _SY_def) / _denom_dt

        self._apply_comp_features(date, market, _all_mean, _all_trend)

        self.defenseProfile.fillna(0.0, inplace=True)
        self.teamProfile.fillna(0.0, inplace=True)
        self.playerProfile.fillna(0.0, inplace=True)

    def _season_roster_rows(self, season):
        """The rows of a stored season's roster; none for a season the store does not hold."""
        if self.league == "NHL":
            return list(self.players.get(season, {}).values())
        # NBA keys a season "2025-26", WNBA by its year.
        key = f"{season}-{season - 1999}" if self.league == "NBA" else season
        return [
            {self.log_strings["player"]: name, self.log_strings["team"]: team} | attrs
            for team, roster in self.players.get(key, {}).items()
            for name, attrs in roster.items()
        ]

    def _roster_player_df(self, season):
        if self.league in ("NBA", "WNBA", "NHL"):
            # A season's roster can lack a player until that player's first game in it. Last
            # season's row then stands in, so the game is priced from the model and not by the
            # book alone; a player who changed teams reads on the old team for it.
            player_col = self.log_strings["player"]
            rows = self._season_roster_rows(season)
            held = {row[player_col] for row in rows}
            stand_ins = [
                row for row in self._season_roster_rows(season - 1) if row[player_col] not in held
            ]
            player_df = pd.DataFrame(rows + stand_ins)
        elif self.league == "NFL":
            player_df = self.players.reset_index().rename(columns={"name": "player display name"})
        else:
            player_df = self.players
        return player_df

    def _merge_season_roster(self, season_key, fresh):
        """Fold a freshly fetched roster into the season's stored one, entry by entry.

        An entry is a team's players in the NBA and the WNBA and one player's row in the
        NHL. One the season does not hold yet is added whole: a season's first update can
        hold only the teams that have played. One the pull lacks is kept, so a pull that
        comes back empty changes nothing.
        """
        stored = self.players.get(season_key, {})
        self.players[season_key] = {
            entry: stored.get(entry, {}) | fresh.get(entry, {}) for entry in stored | fresh
        }

    def upcoming_game(self, team: str, date: str | None) -> dict:
        """The schedule entry of ``team``'s game on ``date``, else of its next game.

        ``upcoming_games`` holds one game a team, so read alone it hands a later-dated
        offer the wrong game, or none when the team is off today. An offer can lack a date,
        and reads the next game.
        """
        return self.upcoming_games_by_date.get((team, date), self.upcoming_games.get(team, {}))

    def get_depth(self, offers, date=datetime.today().date()):
        players = list(offers.keys()) if isinstance(offers, dict) else [x["Player"] for x in offers]

        for player in players:
            if " + " in player.replace(" vs. ", " + "):
                split_players = player.replace(" vs. ", " + ").split(" + ")
                players.append(split_players[0])
                players.append(split_players[1])

        players = set(players)
        season = (
            date.year
            if ((date.month >= _SEASON_ROLLOVER_MONTH) or (self.league in ["WNBA", "MLB"]))
            else date.year - 1
        )

        player_df = self._roster_player_df(season)

        if date < datetime.today().date():
            old_player_df = self._gamelog_on(date).loc[
                lambda frame: frame[self.log_strings["player"]].isin(list(players)),
                [
                    self.log_strings["player"],
                    self.log_strings["team"],
                    self.log_strings["position"],
                ],
            ]
            # Left: the gamelog row proves the player took the field, so the roster only
            # contributes attributes. An inner merge dropped every player absent from the
            # roster on the day the matrix was built from every past gameday.
            player_df = old_player_df.merge(
                player_df, on=self.log_strings["player"], how="left", suffixes=[None, "_obs"]
            )
            player_df.drop(
                columns=[col for col in player_df.columns if "_obs" in col], inplace=True
            )

        player_df.index = player_df[self.log_strings["player"]]
        player_df.drop(columns=self.log_strings["player"], inplace=True)
        player_df = player_df.loc[sorted(set(player_df.index) & players)]
        player_df = player_df.loc[~player_df.index.duplicated()]

        self.profile_market(self.usage_stat, date=date)
        usage_col = self.usage_stat + " short"
        usage = pd.DataFrame(self.playerProfile[[usage_col, self.tiebreaker_stat]])
        player_df = player_df.join(usage, how="left").fillna(0).infer_objects(copy=False)
        # One column is ranked, not the frame: a roster's text attribute holds a filled-in 0
        # for a player with no roster row, and ranking it would compare text with a number.
        ranks = (
            player_df.sort_values(self.tiebreaker_stat, ascending=False)
            .groupby([self.log_strings["team"], self.log_strings["position"]])[usage_col]
            .rank(ascending=False, method="first")
            .astype(int)
        )

        self.playerProfile["depth"] = ranks.to_dict()
        self.playerProfile["position"] = player_df[self.log_strings["position"]].apply(
            lambda x: self.positions.index(x) + 1
        )
        self.playerProfile["team"] = player_df[self.log_strings["team"]]
        if self.log_strings.get("age", "") in player_df.columns:
            self.playerProfile["age"] = player_df[self.log_strings["age"]]

        self.playerProfile.fillna(0, inplace=True)

    @line_profiler.profile
    def get_stats(self, market, offers, date=datetime.today().date()):
        self.profile_market(market, date)
        self._ensure_comps(date=date)
        stats = pd.DataFrame(columns=_BASE_STAT_COLUMNS)

        players, teams, opponents = self._resolve_offer_entities(offers)
        playergames = self.short_gamelog.loc[
            self.short_gamelog[self.log_strings["player"]].isin(players)
        ]
        if playergames.empty:
            return stats

        stats = self._rolling_features(stats, playergames, market, date)
        stats, teams, opponents, pitchers = self._game_context(
            stats, offers, market, date, teams, opponents
        )
        self._h2h_features(stats, market, opponents, pitchers)
        stats, defstats = self._join_profiles(stats, teams, opponents, pitchers)
        # _join_profiles drops players off the depth chart, which can leave a
        # gameday with zero rows (e.g. a recent date whose players aren't on the
        # depth chart yet); the feature builders below index per-row and raise on
        # an empty frame, so return early -- the day contributes no training rows.
        if stats.empty:
            return stats
        self._expanding_features(stats, market, date, opponents)
        self._interaction_features(stats, defstats)
        self._comp_features(stats, defstats, market, opponents, date)
        stats = self._join_defense_and_parks(stats, defstats, teams)
        return stats.fillna(0).infer_objects(copy=False)

    def _resolve_offer_entities(self, offers):
        """Resolve an ``offers`` dict-or-list into deduped ``(players, teams, opponents)``.

        Combo legs (``"A + B"`` / ``"A vs. B"``) are split into their two component
        players, fanning out the ``"/"``-joined team/opponent strings; players with a
        blank team or opponent are dropped.
        """
        if isinstance(offers, dict):
            players = list(offers.keys())
            teams = {k: v["Team"] for k, v in offers.items()}
            opponents = {k: v["Opponent"] for k, v in offers.items()}
        else:
            # The row's date is the player's earliest, so his team and opponent are
            # that game's too.
            offers = earliest_last(offers)
            players = [x["Player"] for x in offers]
            teams = {x["Player"]: x["Team"] for x in offers}
            opponents = {x["Player"]: x["Opponent"] for x in offers}

        players = sorted(set(players))
        for player in players.copy():
            if " + " in player.replace(" vs. ", " + "):
                if player not in teams:
                    continue
                split_players = player.replace(" vs. ", " + ").split(" + ")
                players.remove(player)
                players.append(split_players[0])
                players.append(split_players[1])

                split_teams = teams.pop(player).split("/")
                if len(split_teams) == 1:
                    split_teams = split_teams * 2

                teams[split_players[0]] = split_teams[0]
                teams[split_players[1]] = split_teams[1]

                split_opponents = opponents.pop(player).split("/")
                if len(split_opponents) == 1:
                    split_opponents = split_opponents * 2

                opponents[split_players[0]] = split_opponents[0]
                opponents[split_players[1]] = split_opponents[1]
            elif teams[player] == "" or opponents[player] == "":
                players.remove(player)
                teams.pop(player)
                opponents.pop(player)
        return players, teams, opponents

    def _rolling_features(self, stats, playergames, market, date):
        """Populate the tail-window rolling stats (Avg/Mean/STD/ratios) for each player."""
        player_col = self.log_strings["player"]

        # Vectorized tail-based stats — avoids per-group .apply(lambda)
        pg_last10 = playergames.groupby(player_col).tail(10)
        pg_last5 = playergames.groupby(player_col).tail(5)
        pg_last3 = playergames.groupby(player_col).tail(3)
        pg_last1 = playergames.groupby(player_col).tail(1)

        stats["Avg1"] = pg_last1.groupby(player_col)[market].median()
        stats["Avg3"] = pg_last3.groupby(player_col)[market].median()
        stats["Avg5"] = pg_last5.groupby(player_col)[market].median()
        stats["Avg10"] = pg_last10.groupby(player_col)[market].median()
        stats["AvgYr"] = playergames.groupby(player_col)[market].median()
        stats["Mean10"] = pg_last10.groupby(player_col)[market].mean()
        stats["MeanYr"] = playergames.groupby(player_col)[market].mean()
        nonzero_games = playergames.loc[playergames[market] > 0]
        stats["MeanYr_nonzero"] = nonzero_games.groupby(player_col)[market].mean()
        stats["MeanYr_nonzero"] = stats["MeanYr_nonzero"].fillna(stats["MeanYr"].clip(lower=0.5))
        stats["STD10"] = pg_last10.groupby(player_col)[market].std()
        stats["STDYr"] = playergames.groupby(player_col)[market].std()
        last_date = pd.to_datetime(playergames.groupby(player_col)[self.log_strings["date"]].last())
        stats["DaysOff"] = (pd.Timestamp(date) - last_date).dt.days
        opener = _opening_day(date, self.season_start, self.gamelog[self.log_strings["date"]])
        stats["DaysIntoSeason"] = (date - opener).days
        stats["GamesPlayed"] = playergames.groupby(player_col)[market].count()
        zero_counts = playergames.loc[playergames[market] == 0].groupby(player_col).size()
        stats["ZeroYr"] = zero_counts.reindex(stats.index, fill_value=0) / stats["GamesPlayed"]

        meanyr_safe = stats["MeanYr"].clip(lower=0.5)
        stats["Avg5_Ratio"] = stats["Avg5"] / meanyr_safe
        stats["Avg10_Ratio"] = stats["Avg10"] / meanyr_safe
        stats["Mean10_Ratio"] = stats["Mean10"] / meanyr_safe
        stats["STD_Ratio"] = stats["STDYr"] / meanyr_safe

        return stats.loc[~stats.index.duplicated()]

    def _game_context(self, stats, offers, market, date, teams, opponents):
        """Attach the game-script context and resolve the game-day matchup.

        Sets Home / Moneyline / Total (own team) plus OppTotal (opponent implied
        total) and the derived Spread / GameTotal / Blowout. Historical (``date``
        in the past) reads the realized ``gamelog`` row and rebinds ``teams`` /
        ``opponents`` (and MLB ``pitchers``) from it, taking OppTotal from the same
        frame; upcoming reads the schedule entry of each player's earliest offered
        game (:meth:`upcoming_game`) plus the archived moneyline/total and an extra
        ``get_total`` for the opponent. Returns the (possibly rebound)
        ``(stats, teams, opponents, pitchers)``; ``pitchers`` is ``None`` for
        non-MLB leagues.
        """
        pitchers = None
        games = {}
        if date < datetime.today().date():
            todays_games = self._gamelog_on(date)
            todays_games.index = todays_games[self.log_strings["player"]]
            todays_games = todays_games.loc[~todays_games.index.duplicated()]
            # Offers come from these same rows, so a KeyError is a name or date mismatch.
            # Index alignment turned one into a NaN Home, and the matrix build dropped the day.
            played = todays_games.loc[stats.index]
            stats["Home"] = played[self.log_strings["home"]]
            stats["Moneyline"] = played["moneyline"]
            stats["Total"] = played["totals"]

            teams = todays_games[self.log_strings["team"]].to_dict()
            opponents = todays_games[self.log_strings["opponent"]].to_dict()
            game_ids = todays_games[self.log_strings["game"]].astype(str)
            team_total = todays_games.groupby(self.log_strings["team"])["totals"].first()
            stats["OppTotal"] = pd.Series(opponents).map(team_total)
            if self.league == "MLB":
                pitchers = todays_games["opponent pitcher"].to_dict()
        else:
            dates = earliest_game_dates(offers)
            games = {x: self.upcoming_game(teams[x], dates[x]) for x in stats.index}
            game_ids = {x: games[x].get("Game ID") for x in stats.index}
            if self.league == "MLB":
                pitchers = {x: games[x].get("Opponent Pitcher") for x in stats.index}

            # Explicit False (not the blanket fillna(0) below) keeps a missing
            # upcoming_games entry from writing an int into this otherwise-bool
            # column -- pyarrow rejects a mixed bool/int object column at parquet write.
            stats["Home"] = [games[x].get("Home", False) for x in stats.index]
            stats["Moneyline"] = [
                self._upcoming_team_line(archive.get_moneyline, dates[x], teams[x])
                for x in stats.index
            ]
            stats["Total"] = [
                self._upcoming_team_line(archive.get_total, dates[x], teams[x]) for x in stats.index
            ]
            stats["OppTotal"] = [
                self._upcoming_team_line(archive.get_total, dates[x], opponents[x])
                for x in stats.index
            ]
        stats["Spread"] = stats["Total"] - stats["OppTotal"]
        stats["GameTotal"] = stats["Total"] + stats["OppTotal"]
        stats["Blowout"] = (stats["Spread"].abs() > _BLOWOUT_SPREAD_THRESHOLD[self.league]).astype(
            int
        )
        self._schedule_context(stats, date, games)
        self._playoff_flag(stats, date, games)
        self._series_context(stats, date, teams, opponents, games)
        self._availability_context(stats, date, teams, opponents)
        self._weather_context(stats, date, game_ids)
        return stats, teams, opponents, pitchers

    def _upcoming_team_line(self, read: Callable, game_date: str, team: str) -> float:
        """``read``'s archived line for ``team``'s game on ``game_date``, queried once a run."""
        key = (read.__name__, game_date, team)
        if key not in self._upcoming_team_lines:
            self._upcoming_team_lines[key] = read(self.league, game_date, team)
        return self._upcoming_team_lines[key]

    def _h2h_features(self, stats, market, opponents, pitchers):
        """Attach head-to-head Avg/Mean/Played against this opponent (MLB: vs the pitcher)."""
        if self.league == "MLB" and not is_mlb_pitcher_market(market):
            h2hgames = self.short_gamelog.loc[
                self.short_gamelog["opponent pitcher"]
                == self.short_gamelog[self.log_strings["player"]].map(pitchers)
            ].groupby(self.log_strings["player"])
        else:
            h2hgames = self.short_gamelog.loc[
                self.short_gamelog[self.log_strings["opponent"]]
                == self.short_gamelog[self.log_strings["player"]].map(opponents)
            ].groupby(self.log_strings["player"])
        stats["AvgH2H"] = h2hgames[market].median()
        stats["MeanH2H"] = h2hgames[market].mean()
        stats["H2HPlayed"] = h2hgames[market].count()

    def _schedule_context(self, stats, date, games):
        """Hook: attach league-specific schedule-context columns. No-op on base.

        NFL overrides this to emit the Weekday feature (game date day-of-week) from
        the gamelog (historical) or ``games``, each player's own schedule entry
        (upcoming). Called at the end of :meth:`_game_context` so it shares the same
        date branch.
        """

    def _availability_context(self, stats, date, teams, opponents):
        """Hook: attach who sits out each row's game. No-op on base.

        StatsNBA overrides this with the absence columns of
        :mod:`sportstradamus.stats.availability`. Called at the end of :meth:`_game_context`
        so it shares the same date branch and the rebound ``teams`` / ``opponents``.
        """

    # Cached for the process: the stored history stays put through a meditate run, and a
    # prophecize run writes its capture before it scores.
    @cached_property
    def _weather_history(self) -> pd.DataFrame:
        return weather_features.history_weather(self.league)

    @cached_property
    def _weather_forecast(self) -> pd.DataFrame:
        return weather_features.forecast_weather(self.league)

    def _weather_context(self, stats, date, game_ids):
        """Attach the forecast around each row's game, NFL and MLB only (the rest play indoors).

        ``game_ids`` maps each row's player to his game's id as text. Training reads the stored
        forecast history, serving the newest capture
        (:mod:`sportstradamus.stats.weather_features`); a game neither holds gets NaN.
        """
        if self.league not in WEATHER_LEAGUES:
            return
        table = self._weather_history if date < datetime.today().date() else self._weather_forecast
        stats[list(table.columns)] = table.reindex(stats.index.map(game_ids)).to_numpy()

    def _playoff_flag(self, stats, date, games):
        """Flag postseason games via the native game-ID season-type code.

        Handles the three leagues whose game ID encodes the season type
        (:data:`_PLAYOFF_GAMEID_CODE`); NFL and MLB override with their own signal.
        Historical reads the realized gamelog row's game ID per player. The upcoming
        schedule carries no game ID, so the serve branch infers the phase from the
        season's latest completed game -- a games-based read, not a calendar window,
        so it needs no per-league regular-season length (which drifts year to year).
        """
        start, stop, codes = _PLAYOFF_GAMEID_CODE[self.league]
        game_col = self.log_strings["game"]
        gl_dates = self._gamelog_dates()
        if date < datetime.today().date():
            todays = (
                self.gamelog.loc[gl_dates == pd.Timestamp(date)]
                .drop_duplicates(self.log_strings["player"])
                .set_index(self.log_strings["player"])
            )
            game_codes = todays[game_col].astype(str).str.slice(start, stop).reindex(stats.index)
            stats["Playoff"] = game_codes.isin(codes).astype(int)
        else:
            latest_code = str(self.gamelog.loc[gl_dates.idxmax(), game_col])[start:stop]
            stats["Playoff"] = int(latest_code in codes)

    def _series_context(self, stats, date, teams, opponents, games):
        """Attach playoff-series contention: within-series W-L record plus the
        FacingElimination / CanClinch flags (model track series-context feature).
        ``games`` is each player's own schedule entry, empty on a played date.

        Tallies the record from prior playoff teamlog games against this opponent
        (:meth:`_tally_series_record`), then derives the flags from a per-league
        wins-to-clinch (:meth:`_series_games_to_win`: best-of-7 here, round-dependent
        for WNBA/MLB). Regular-season games carry no series, so the whole block
        short-circuits to zero when nobody on the slate is in the postseason. NFL
        (single-elimination, no multi-game series) overrides this entirely.
        """
        if not stats["Playoff"].any():
            stats[list(_SERIES_FEATURE_COLS)] = 0
            return
        playoff_teamlog = self._playoff_teamlog()
        wins, losses = self._tally_series_record(
            playoff_teamlog, stats.index, date, teams, opponents
        )
        matchups = {(teams.get(p), opponents.get(p)): games.get(p, {}) for p in stats.index}
        games_to_win = {
            m: self._series_games_to_win(playoff_teamlog, m[0], m[1], date, game)
            for m, game in matchups.items()
        }
        gtw = pd.Series(
            {p: games_to_win[(teams.get(p), opponents.get(p))] for p in stats.index}, dtype=float
        )
        in_playoffs = stats["Playoff"] == 1
        stats["SeriesWins"] = wins
        stats["SeriesLosses"] = losses
        stats["FacingElimination"] = ((losses == gtw - 1) & in_playoffs).astype(int)
        stats["CanClinch"] = ((wins == gtw - 1) & in_playoffs).astype(int)

    def _tally_series_record(self, playoff_teamlog, index, date, teams, opponents):
        """Per-player (wins, losses) in the current playoff series, from the teamlog.

        Counts this team's prior wins/losses against the matchup opponent within
        :data:`_SERIES_LOOKBACK_DAYS` (the same-postseason series window). Shared by
        the game-ID leagues and MLB; they differ only in how ``playoff_teamlog`` is
        scoped (:meth:`_playoff_teamlog`).
        """
        team_col, opp_col, date_col = (
            self.log_strings["team"],
            self.log_strings["opponent"],
            self.log_strings["date"],
        )
        tl_dates = pd.to_datetime(playoff_teamlog[date_col]).dt.date
        window = playoff_teamlog.loc[
            (tl_dates < date) & (tl_dates >= date - timedelta(days=_SERIES_LOOKBACK_DAYS))
        ]
        wins = window.loc[window["WL"] == "W"].groupby([team_col, opp_col]).size()
        losses = window.loc[window["WL"] == "L"].groupby([team_col, opp_col]).size()
        series_wins = pd.Series(
            {p: int(wins.get((teams.get(p), opponents.get(p)), 0)) for p in index}, dtype=int
        )
        series_losses = pd.Series(
            {p: int(losses.get((teams.get(p), opponents.get(p)), 0)) for p in index}, dtype=int
        )
        return series_wins, series_losses

    def _playoff_teamlog(self):
        """Teamlog rows that are playoff games, for the game-ID leagues. MLB overrides
        (its game ID carries no code) to scope by the stamped ``game type``.
        """
        start, stop, codes = _PLAYOFF_GAMEID_CODE[self.league]
        game_codes = self.teamlog[self.log_strings["game"]].astype(str).str.slice(start, stop)
        return self.teamlog.loc[game_codes.isin(codes)]

    def _series_games_to_win(self, playoff_teamlog, team, opp, date, game):
        """Wins needed to clinch the series. Best-of-7 for NBA/NHL; WNBA and MLB
        override for their round-dependent formats. ``game`` is the matchup's schedule
        entry, empty on a played date.
        """
        return _SERIES_DEFAULT_GAMES_TO_WIN

    def _expanding_features(self, stats, market, date, opponents):
        """Career expanding-mean player features (M-1), leakage-safe.

        Reads the FULL gamelog (strict ``< date``) per requested player -- distinct
        from the 1-year-window ``MeanYr`` in :meth:`_rolling_features`. Emits the
        career mean, its head-to-head-vs-opponent variant, and an Empirical-Bayes
        shrinkage of the career mean toward the per-position baseline where the
        career window is sparse (the small-n NFL case the build pre-registers).
        """
        player_col = self.log_strings["player"]
        opp_col = self.log_strings["opponent"]
        gld = self._gamelog_dates()
        career = self.gamelog.loc[gld < pd.Timestamp(date), [player_col, opp_col, market]].copy()
        career[player_col] = career[player_col].apply(remove_accents)
        career = career.loc[career[player_col].isin(stats.index)]

        career_grp = career.groupby(player_col)[market]
        stats["MeanYr_expanding_shifted"] = career_grp.mean().reindex(stats.index)
        n_career = career_grp.count().reindex(stats.index).fillna(0)
        stats["MeanYr_expanding_n"] = n_career

        h2h = career.loc[career[opp_col] == career[player_col].map(opponents)]
        h2h_grp = h2h.groupby(player_col)[market]
        stats["MeanYr_expanding_vsopp"] = h2h_grp.mean().reindex(stats.index)
        stats["MeanYr_expanding_vsopp_n"] = h2h_grp.count().reindex(stats.index).fillna(0)

        expanding = stats["MeanYr_expanding_shifted"]
        pos_baseline = expanding.groupby(stats["Player position"]).transform("mean")
        pos_baseline = pos_baseline.fillna(expanding.mean())
        k = _EXPANDING_EB_PRIOR_K_BY_LEAGUE.get(self.league, _EXPANDING_EB_PRIOR_K)
        shrink = n_career / (n_career + k)
        stats["MeanYr_expanding_eb"] = (
            shrink * expanding.fillna(pos_baseline) + (1.0 - shrink) * pos_baseline
        )

    def _interaction_features(self, stats, defstats):
        """Opponent-defense × player interaction columns (M-1, non-MLB).

        Products of leakage-safe profile columns: the player's career level scaled
        by the opponent's overall defense ratio, and the player's standardized level
        scaled by the opponent's defense strength vs the player's own position. MLB
        is excluded -- its ``defstats`` carries a pitcher overlay, not the team-defense
        ``avg`` / per-position strength these products assume.
        """
        if self.league == "MLB":
            return
        stats["PlayerExp_x_DefAvg"] = stats["MeanYr_expanding_eb"] * defstats["avg"]
        stats["PlayerZ_x_DefPos"] = stats["Player z"] * defstats["position"]

    def _join_profiles(self, stats, teams, opponents, pitchers):
        """Join player / team / defense profiles; return ``(stats, defstats)``.

        Non-MLB drops players off the depth chart and projects the per-position
        defense column; MLB overlays the opposing pitcher's profile onto defense.
        """
        stats = stats.join(self.playerProfile.add_prefix("Player "))
        if self.league != "MLB":
            stats = stats.loc[stats["Player depth"] > 0]

        teamstats = _profile_rows_for_teams(self.teamProfile, stats.index.map(teams)).add_prefix(
            "Team "
        )
        teamstats.index = stats.index
        stats = stats.join(teamstats)
        defstats = _profile_rows_for_teams(self.defenseProfile, stats.index.map(opponents)).astype(
            float
        )
        if self.league == "MLB":
            defstats.loc[
                [x in self.pitcherProfile.index for x in stats.index.map(pitchers)],
                self.pitcherProfile.columns,
            ] = self.pitcherProfile.loc[
                [x for x in stats.index.map(pitchers) if x in self.pitcherProfile.index]
            ].values
        else:
            # The depth filter above can leave zero rows; guard the per-row
            # position diag (the drop still runs so the empty frame keeps the
            # same schema as populated gamedays).
            if len(stats):
                defstats["position"] = np.diag(defstats.iloc[:, stats["Player position"] + 5])
            defstats.drop(columns=self.positions, inplace=True)

        defstats.index = stats.index
        return stats, defstats

    def _comp_features(self, stats, defstats, market, opponents, date):
        """Attach the matchup-conditional comp signal to ``stats`` / ``defstats``.

        The residual signal writes to ``stats["Player comps z"]`` (was the misnamed
        ``defstats["comps"]`` under the ``Defense `` prefix). The count + uniqueness
        signals stay on the defstats side under their legacy names (``Defense comp n``,
        ``Defense comp distance``) so cached training matrices and the SHAP-rebuild
        filter survive without a regeneration pass.
        """
        stats["Player comps z"] = 0.0
        if self.league == "MLB":
            self._mlb_comp_features(stats, defstats, market, opponents)
        else:
            self._nonmlb_comp_features(stats, defstats, market, opponents, date)

    def _mlb_comp_features(self, stats, defstats, market, opponents):
        """MLB per-player comp-z: z-score each comp's outcome vs this opponent."""
        player_col = self.log_strings["player"]
        opp_col = self.log_strings["opponent"]
        is_pitch_market = is_mlb_pitcher_market(market)
        for player in stats.index:
            compGames = self._mlb_comp_games(player, market, is_pitch_market, stats)
            if compGames is None:
                continue
            scores = _zscore_within_player(compGames, player_col, market)
            compGames[market] = scores
            opp_comp_games = compGames.loc[compGames[opp_col] == opponents[player], market]
            stats.loc[player, "Player comps z"] = opp_comp_games.mean()
            defstats.loc[player, "comp n"] = opp_comp_games.count()

    @staticmethod
    def _mlb_comp_ids(pool: dict, pid) -> list:
        """Comp id list for ``pid`` from a discretized ``{"comps": [...]}`` comp pool.

        Falls back to ``[pid]`` (self-comp) when the pool has no entry, matching the
        legacy bare-list ``pool.get(pid, [pid])`` behavior now that MLB affinity pools
        carry the ``{"comps": ..., "distances": ...}`` shape shared with the other
        leagues' KNN comps.
        """
        return pool.get(pid, {"comps": [pid]})["comps"]

    def _mlb_comp_games(self, player, market, is_pitch_market, stats):
        """Comp games backing one MLB player's comp-z, or ``None`` to skip the player.

        For hitter markets also writes ``stats["Pitcher comps"]`` (the player's mean
        vs their comparable opposing pitchers) before returning.
        """
        player_col = self.log_strings["player"]
        playerGames = self.short_gamelog.loc[self.short_gamelog[player_col] == player]
        if playerGames.empty:
            return None
        pid = playerGames["playerId"].mode()[0]
        if is_pitch_market:
            comps = self._mlb_comp_ids(self.comps["pitchers"], pid)
            compGames = self.short_gamelog.loc[
                self.short_gamelog["playerId"].isin(comps) & self.short_gamelog["starting pitcher"]
            ].copy()
            return None if compGames.empty else compGames

        comps = self._mlb_comp_ids(self.comps["hitters"], pid)
        compGames = self.short_gamelog.loc[
            self.short_gamelog["playerId"].isin(comps) & self.short_gamelog["starting batter"]
        ].copy()
        if compGames.empty:
            return None

        pitch_id = self.short_gamelog.loc[
            self.short_gamelog[player_col] == player, "opponent pitcher id"
        ]
        if pitch_id.empty:
            return None

        pitch_id = pitch_id.mode()[0]
        pitchComps = self._mlb_comp_ids(self.comps["pitchers"], pitch_id)
        pitchGames = playerGames.loc[playerGames["opponent pitcher id"].isin(pitchComps)]
        if pitchGames.empty or pitchGames[market].mean() == 0:
            stats.loc[player, "Pitcher comps"] = 0
        else:
            stats.loc[player, "Pitcher comps"] = (
                playerGames[market].mean() / pitchGames[market].mean()
            )
        return compGames

    def _nonmlb_comp_features(self, stats, defstats, market, opponents, date):
        """Non-MLB matchup-conditional comp lookup (vectorized).

        The static ``(player, comp, position, dist, weight)`` table is built once per
        comp-pool swap by :meth:`_comp_pairs`; here we attach the per-call opponent
        and merge against the per-day z-scored gamelog to get each comp's outcome vs
        this opponent, z-scored against the comp's own baseline and distance-weighted.
        QW-5 adds a recency-weighted raw-scale mean and a recency-weighted z sibling.
        """
        opp_col = self.log_strings["opponent"]
        player_col = self.log_strings["player"]
        date_col = self.log_strings["date"]
        gl_z = self.short_gamelog[[player_col, opp_col, market, date_col]].copy()
        gl_z["_mkt_zscore"] = _zscore_within_player(gl_z, player_col, market)
        _days_ago = (pd.Timestamp(date) - pd.to_datetime(gl_z[date_col])).dt.days
        gl_z["_recency_w"] = np.exp(-_days_ago / _COMP_RECENCY_HALFLIFE_DAYS)

        pairs = self._comp_pairs()
        if pairs.empty:
            return
        pos_idx = stats["Player position"].astype(int) - 1
        valid = (pos_idx >= 0) & (pos_idx < len(self.positions))
        if not valid.any():
            return

        expected_pos = pd.Series(
            np.asarray(self.positions)[pos_idx[valid].to_numpy()],
            index=stats.index[valid],
            name="expected_pos",
        )
        # Keep only pairs whose position matches the stats-side position assignment.
        # Preserves the original lookup semantics (``self.comps[stats_position].get(
        # player, ...)``) for players whose ``Player position`` disagrees with the
        # comp-pool assignment.
        cp_df = pairs.merge(
            expected_pos.rename_axis("target_player").reset_index(),
            left_on="player",
            right_on="target_player",
            how="inner",
        )
        cp_df = cp_df[cp_df["position"] == cp_df["expected_pos"]]
        if cp_df.empty:
            return

        cp_df["opp"] = cp_df["player"].map(opponents)
        # Mean distance to comps (player-side uniqueness signal -- not matchup-
        # dependent). Carried on defstats only because cached training matrices know
        # it under the ``Defense `` prefix.
        defstats["comp distance"] = cp_df.groupby("player")["dist"].mean().reindex(defstats.index)
        merged = cp_df.merge(
            gl_z[[player_col, opp_col, market, "_mkt_zscore", "_recency_w"]],
            left_on=["comp", "opp"],
            right_on=[player_col, opp_col],
            how="inner",
            suffixes=("", "_gl"),
        )
        merged["weighted_z"] = merged["_mkt_zscore"] * merged["weight"]
        comp_wsum = merged.groupby("player")["weighted_z"].sum()
        comp_wcount = merged.groupby("player")["weight"].sum()
        stats["Player comps z"] = (comp_wsum / comp_wcount).reindex(stats.index).fillna(0.0)
        # Count of (comp, opponent) game observations backing each ``Player comps z``
        # estimate. Stays on defstats for cached-matrix compatibility.
        defstats["comp n"] = merged.groupby("player").size().reindex(defstats.index)

        # Emitted alongside ``Player comps z`` (which stays distance-only) so
        # the A/B picks the winner rather than silently regressing the shipped feature.
        merged["_rw"] = merged["weight"] * merged["_recency_w"]
        _rw_sum = merged.groupby("player")["_rw"].sum()
        merged["_weighted_raw"] = merged[market] * merged["_rw"]
        stats["Player comps raw"] = (
            (merged.groupby("player")["_weighted_raw"].sum() / _rw_sum)
            .reindex(stats.index)
            .fillna(0.0)
        )
        merged["_weighted_z_recent"] = merged["_mkt_zscore"] * merged["_rw"]
        stats["Player comps z recent"] = (
            (merged.groupby("player")["_weighted_z_recent"].sum() / _rw_sum)
            .reindex(stats.index)
            .fillna(0.0)
        )

    def _join_defense_and_parks(self, stats, defstats, teams):
        """Join the defense profile and, for MLB, the per-team park factors."""
        stats = stats.join(defstats.add_prefix("Defense "))

        if self.league == "MLB":
            stats = stats.join(
                pd.DataFrame(
                    {
                        x: {
                            f"PF {k}": v for k, v in self.park_factors.get(teams.get(x), ()).items()
                        }
                        for x in stats.index
                    }
                ).T
            )
            stats["Player depth"] = stats["Player position"]

        return stats

    def load_volume_model_params(self, offers, market, date, position_filter=None) -> bool:
        """Join a volume model's decoded projection into playerProfile.

        Shared head of ``StatsNBA`` / ``StatsMLB`` / ``StatsNHL`` / ``StatsNFL``
        ``get_volume_stats``: flattens ``offers``, profiles the market, loads the
        cached ``models/{league}_{market}.mdl`` pickle, predicts the per-player
        distribution parameters, and writes ``proj {market} mean`` /
        ``proj {market} std`` into ``self.playerProfile``. Returns ``True`` on
        success, ``False`` when the gamelog is empty or the pickle is absent so
        callers with post-join work (NBA/NHL/NFL budget scaling) can abort.

        Seeding and decode both run through the artifact's own
        ``normalized`` / ``target_normalization`` / ``offset_meta`` metadata, so a
        volume projection lands on the stat scale by the same route
        ``model.model_prob`` takes for a market model. The family algebra
        stays in ``decode_model_params`` — this path is family-agnostic, which the
        DPO ``carries`` model requires.

        Args:
            offers: Sportsbook offers dict or list passed through from the caller.
            market: The volume stat market name (e.g. ``"carries"``).
            date: Game date used for profiling and stats lookup.
            position_filter: When not ``None``, restrict predicted rows to players
                whose ``"Player position"`` value is in this collection before the
                join. NFL passes a per-market list of depth-chart position numbers
                (``1`` = QB, ``2`` = WR, ``3`` = RB, ``4`` = TE). The other leagues
                pass ``None`` and skip the filter.
        """
        flat_offers = flatten_offers(offers, market)

        self.profile_market(market, date)
        self.get_depth(flat_offers, date)
        playerStats = self.get_stats(market, flat_offers, date)

        if playerStats.empty:
            logger.warning(f"Gamelog missing - {date}")
            return False

        filedict = self._load_volume_model(market)
        if filedict is None:
            return False

        expected_columns = filedict["expected_columns"]
        if getattr(self, "snapshot_only_rebuild", False):
            # A cold downstream rebuild can legitimately predate the first
            # external feature snapshot. The upstream volume matrix represents
            # every absent feature as zero when its per-slate records are
            # consolidated, so reproduce that training-time representation at
            # dependency inference instead of failing on the absent columns.
            playerStats = playerStats.reindex(columns=expected_columns, fill_value=0)
        else:
            # Keep serving strict: an unexpected live schema gap must not be
            # silently converted into a historical-snapshot fallback.
            playerStats = playerStats[expected_columns]
        dist = filedict["distribution"]
        target_normalization = filedict.get("target_normalization", "ratio_meanyr")

        categories = ["Home", "Player position"]
        if "Player position" not in playerStats.columns:
            categories.remove("Player position")
        for c in categories:
            playerStats[c] = playerStats[c].astype("category")

        # training/__init__ imports training.cli, which imports this package, so the
        # decode registry can only be reached once sportstradamus.stats is loaded.
        from sportstradamus.training.baselines import decode_model_params, serve_offset_mode

        set_model_start_values(
            filedict["model"],
            dist,
            playerStats,
            normalized=filedict.get("normalized", False),
            offset_mode=serve_offset_mode(dist, target_normalization),
            sn_param=filedict.get("sn_param", "direct"),
        )

        prob_params = filedict["model"].predict(playerStats, pred_type="parameters")
        prob_params.index = playerStats.index

        prob_params.sort_index(inplace=True)
        playerStats.sort_index(inplace=True)
        if position_filter is not None:
            # The normalization decode reads its denominator out of playerStats, so
            # the two frames have to be filtered together, not just prob_params.
            playerStats = playerStats.loc[playerStats["Player position"].isin(position_filter)]
            prob_params = prob_params.loc[playerStats.index]

        decoded = decode_model_params(
            prob_params,
            dist,
            playerStats,
            hist_gate=filedict.get("hist_gate", 0.0),
            offset_meta=filedict.get("offset_meta"),
            target_normalization=target_normalization,
            mean_anchor=filedict.get("mean_anchor"),
        )
        self.playerProfile = self.playerProfile.join(
            pd.DataFrame(
                {
                    f"proj {market} mean": decoded.ev,
                    f"proj {market} std": predictive_std(dist, decoded),
                },
                index=prob_params.index,
            ),
            lsuffix="_obs",
        )
        self.playerProfile.drop(
            columns=[col for col in self.playerProfile.columns if "_obs" in col], inplace=True
        )
        return True

    def _load_volume_model(self, market: str) -> dict | None:
        """Return the cached volume pickle for ``market``, or ``None`` when absent.

        Resolves through ``model_dependency_root`` when a training rebuild pinned
        one — recording the artifact's digest in ``model_dependency_inventory`` —
        and falls back to the packaged ``data/models`` pickle at serve time.
        """
        filename = "_".join([self.league, market]).replace(" ", "-")
        if self._volume_model_cache is None:
            self._volume_model_cache = {}
        if filename in self._volume_model_cache:
            return self._volume_model_cache[filename]

        dependency_root = getattr(self, "model_dependency_root", None)
        if dependency_root is not None:
            dependency = load_model_dependency(
                dependency_root,
                self.league,
                market,
                namespace=getattr(self, "model_dependency_namespace", DEPENDENCY_NAMESPACE),
            )
            self._volume_model_cache[filename] = dependency.payload
            self.model_dependency_inventory[market] = dependency.sha256
            return dependency.payload

        filepath = pkg_resources.files(data) / f"models/{filename}.mdl"
        if not os.path.isfile(filepath):
            logger.warning(f"{filename} missing")
            return None
        with open(filepath, "rb") as infile:
            self._volume_model_cache[filename] = pickle.load(infile)
        return self._volume_model_cache[filename]

    def _training_dependency_markets(self, target_market: str) -> tuple[str, ...]:
        """Return volume artifacts required to build ``target_market``."""
        if target_market in self.volume_stats:
            return ()
        return tuple(self.volume_stats)

    def preflight_training_dependencies(self, target_market: str) -> None:
        """Validate every volume artifact before a full rebuild enters its date loop."""
        if self.model_dependency_root is None:
            return
        failures = []
        for market in self._training_dependency_markets(target_market):
            try:
                dependency = load_model_dependency(
                    self.model_dependency_root,
                    self.league,
                    market,
                    namespace=getattr(
                        self,
                        "model_dependency_namespace",
                        DEPENDENCY_NAMESPACE,
                    ),
                )
                self.model_dependency_inventory[market] = dependency.sha256
            except (FileNotFoundError, ValueError) as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError("matrix dependency preflight failed:\n- " + "\n- ".join(failures))

    def get_volume_stats(self, offers, date=datetime.today().date()):
        return

    def get_stat_columns(self, market):
        """Return the candidate feature columns for ``market``.

        A cell with a ``Selected`` list in ``feature_filter.json`` trains on that list: a
        held-out pruning that passed the pipeline's own chain (docs/gbdt_feature_engineering.md).
        Every other cell gets the full unfiltered candidate set (Common + league Common + all
        playerProfile, teamProfile, and defenseProfile columns), per the 2026-05-27 no-filter
        rewire (researcher Option C; Akhiat & Touchanti 2024 arXiv:2411.05937 — tree ensembles
        statistically tie FS-filtered vs no-FS across 960 XGBoost experiments).
        """
        league_filter = feature_filter.get(self.league, {})
        self.base_profile()
        cols = (
            feature_filter.get("Common", [])
            + league_filter.get("Common", [])
            + list(self.playerProfile.add_prefix("Player ").columns)
            + list(self.teamProfile.add_prefix("Team ").columns)
            + list(self.defenseProfile.add_prefix("Defense ").columns)
        )
        if "Player team" in cols:
            cols.remove("Player team")
        for pos in self.positions:
            cols.remove(f"Defense {pos}")
        if self.league == "MLB":
            cols.extend(
                ["PF R", "PF OBP", "PF H", "PF 1B", "PF 2B", "PF 3B", "PF HR", "PF BB", "PF K"]
            )

        selected = league_filter.get("Selected", {}).get(market)
        return sorted(selected if selected is not None else set(cols))

    def _market_position_filter(self, gamelog: pd.DataFrame, market: str) -> pd.DataFrame:
        """Hook: restrict per-gameday training rows to positions eligible for ``market``.

        Base implementation keeps all rows. Position-locked leagues (NFL) override
        this to drop players whose position never accrues the stat, which would
        otherwise enter the matrix as all-zero rows that depress the marginal mean
        and inflate the zero fraction (docs/archive/gbdt_mean_regression_plan.md Stage A1.6).
        """
        return gamelog

    def _dispatch_volume_stats(self, offers, gameDate, market):
        if market in self.volume_stats:
            self.get_depth(offers, gameDate)
        elif self.league == "MLB":
            self.get_volume_stats(
                offers,
                gameDate,
                pitcher=is_mlb_pitcher_market(market),
            )
        elif self.league == "NHL":
            self.get_volume_stats(
                offers,
                gameDate,
                pitcher=any(string in market for string in ["Against", "saves", "goalie"]),
            )
        else:
            self.get_volume_stats(offers, gameDate)

    def resolve_player_market_odds(
        self, stats: pd.DataFrame, market: str, date: str, target_at: datetime
    ) -> pd.DataFrame:
        """Resolve one gameday's book quotes and provenance for the players in ``stats``.

        Reads only ``stats.index`` and ``stats["Avg10"]``, so a cached matrix can be
        re-resolved through this same path without rebuilding its feature columns.

        Players the books left unpriced get a second pass offering both combo paths.
        ``combo_quote`` prices the weighted component sum through the NORTA kernel and
        outranks the legacy ``check_combo_markets`` scalar, which stays as the lower
        rung: the kernel emits a real tail from real component quotes where the scalar
        fabricates one from the cell's generic cv. It is batched over the whole
        unpriced set because each spec component costs one archive read per gameday,
        not one per player.
        """
        cv = stat_cv[self.league].get(market, 1)
        dist = stat_dist.get(self.league, {}).get(market, "Gamma")
        weights = book_weights.get(self.league, {}).get(market, {})
        quote_inputs = archive.get_training_quote_inputs(
            self.league,
            market,
            date,
            list(stats.index),
            at=target_at,
            levelled=True,
        )
        # dist/cv/weights price the (league, market) cell and never change per
        # player; only the line inputs do, so the two live in separate dicts.
        market_kwargs = {"dist": dist, "cv": cv, "weights": weights}
        quotes, line_kwargs, unpriced = {}, {}, []
        for player in stats.index:
            rows, legacy_line = quote_inputs[player]
            line_kwargs[player] = {
                "legacy_line": legacy_line,
                "fallback_line": max(float(stats.loc[player, "Avg10"]), 0.5),
            }
            quote = resolve_training_quote(
                rows, fallback_ev=None, **market_kwargs, **line_kwargs[player]
            )
            quotes[player] = quote
            if quote.source in ("neutral_fallback", "model_fallback"):
                unpriced.append(player)

        combo_quotes = (
            self.combo_quote(market, unpriced, date, target_at, levelled=True) if unpriced else {}
        )
        for player in unpriced:
            # The legacy scalar is the lower rung, so a kernel quote makes it dead weight —
            # and it costs a per-player archive read on the leagues that implement it.
            combo = combo_quotes.get(player)
            quotes[player] = resolve_training_quote(
                quote_inputs[player][0],
                fallback_ev=None if combo else self.check_combo_markets(market, player, date),
                fallback_quote=combo,
                **market_kwargs,
                **line_kwargs[player],
            )
        return pd.DataFrame(
            [quotes[player].as_record() for player in stats.index], index=stats.index
        )

    def get_training_matrix(self, market, cutoff_date=None):
        """Retrieves the training data matrix for a specified market.

        Args:
            market (str): The market type to retrieve training data for.
            cutoff_date (date): Only gamedays after this date and before today yield
                rows; the usage floor that keeps an unquoted row still reads every loaded
                gameday before today. Defaults to ``_TRAINING_WINDOW_DAYS`` days before today.

        Returns:
            pd.DataFrame: A row is one player on one gameday: the ``get_stats`` features,
            the quote and provenance columns of ``resolve_player_market_odds``, and
            ``Result`` (the target), ``Player``, ``Date`` and ``GameTime``, the game start
            its quotes are read ``TRAINING_LOOKBACK`` before (``game_starts.read_times``).
            Empty when no gameday yields a row.
        """
        # style: allow-complexity — one gameday loop assembling every matrix source in order:
        # offers, volume dispatch, features, usage, quotes, then the MLB book-first split.
        self.preflight_training_dependencies(market)
        matrix = []
        mlb_bookless = []

        if cutoff_date is None:
            cutoff_date = (datetime.today() - timedelta(days=_TRAINING_WINDOW_DAYS)).date()

        gamelog = self.gamelog.drop_duplicates(
            subset=[self.log_strings["game"], self.log_strings["player"]], keep="last"
        ).copy()
        # get_stats keys its rows by the short gamelog's accent-free names, as serving's offers
        # are; NBA gamelog rows stored before mid-November 2026 hold raw ones, and "Nikola Jokić"
        # would get no training row.
        gamelog[self.log_strings["player"]] = gamelog[self.log_strings["player"]].map(
            remove_accents
        )
        gamelog[self.log_strings["date"]] = pd.to_datetime(
            gamelog[self.log_strings["date"]]
        ).dt.date
        gamelog = gamelog.loc[gamelog[self.log_strings["date"]] < datetime.today().date()]
        gamelog = self._market_position_filter(gamelog, market)
        # MLB never set self.usage_stat (its usage path used to be skipped entirely), so read
        # the participation column explicitly: pitcher markets accrue on the mound (batters
        # faced), hitter markets at the plate (log_strings["usage"] == plateAppearances).
        usage_stat = self.usage_stat
        if self.league == "MLB":
            usage_stat = (
                "batters faced" if is_mlb_pitcher_market(market) else self.log_strings["usage"]
            )
        # Over the whole loaded window, before the cut to the days this call builds: an append
        # then keeps the rows a cold rebuild keeps. A week's own quantile of NFL snap share ran
        # .04 to .41 against .13 over the window.
        usage_cutoff = gamelog[usage_stat].quantile(_USAGE_FLOOR_QUANTILE)
        gamelog = gamelog.loc[gamelog[self.log_strings["date"]] > cutoff_date]
        gamelog = gamelog.assign(
            ReadAt=game_starts.read_times(
                self.league, gamelog[self.log_strings["game"]], gamelog[self.log_strings["date"]]
            )
        )

        gamedays = gamelog.groupby(self.log_strings["date"])
        offerKeys = {
            self.log_strings["player"]: "Player",
            self.log_strings["team"]: "Team",
            self.log_strings["opponent"]: "Opponent",
            self.log_strings["home"]: "Home",
            market: "Result",
        }
        # The logs hold still for the whole loop, so its per-slate date and name reads cache.
        self._logs_frozen = True
        try:
            for gameDate, players in tqdm(
                gamedays, unit="gameday", desc="Gathering Training Data", total=len(gamedays)
            ):
                offers_df = players.loc[:, offerKeys.keys()].rename(columns=offerKeys)
                offers_df["Result"] = offers_df["Result"].clip(0, None)

                offers_df.index = offers_df["Player"]
                offers_df = offers_df.loc[~offers_df.index.duplicated()]
                offers = offers_df.to_dict("records")

                self._dispatch_volume_stats(offers, gameDate, market)

                stats = self.get_stats(market, offers, gameDate)
                # A historical gameday can have result rows but no reconstructable
                # as-of feature rows (for example, every listed player fell off the
                # snapshot depth chart).  Such a day contributes no observations.
                # Skip it before joining quote columns: an empty quote frame has no
                # ``Archived`` column and must not turn an expected data gap into a
                # full-rebuild failure.
                if stats.empty:
                    continue
                usage = players[usage_stat]
                usage.index = players[self.log_strings["player"]]
                usage = usage.loc[stats.index]
                usage = usage[~usage.index.duplicated(keep="first")]

                date = gameDate.strftime("%Y-%m-%d")
                # The archive read takes one time; a gameday's games start at different hours.
                reads = (
                    players.drop_duplicates(self.log_strings["player"])
                    .set_index(self.log_strings["player"])["ReadAt"]
                    .loc[stats.index]
                )
                stats = stats.join(
                    pd.concat(
                        self.resolve_player_market_odds(group, market, date, read_at)
                        for read_at, group in stats.groupby(reads)
                    )
                )
                stats = stats.join(offers_df["Result"])
                stats["Player"] = stats.index
                stats["Date"] = date
                stats["GameTime"] = reads + TRAINING_LOOKBACK
                if self.league == "MLB":
                    # Book-first: keep only real-odds rows so book-quoted MLB cells stay
                    # Archived-only. Hold participation rows aside as a fallback used only
                    # when the market turns out to have no archived odds at all (below).
                    # A prop on a player who never batted, or a pitcher who faced no batter,
                    # cannot settle (Sleeper voids it): pinch runners, starters pulled before
                    # a batter, the hitters quoted under walks allowed on 2026-03-26.
                    matrix.extend(stats.loc[stats["Archived"] & (usage > 0)].to_dict("records"))
                    if not matrix:
                        mlb_bookless.extend(stats.loc[usage > usage_cutoff].to_dict("records"))
                else:
                    matrix.extend(
                        stats.loc[stats["Archived"] | (usage > usage_cutoff)].to_dict("records")
                    )
        finally:
            self._logs_frozen = False

        if not matrix:
            # No archived odds anywhere for this MLB market — assemble the book-less cell
            # (pitches thrown, pitcher fantasy score) on median-fallback lines instead of
            # returning an empty frame. Empty for every other league (mlb_bookless stays []).
            matrix = mlb_bookless

        frame = pd.DataFrame(matrix)
        if frame.empty:
            return frame
        fill_columns = [column for column in frame if column not in PROVENANCE_COLUMNS]
        frame.loc[:, fill_columns] = frame.loc[:, fill_columns].fillna(0)
        return frame.infer_objects(copy=False).replace([np.inf, -np.inf], 0)

    def trim_gamelog(self):
        """Trims the gamelog to the league's training-window rows plus the log window they read."""
        ROWS = _TRAINING_WINDOW_ROWS.get(self.league, _TRAINING_WINDOW_ROWS_DEFAULT)

        usage = self.gamelog[self.log_strings["usage"]]
        usable_gamelog = self.gamelog[usage >= usage.quantile(_USAGE_FLOOR_QUANTILE)]
        cutoff_date = pd.to_datetime(usable_gamelog[self.log_strings["date"]]).iloc[
            0
        ].date() + timedelta(days=200)
        usable_gamelog = usable_gamelog.loc[
            pd.to_datetime(usable_gamelog[self.log_strings["date"]]).dt.date > cutoff_date
        ]
        ROWS = min(ROWS, len(usable_gamelog))

        last_training_day = pd.to_datetime(
            usable_gamelog.iloc[-ROWS][self.log_strings["date"]]
        ).date()
        cutoff_date = last_training_day - timedelta(days=_SHORT_LOG_WINDOW_DAYS)
        self.gamelog = self.gamelog.loc[
            pd.to_datetime(self.gamelog[self.log_strings["date"]]).dt.date > cutoff_date
        ].copy()

        return last_training_day

    def _convert_to_market_dist(self, v, subline, sub_cv, sub_dist, dist, cv):
        if sub_dist != dist and not np.isnan(v):
            return get_ev(subline, get_odds(subline, v, sub_dist, cv=sub_cv), cv=cv, dist=dist)
        return v

    def _submarket_ev(self, submarket, date, player, dist, cv):
        sub_cv = stat_cv.get(self.league, {}).get(submarket, 1)
        sub_dist = stat_dist.get(self.league, {}).get(submarket, "Gamma")
        v = archive.get_ev(self.league, submarket, date, player)
        subline = archive.get_reference_line(self.league, submarket, date, player)
        v = self._convert_to_market_dist(v, subline, sub_cv, sub_dist, dist, cv)
        return v, subline, sub_cv, sub_dist

    def _combo_market_ev(self, market, date, player, dist, cv):
        ev = 0
        for submarket in combo_props.get(market, []):
            v, _, _, _ = self._submarket_ev(submarket, date, player, dist, cv)
            if np.isnan(v) or v == 0:
                return 0
            ev += v
        return ev

    def _fantasy_default_contribution(
        self, submarket, weight, v, subline, sub_cv, sub_dist, player_games
    ):
        if not (np.isnan(v) or v == 0):
            return v * weight, True
        if subline == 0 and not player_games.empty:
            subline = np.floor(player_games.iloc[-10:][submarket].median()) + 0.5
        if subline != 0:
            under = (player_games[submarket] < subline).mean()
            return get_ev(subline, under, sub_cv, dist=sub_dist) * weight, False
        return 0, False

    def _fantasy_combo_spec(self, market: str, player: str) -> ComboSpec | None:
        """Hook: component spec for a league's fantasy-score markets; base has none.

        Takes the player because NFL runs one all-position fantasy market whose
        quoted components differ by position (see ``StatsNFL``); the leagues that
        split their fantasy markets by role ignore it.
        """
        return None

    def _combo_bernoulli_p(self, name: str, player: str, date) -> float:
        """Hook: success probability for a named Bernoulli combo component."""
        raise NotImplementedError(f"{type(self).__name__} has no Bernoulli component {name!r}")

    def _assumed_component(self, market: str, weight: float, player: str) -> ComboComponent | None:
        """An unquoted component carried as the player's own trailing rate.

        Rare stats (MLB ``stolen bases``) are priced on a minority of the board,
        and under all-or-nothing admission one missing quote rejects the whole
        player. The substitute is the player's trailing *frequency*, not a point
        mass at its mean: a scaled Bernoulli whose ``p`` is the share of trailing
        games recording the stat and whose weight is rescaled by ``rate / p``, so
        ``E[term] == weight * rate`` exactly while the term keeps a real spread.

        Measured on MLB hitter fantasy over the 1345 player-gamedays where a
        sportsbook *did* price stolen bases, so every arm is paired against the
        real quote: PIT KS 0.0670 real / **0.0540** Bernoulli / 0.1115
        deterministic offset, PIT mean 0.5047 / 0.5066 / 0.4924. The
        deterministic arm's loss is the lost variance rather than the lost quote,
        which is why this returns a distribution. Per-row disagreement with the
        real quote is -0.085 points on a 9.6-point mean, 0.1% of rows moving more
        than half a point.

        A stand-in never displaces a real quote: the books see more than the
        gamelog does, so this runs only where no sportsbook priced the component,
        and ``_MAX_ASSUMED_COMPONENT_SHARE`` bounds how much of a spec it may carry.

        ``None`` when the player never recorded the stat in the trailing window --
        a zero contribution, which the sum expresses by omitting the component.
        """
        games = self.short_gamelog
        games = games[games[self.log_strings["player"]] == player][market]
        p = float((games >= 1).mean()) if not games.empty else 0.0
        if p <= 0:
            return None
        return ComboComponent(market, float(weight) * float(games.mean()) / p, p, "Bernoulli", 0.0)

    def _book_mean_shift(self, combo, market: str, combo_inputs: dict, player: str) -> float:
        """Half the distance from the component-sum mean to the market's own quoted mean.

        A fantasy spec is an *approximation* of the platform's settlement formula —
        proxied components, terms no book quotes — so the component sum carries a
        residual the market's own line does not, and the market's line carries one
        the sum does not. Averaging the two halves both residuals. Measured on MLB hitter
        fantasy (n=1345, quotes read at first pitch), against the same NORTA shape:
        PIT KS 0.221 component-sum / 0.072 book-only / **0.067 averaged**, PIT mean
        0.435 / 0.521 / **0.505**, mean |claimed-hit| over +/-1.5 sd offset lines
        0.024 / 0.022 / **0.012**.

        Simple ``combo_props`` sums are excluded because their spec is *exact*, so
        the sum is already unbiased and averaging only pulls it off centre: the
        component sum wins PIT KS on all five graded simple combos (WNBA PRA/RA/PR/PA,
        MLB hits+runs+rbi) against this blend.

        The market's own quote is admitted from any book including the DFS platforms,
        unlike a component quote. On a fantasy market the platform's posted line is
        the only quote in existence and it is a projection; the even-money price
        beside it is not, and the ``book_direct`` inversion reads the line.
        """
        rows, legacy_line = combo_inputs.get(player, ([], None))
        dist = stat_dist.get(self.league, {}).get(market, "Gamma")
        cv = stat_cv.get(self.league, {}).get(market, 1)
        quote = resolve_training_quote(
            rows,
            legacy_line=legacy_line,
            fallback_line=0.0,
            fallback_ev=None,
            dist=dist,
            cv=cv,
            weights=book_weights.get(self.league, {}).get(market, {}),
        )
        if quote.source not in DIRECT_SOURCES:
            return 0.0
        book_mean = quote_pricing_params(quote, self.league, market, dist, cv).mean
        return 0.5 * (book_mean - combo.mean)

    def combo_quote(
        self, market, players, date, at, lines=None, *, levelled=False
    ) -> dict[str, TrainingQuote]:
        """Price a combo market as an honest weighted component sum, per player.

        Resolves each spec component's own modal-line book quote — one batched
        ``archive.get_training_quote_inputs`` call per distinct submarket — and
        prices the weighted sum through the NORTA kernel
        (``helpers.combined_markets``). Admission is strict: every marginal and
        sampled component must resolve a direct source (``DIRECT_SOURCES``) off at least
        one real sportsbook, and every Bernoulli p must be a finite open-interval
        probability, else the player is omitted entirely — never a mix of real
        and fabricated components. A spec may name components as ``assumable``,
        which the books price too rarely to reject a whole player over: those
        fall back to ``_assumed_component`` and are named in ``synthetic_reason``.
        A real quote always wins over the fallback, and no more than
        ``_MAX_ASSUMED_COMPONENT_SHARE`` of a spec's component markets may be
        carried that way — past it the player is omitted like any other
        inadmissible row.
        A registered ``combo_props`` market prices every player off one simple
        sum; a fantasy market takes its spec per player from
        ``_fantasy_combo_spec``, so NFL's one all-position market can carry a
        different component list per position. Submarket fetches are batched over
        the union of the specs in play. A fantasy sum is then relocated halfway to
        the market's own quoted mean where one exists (``_book_mean_shift``); the
        shape is the component sum's either way.
        The combo line is ``lines[player]`` when a mapping is given, else the
        combo market's own archived reference line; no positive line, no quote,
        and none for an archived line the component sum dwarfs.
        Component inversions pass ``gate=None``: this layer's book-quote
        convention is ungated end to end (see ``_authentic_quote``), and a
        population zero-gate on top of an ungated inversion would break
        ``decode(invert(p)) == p`` at the component's own quote line.
        ``levelled`` is the training read; serving prices the live board as stored.
        """
        # style: allow-complexity — one strict-admission-and-pricing pass per player;
        # extracting the admission loop from the quote build would scatter one policy.
        simple = market in combo_props
        if simple:
            simple_sum = ComboSpec(marginals=tuple((m, 1.0) for m in combo_props[market]))
            specs = dict.fromkeys(players, simple_sum)
        else:
            specs = {p: self._fantasy_combo_spec(market, p) for p in players}
            specs = {p: s for p, s in specs.items() if s is not None}
        if not specs:
            return {}

        players = list(specs)
        submarkets = {
            sub
            for spec in specs.values()
            for sub in [name for name, _ in spec.marginals] + list(spec.sampled)
        }
        sub_cfg = {
            sub: (
                stat_dist.get(self.league, {}).get(sub, "Gamma"),
                stat_cv.get(self.league, {}).get(sub, 1),
                book_weights.get(self.league, {}).get(sub, {}),
            )
            for sub in submarkets
        }
        inputs = {
            sub: archive.get_training_quote_inputs(
                self.league, sub, date, players, at=at, levelled=levelled
            )
            for sub in sub_cfg
        }
        combo_inputs = (
            {}
            if simple and lines is not None
            else archive.get_training_quote_inputs(
                self.league, market, date, players, at=at, levelled=levelled
            )
        )
        lines_are_archived = lines is None
        if lines_are_archived:
            lines = {player: combo_inputs.get(player, ([], None))[1] for player in players}
        rho = load_same_player_rho(self.league)

        quotes: dict[str, TrainingQuote] = {}
        for player in players:
            line = lines.get(player)
            if line is None or not np.isfinite(line) or float(line) <= 0:
                continue
            spec = specs[player]
            slots = list(spec.marginals) + [(sub, 0.0) for sub in spec.sampled]
            components, component_quotes, assumed = [], [], []
            admitted = True
            for sub, weight in slots:
                sub_dist, sub_cv, sub_weights = sub_cfg[sub]
                rows, legacy_line = inputs[sub].get(player, ([], None))
                quote = resolve_training_quote(
                    rows,
                    legacy_line=legacy_line,
                    fallback_line=0.0,
                    fallback_ev=None,
                    dist=sub_dist,
                    cv=sub_cv,
                    weights=sub_weights,
                )
                # A component priced only by pick'em platforms carries their even-money
                # anchor, not a price: MLB stolen bases archive 100% at under 0.50 where
                # the sportsbooks quote 0.86 and the market settles under 0.90. The sum
                # weights that mean by 4, so one platform-only component moves the combo
                # further than every honest one together.
                if quote.source not in DIRECT_SOURCES or not any(
                    book not in DFS_PLATFORM_BOOKS for book in quote.books
                ):
                    if sub not in spec.assumable:
                        admitted = False
                        break
                    stand_in = self._assumed_component(sub, weight, player)
                    if stand_in is not None:
                        components.append(stand_in)
                    assumed.append(sub)
                    continue
                mean, sigma, skew, phi, r = quote_pricing_params(
                    quote, self.league, sub, sub_dist, sub_cv
                )
                components.append(
                    ComboComponent(
                        sub,
                        float(weight),
                        mean,
                        sub_dist,
                        sub_cv,
                        sigma=sigma,
                        skew=skew,
                        phi=phi,
                        r=r,
                    )
                )
                component_quotes.append(quote)
            if admitted:
                for name, weight in spec.bernoulli:
                    p = self._combo_bernoulli_p(name, player, date)
                    if not (np.isfinite(p) and 0.0 < p < 1.0):
                        admitted = False
                        break
                    components.append(
                        ComboComponent(name, float(weight), float(p), "Bernoulli", 0.0)
                    )
            n_components = len(spec.marginals) + len(spec.sampled) + len(spec.bernoulli)
            if not admitted or len(assumed) > _MAX_ASSUMED_COMPONENT_SHARE * n_components:
                continue
            post = spec.post_builder(self, player, date) if spec.post_builder else None
            combo = combo_sum_quote(components, rho, post=post)
            shift = 0.0 if simple else self._book_mean_shift(combo, market, combo_inputs, player)
            # An archived combo line the component sum dwarfs is some other market's
            # line (NFL "qb yards" 6.5 under a 239-yard passing + rushing sum). The
            # pair is the runaway EV the matrix audit rejects, so it earns no quote.
            if lines_are_archived and archive_ev_is_runaway(combo.mean + shift, line):
                continue
            under_prob_at = (
                partial(_relocated_under_prob, combo.under_prob, shift)
                if shift
                else combo.under_prob
            )
            observed = [q.observed_at for q in component_quotes if q.observed_at is not None]
            weakest = min(
                component_quotes,
                key=lambda q: sum(book not in DFS_PLATFORM_BOOKS for book in q.books),
            )
            reason = "component_sum"
            if spec.analytics:
                reason += "+" + ",".join(spec.analytics)
            if assumed:
                reason += "+assumed:" + ",".join(assumed)
            if shift:
                reason += "+book_mean"
            quotes[player] = TrainingQuote(
                line=float(line),
                over_probability=1.0 - under_prob_at(float(line)),
                ev=combo.mean + shift,
                source=COMBO_SUM_SOURCE,
                authenticity=DERIVED,
                synthetic_reason=reason,
                observed_at=min(observed, default=None),
                book_count=min(q.book_count for q in component_quotes),
                books=weakest.books,
                sum_sd=combo.sd,
                under_prob_at=under_prob_at,
            )
        return quotes
