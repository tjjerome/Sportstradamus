"""StatsMLB: MLB player stats loading, feature engineering, and prediction."""

import importlib.resources as pkg_resources
import json
import os.path
import warnings
from bisect import bisect_left
from datetime import datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
import statsapi as mlb
from scipy.special import expit, logit
from scipy.stats import norm, poisson
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from sportstradamus import data
from sportstradamus.helpers import combo_props, get_ev, get_odds, remove_accents, stat_cv, stat_dist
from sportstradamus.helpers.combined_markets import POST_RNG_SEED
from sportstradamus.helpers.io import VOLUME_STATS, write_gamelog
from sportstradamus.helpers.scraping import REQUEST_TIMEOUT_S
from sportstradamus.helpers.text import ABBR_MAP, MLB_FINAL_BOX_SCORE_STATES, mlb_game_is_over
from sportstradamus.stats.base import (
    GAMELOG_RETENTION_DAYS,
    MIN_PARTICIPATION_RATE,
    SCHEDULE_LOOKAHEAD_DAYS,
    Stats,
    archive,
    earliest_game_dates,
    earliest_last,
    is_mlb_pitcher_market,
    scraper,
)
from sportstradamus.stats.combo_quote import ComboSpec
from sportstradamus.stats.mlb_pitch import GAME_FEED_URL, PITCH_COLUMNS, pitch_columns
from sportstradamus.stats.mlb_profile import lineup_vs_hand, platoon, player_rates
from sportstradamus.stats.volume import load_volume_model_params

# Minimum Savant affinity match_score to include a player as a comparable.
# Scores below this are weak matches that add noise to comp feature sets.
_COMP_MATCH_SCORE_THRESHOLD: float = 0.6
# League-average ERA floor in the FIP formula (Fielding Independent Pitching).
# FIP = (13*HR + 3*(BB+HBP) - 2*K) / IP + FIP_CONSTANT, where the constant
# normalizes the scale so FIP ≈ ERA league-wide each season.
_FIP_CONSTANT: float = 3.2
# MLB schedule game_type codes that are postseason (Wild Card, Division Series,
# League Championship, World Series, generic Playoff). "R" is regular season and
# the spring/exhibition/All-Star codes (S/E/A) are filtered out before they reach
# the gamelog, so anything in this set is a true bracket game.
MLB_POSTSEASON_GAME_TYPES: frozenset[str] = frozenset({"F", "D", "L", "W", "P"})
# Wins to clinch each MLB postseason round, keyed by game_type: Wild Card best-of-3,
# Division Series best-of-5, League Championship + World Series best-of-7. A generic
# postseason code (P) and anything unmapped fall back to best-of-5.
_MLB_SERIES_GAMES_TO_WIN: dict[str, int] = {"F": 2, "D": 3, "L": 4, "W": 4, "P": 3}
_MLB_DEFAULT_SERIES_WINS: int = 3
# statsapi's sport id for Major League Baseball; every other id is a minor or
# foreign league whose players never reach our gamelog.
MLB_SPORT_ID: int = 1
# statsapi asks with no timeout, and its schedule and box score readers take none to hand its
# ``get``: a hung MLB host would hold a board run for good. Every read of the library goes
# through ``get``, so the collectors' timeout is bound there once.
mlb.get = partial(mlb.get, request_kwargs={"timeout": REQUEST_TIMEOUT_S})

# Batting-order plate-appearance structure, measured from the backfilled ~2-season
# MLB gamelog. The batting slot fixes a hitter's PA regardless of who fills it, so a
# missing starter's PAs go to his replacement in the same slot -- no team budget
# redistribution is needed. Away teams bat a full ninth every game; home teams skip
# the bottom 9th when leading, so away slots carry ~0.18 PA more. Index 0 = leadoff
# (slot 1) .. index 8 = slot 9.
SLOT_PA_HOME = (4.404, 4.291, 4.208, 4.110, 3.971, 3.831, 3.688, 3.533, 3.358)
SLOT_PA_AWAY = (4.584, 4.488, 4.377, 4.284, 4.149, 4.008, 3.862, 3.705, 3.543)
SLOT_PA_ALL = tuple((h + a) / 2 for h, a in zip(SLOT_PA_HOME, SLOT_PA_AWAY, strict=True))
# Within-slot game-to-game PA spread (extra innings, blowouts, early removal): the
# genuinely unpredictable part of PA, so it stays in std and is not offense-adjusted.
SLOT_STD = (0.712, 0.698, 0.685, 0.662, 0.693, 0.731, 0.764, 0.784, 0.799)
# Fallback for a priced hitter whose slot cannot be resolved (no lineup, no history):
# mean starting-batter PA across slots, with a deliberately wide spread.
SLOT_PA_LEAGUE_AVG = sum(SLOT_PA_ALL) / len(SLOT_PA_ALL)
SLOT_STD_UNKNOWN = 1.0

# Team offense adjustment: a bounded per-team PA multiplier (nominal 1.0). OBP is the
# mechanistic driver (more base-runners -> more lineup turnover -> more PA); the
# book-implied team total is a sanity anchor. Clipped to +/-8% because the predictable
# offense signal is only ~1-2 PA on a ~36 PA base -- the rest is unpredictable (-> std).
LG_AVG_OBP = (
    0.315  # mean team OBP (teamlog scale; matches teamProfile["OBP"] the offense adjustment reads)
)
LG_AVG_TEAM_TOTAL = 4.671  # mirrors archive default_totals["MLB"] so unquoted games -> neutral 1.0
OBP_ADJ_WEIGHT = 0.70
MARKET_ADJ_WEIGHT = 0.30
OFFENSE_ADJ_CLIP = (0.92, 1.08)
_OBP_POLE_GUARD = 0.5  # cap expected OBP so the 1/(1-OBP) PA law stays finite
# One update asks the schedule for at most this many days past the last logged game.
_UPDATE_SPAN_DAYS: int = 60
_TEAM_OBP_WINDOW = (
    10  # recent starts for opposing-starter OBP-allowed (matches teamProfile last-10)
)


# The four fantasy markets priced as honest component sums through the NORTA
# kernel (combo-sum pricing brief §8); everything else — parlay variants
# included — keeps the legacy `_check_mlb_fantasy` path.
FANTASY_COMBO_MARKETS = frozenset(
    {
        "hitter fantasy score",
        "hitter fantasy points underdog",
        "pitcher fantasy score",
        "pitcher fantasy points underdog",
    }
)

_HIT_TYPES = ("singles", "doubles", "triples", "home runs")

# Sportsbooks price stolen bases on a minority of the hitter board, and under
# all-or-nothing admission that one gap rejects the whole player: on 45 gamedays
# only 32.4% of hitter-fantasy rows had every component quoted. It is also the
# only component whose omission is cheap to model — league rate 0.064 per game,
# so a player's trailing frequency carries it (see `combo_quote._assumed_component`,
# which measures the substitution against the real quote where one exists).
_ASSUMABLE_HITTER_COMPONENTS = frozenset({"stolen bases"})

# Hit-type fantasy weights per variant — the same numbers as the
# `_mlb_fantasy_props` tables (pinned by tests/test_combo_spec_mlb.py). The
# hit types are not priced as marginals: each sampled `hits` draw is split
# across them by the compound-multinomial post hook below.
FANTASY_HIT_TYPE_WEIGHTS = {
    "hitter fantasy points underdog": (
        ("singles", 3.0),
        ("doubles", 6.0),
        ("triples", 8.0),
        ("home runs", 10.0),
    ),
    "hitter fantasy score": (
        ("singles", 3.0),
        ("doubles", 5.0),
        ("triples", 8.0),
        ("home runs", 10.0),
    ),
}

# Settled hit-by-pitch weight per variant (the gamelog fantasy formulas). No
# book quotes HBP, so it enters as a deterministic mean offset of
# weight * LEAGUE_HBP_PER_GAME — +0.135 points on underdog, 2% of the mean and
# <1% of the variance, admitted clean per brief §8e.
FANTASY_HBP_WEIGHTS = {"hitter fantasy points underdog": 3.0, "hitter fantasy score": 2.0}
# ~0.011 HBP per plate appearance x ~4.2 PA per game (brief §8e).
LEAGUE_HBP_PER_GAME = 0.045

# League hit-type shares (singles, doubles, triples, home runs) measured on
# 140k hitter-games (brief §8d): the split fallback for thin player windows.
LEAGUE_HIT_SHARES = (0.6517, 0.1925, 0.0165, 0.1393)
# Below this many trailing-window hits a player's own shares are noisier than
# the league prior (the singles-share SE alone is ~0.11 at 20 hits).
_HIT_SHARES_MIN_HITS = 20

# Quality start settles as six full innings (outs >= 18) with earned runs <= 3.
_QS_MIN_OUTS = 18
_QS_MAX_RUNS = 3

# P(SP win) / P(team win) by team-moneyline bucket ((lo, hi] upper edges),
# measured on 13,914 starts (brief §8b). A step table rather than one flat
# ratio because favorites convert team wins into starter decisions at ~0.68
# against ~0.43 for heavy dogs. Fallback map for gamelogs too thin to fit the
# logistic in `_fit_sp_win_curve`.
SP_WIN_RATIO_BUCKETS = (
    (0.40, 0.430),
    (0.45, 0.527),
    (0.50, 0.589),
    (0.55, 0.557),
    (0.60, 0.592),
    (0.65, 0.680),
    (1.00, 0.684),
)
# Quoted starter rows required before the fitted logistic map is trusted over
# the measured bucket table.
_SP_WIN_FIT_MIN_STARTS = 500
# Keeps logit() finite on consensus moneylines near the probability poles.
_SP_WIN_P_CLIP = 0.01


def multinomial_split(rng, hits, shares):
    """Split integer hit-count draws across the four hit types.

    Binomial ladder — X1 ~ Bin(H, s1), X2 ~ Bin(H - X1, s2 / (1 - s1)), ... —
    equal in law to a per-draw ``rng.multinomial(H_i, shares)`` (multinomial
    chain rule) but vectorized over the draw vector, which ``rng.multinomial``
    cannot do for a vector of trial counts.
    """
    counts = []
    remaining = hits
    tail = 1.0
    for share in shares[:-1]:
        # tail hits 0 when the leading shares already sum to 1 (a window that is
        # all singles); the clip absorbs float error in the renormalization.
        p = float(np.clip(share / tail, 0.0, 1.0)) if tail > 0 else 0.0
        drawn = rng.binomial(remaining, p)
        counts.append(drawn)
        remaining = remaining - drawn
        tail -= share
    counts.append(remaining)
    return counts


def _build_hit_split_post(stats_obj, player, date, *, market):
    """Build the hitter-fantasy post hook: compound-multinomial hit-type split.

    Proration made the four hit types deterministic multiples of one latent and
    discarded 25% of the sum's variance; splitting each sampled ``hits`` draw
    as Mult(H, shares) recovers 98.6% of it (brief §8d). Shares come from the
    player's trailing window, or from the league table when the window holds
    too few hits. The unquoted HBP term rides along as a deterministic mean
    offset (brief §8e).
    """
    games = stats_obj.short_gamelog
    games = games[games[stats_obj.log_strings["player"]] == player]
    window_hits = games["hits"].sum()
    if window_hits >= _HIT_SHARES_MIN_HITS:
        shares = tuple(float(games[sub].sum()) / float(window_hits) for sub in _HIT_TYPES)
    else:
        shares = LEAGUE_HIT_SHARES
    weights = [weight for _, weight in FANTASY_HIT_TYPE_WEIGHTS[market]]
    offset = FANTASY_HBP_WEIGHTS[market] * LEAGUE_HBP_PER_GAME

    def post(draws):
        rng = np.random.default_rng(POST_RNG_SEED)
        split = multinomial_split(rng, np.rint(draws["hits"]).astype(np.int64), shares)
        term = np.full(draws["hits"].shape, offset)
        for weight, type_counts in zip(weights, split, strict=True):
            term = term + weight * type_counts
        return term

    return post


def _build_quality_start_post(stats_obj, player, date, *, weight):
    """Build the pitcher-fantasy post hook: quality start priced in-sample.

    QS is a deterministic functional of two components already in the sum
    (outs, runs allowed), so it is evaluated on the sampled pair instead of
    being added as a marginal (brief §8a). Documented approximation: settlement
    reads *earned* runs for both the QS trigger and the -3 penalty while the
    priced component is total runs allowed, and the settled outs term is
    3*floor(outs/3) against the priced 1-per-out — measured -0.550 and +0.531
    points of mean respectively, a coincidental near-cancellation, not design.
    """

    def post(draws):
        quality = (draws["pitching outs"] >= _QS_MIN_OUTS) & (draws["runs allowed"] <= _QS_MAX_RUNS)
        return weight * quality.astype(float)

    return post


def mlb_team_abbr(mlb_teams, team_id):
    abbreviation = next(
        team["abbreviation"] for team in mlb_teams["teams"] if team["id"] == team_id
    )
    return ABBR_MAP.get(abbreviation, abbreviation)


def build_mlb_upcoming_games(mlb_games, mlb_teams, today):
    mlb_upcoming_games = {}
    mlb_upcoming_games_by_date = {}
    for game in mlb_games:
        # Until it is over: the feed moves a game to "Warmup" minutes before first pitch,
        # and the board run that falls there is the last one before the game.
        if not mlb_game_is_over(game["status"]) and game["game_type"] not in ["A"]:
            awayTeam = mlb_team_abbr(mlb_teams, game["away_id"])
            homeTeam = mlb_team_abbr(mlb_teams, game["home_id"])
            # A later day's game is listed by date only, so the next-game map holds what
            # it did while the schedule request ended today. No lineup is posted a day
            # ahead, which saves that game's box score request.
            later = game["game_date"] > today.isoformat()
            if later:
                away_order, home_order = [], []
            else:
                game_bs = mlb.boxscore_data(game["game_id"])
                players = {
                    p["id"]: remove_accents(p["fullName"]) for p in game_bs["playerInfo"].values()
                }
                away_order = [players[i] for i in game_bs["away"]["battingOrder"]]
                home_order = [players[i] for i in game_bs["home"]["battingOrder"]]
            playoff = game["game_type"] in MLB_POSTSEASON_GAME_TYPES
            away_entry = {
                "Pitcher": remove_accents(game["away_probable_pitcher"]),
                "Home": False,
                "Opponent": homeTeam,
                "Opponent Pitcher": remove_accents(game["home_probable_pitcher"]),
                "Batting Order": away_order,
                "Playoff": playoff,
                "game type": game["game_type"],
                "Game ID": str(game["game_id"]),
            }
            home_entry = {
                "Pitcher": remove_accents(game["home_probable_pitcher"]),
                "Home": True,
                "Opponent": awayTeam,
                "Opponent Pitcher": remove_accents(game["away_probable_pitcher"]),
                "Batting Order": home_order,
                "Playoff": playoff,
                "game type": game["game_type"],
                "Game ID": str(game["game_id"]),
            }
            if start := game.get("game_datetime"):
                away_entry["Commence"] = home_entry["Commence"] = start
            suffix = "" if game["game_num"] == 1 else str(game["game_num"])
            for team, entry in ((awayTeam + suffix, away_entry), (homeTeam + suffix, home_entry)):
                mlb_upcoming_games_by_date[team, game["game_date"]] = entry
                if not later:
                    mlb_upcoming_games[team] = entry
    return mlb_upcoming_games, mlb_upcoming_games_by_date


def mlb_final_game_ids(mlb_games, prev_game_ids):
    return [
        game["game_id"]
        for game in mlb_games
        if game["status"].split(":")[0] in MLB_FINAL_BOX_SCORE_STATES
        and game["game_type"] not in ("E", "S", "A")
        and game["game_id"] not in prev_game_ids
    ]


# Baseball Savant (MLB) dated-snapshot roots + join schema. The key/meta lists are
# pinned from a real savant leaderboard capture (see docs/baseballsavant.md); they
# stay empty until the endpoint catalog + a snapshot exist, which makes the feature
# hooks below return None and MLB features stay gamelog-only.
_SAVANT_PLAYER_DIR = "player_data/MLB/baseballsavant"
_SAVANT_TEAM_DIR = "team_data/MLB/baseballsavant"
_SAVANT_PLAYER_KEY_COL = ""
_SAVANT_PLAYER_META_COLS: frozenset[str] = frozenset()
_SAVANT_TEAM_KEY_COL = ""
_SAVANT_TEAM_META_COLS: frozenset[str] = frozenset()


class StatsMLB(Stats):
    """MLB gamelog, profiles and features."""

    # MLB fills no team, age, position z, defense position or defense comps: each read 0 on
    # every row of every MLB matrix (docs/gbdt_feature_study.md §14 item 4). Position stays, as
    # the MLB pickles read it, and depth with it (_join_defense_and_parks copies one to the other).
    player_profile_seed = ("position", "depth", "z", "home", "moneyline gain", "totals gain")
    defense_profile_seed = ("avg", "home", "moneyline gain", "totals gain")

    def __init__(self):
        super().__init__()
        self.season_start = datetime(2026, 3, 25).date()
        self.gamelog = pd.DataFrame()
        self.teamlog = pd.DataFrame()
        self.park_factors = {}
        self.players = {}
        self.comps = {}
        self.league = "MLB"
        self.stat_types = {
            "batting": ["OBP", "AVG", "SLG", "PASO", "BABIP"],
            "fielding": ["DER"],
            "pitching": ["FIP", "WHIP", "ERA", "K9", "BB9", "PA9", "IP"],
        }
        self.volume_stats = VOLUME_STATS["MLB"]
        self.default_total = 4.671
        self.log_strings = {
            "game": "gameId",
            "date": "gameDate",
            "player": "playerName",
            "usage": "plateAppearances",
            "position": "position",
            "team": "team",
            "opponent": "opponent",
            "home": "home",
            "win": "WL",
            "score": "runs",
        }
        # update() replaces this with the probable-pitcher table; empty keeps
        # quote-time team lookups safe on load()-only instances.
        self.upcoming_games = {}
        # Where get_depth's last upcoming call took each player's slot: "posted" (his game's
        # batting order) or "fallback" (his modal recent slot). The feature log records it, so
        # the slot can be trained on rows whose serve-time lineup is known; it stays off
        # playerProfile, whose columns can become model inputs.
        self.lineup_source: dict[str, str] = {}
        self._sp_win_curve = None  # lazy (a, b) SP-win logit map; () = use the bucket table

    def _join_fp_player_features(self, date):
        """MLB hook: Baseball Savant per-player season-to-date features as of ``date``."""
        return self._collector_asof_features(
            _SAVANT_PLAYER_DIR, _SAVANT_PLAYER_KEY_COL, _SAVANT_PLAYER_META_COLS, date.year, date
        )

    def _join_fp_team_features(self, date):
        """MLB hook: savant team-grain features as of ``date`` (defense split deferred)."""
        team = self._collector_asof_features(
            _SAVANT_TEAM_DIR, _SAVANT_TEAM_KEY_COL, _SAVANT_TEAM_META_COLS, date.year, date
        )
        return team, None

    def _build_player_profile_stats(self, stat_types, date):
        """Add each player's pitch-level record, leash and lineup-spot history (mlb_profile)."""
        playerstats = super()._build_player_profile_stats(stat_types, date)
        return playerstats.join(player_rates(self.short_gamelog, self.log_strings["player"]))

    def _h2h_features(self, stats, market, opponents, pitchers):
        """Add the handedness matchup (mlb_profile): batters' platoon splits, pitchers' lineups."""
        super()._h2h_features(stats, market, opponents, pitchers)
        throws = {
            entry["name"]: entry["throws"] for entry in self.players.values() if "throws" in entry
        }
        if is_mlb_pitcher_market(market):
            matchup = lineup_vs_hand(stats.index, self.short_gamelog, opponents, throws)
        else:
            bats = {
                entry["name"]: entry["bats"] for entry in self.players.values() if "bats" in entry
            }
            matchup = platoon(
                stats.index,
                self.short_gamelog,
                market,
                pitchers,
                bats,
                throws,
                self.log_strings["player"],
            )
        stats[matchup.columns] = matchup

    def parse_game(self, gameId):
        """Fetch a baseballsavant box score and append rows to gamelog and teamlog."""
        game = scraper.get(GAME_FEED_URL.format(game_id=gameId))
        if not game:
            return

        linescore = game["scoreboard"]["linescore"]
        boxscore = game["boxscore"]
        away_code = game["away_team_data"]["abbreviation"]
        home_code = game["home_team_data"]["abbreviation"]
        awayTeam = ABBR_MAP.get(away_code, away_code)
        homeTeam = ABBR_MAP.get(home_code, home_code)
        bpf = self.park_factors[homeTeam]
        game_date = game["game_date"]

        awayPitcherId = game["away_pitcher_lineup"][0]
        awayPitcher = remove_accents(
            boxscore["teams"]["away"]["players"]["ID" + str(awayPitcherId)]["person"]["fullName"]
        )
        awayPitcherHand = self._resolve_pitcher_hand(awayPitcherId, awayPitcher, game, "away")
        if awayPitcherHand is None:
            return
        homePitcherId = game["home_pitcher_lineup"][0]
        homePitcher = remove_accents(
            boxscore["teams"]["home"]["players"]["ID" + str(homePitcherId)]["person"]["fullName"]
        )
        homePitcherHand = self._resolve_pitcher_hand(homePitcherId, homePitcher, game, "home")
        if homePitcherHand is None:
            return

        away1 = linescore["innings"][0]["away"]
        home1 = linescore["innings"][0]["home"]

        # The away pitcher's "1st inning allowed" stats are the home team's first
        # inning, and vice versa.
        away_rows, away_bullpen = self._team_player_rows(
            boxscore["teams"]["away"]["players"],
            side="away",
            team=awayTeam,
            opponent=homeTeam,
            opp_pitcher=homePitcher,
            opp_pitcher_id=homePitcherId,
            opp_pitcher_hand=homePitcherHand,
            starting_pitcher_id=awayPitcherId,
            inning1_runs=home1["runs"],
            inning1_hits=home1["hits"],
            gameId=gameId,
            game_date=game_date,
            game=game,
            bpf=bpf,
        )
        home_rows, home_bullpen = self._team_player_rows(
            boxscore["teams"]["home"]["players"],
            side="home",
            team=homeTeam,
            opponent=awayTeam,
            opp_pitcher=awayPitcher,
            opp_pitcher_id=awayPitcherId,
            opp_pitcher_hand=awayPitcherHand,
            starting_pitcher_id=homePitcherId,
            inning1_runs=away1["runs"],
            inning1_hits=away1["hits"],
            gameId=gameId,
            game_date=game_date,
            game=game,
            bpf=bpf,
        )

        new_games = pd.DataFrame.from_records(away_rows + home_rows)
        new_games[PITCH_COLUMNS] = pitch_columns(game, new_games["playerId"]).to_numpy()
        self._enrich_team_markets(new_games, date_col="gameDate", team_col="team")
        self.gamelog = pd.concat([self.gamelog, new_games], ignore_index=True)

        home_adj = self._bullpen_adj(home_bullpen, bpf)
        away_adj = self._bullpen_adj(away_bullpen, bpf)
        teams = [
            self._team_row(
                homeTeam,
                awayTeam,
                gameId,
                game_date,
                boxscore,
                bpf,
                home_bullpen,
                home_adj,
                me="home",
                opp="away",
            ),
            self._team_row(
                awayTeam,
                homeTeam,
                gameId,
                game_date,
                boxscore,
                bpf,
                away_bullpen,
                away_adj,
                me="away",
                opp="home",
            ),
        ]
        self.teamlog = pd.concat(
            [self.teamlog, pd.DataFrame.from_records(teams)], ignore_index=True
        )

    def _team_player_rows(
        self,
        players,
        *,
        side,
        team,
        opponent,
        opp_pitcher,
        opp_pitcher_id,
        opp_pitcher_hand,
        starting_pitcher_id,
        inning1_runs,
        inning1_hits,
        gameId,
        game_date,
        game,
        bpf,
    ):
        """Build the per-player gamelog rows for one team and tally its bullpen.

        Returns ``(rows, bullpen)``; the away and home calls are identical apart
        from the team-context arguments threaded through here.
        """
        is_home = side == "home"
        rows = []
        bullpen = dict.fromkeys(
            [
                "pitches thrown",
                "pitcher strikeouts",
                "pitching outs",
                "batters faced",
                "walks allowed",
                "hits allowed",
                "home runs allowed",
                "runs allowed",
            ],
            0,
        )
        for v in players.values():
            if v["person"]["id"] == starting_pitcher_id or v.get("battingOrder"):
                n = self._player_game_row(
                    v,
                    gameId=gameId,
                    game_date=game_date,
                    team=team,
                    opponent=opponent,
                    opp_pitcher=opp_pitcher,
                    opp_pitcher_id=opp_pitcher_id,
                    opp_pitcher_hand=opp_pitcher_hand,
                    is_home=is_home,
                    starting_pitcher_id=starting_pitcher_id,
                    inning1_runs=inning1_runs,
                    inning1_hits=inning1_hits,
                )
                bat_side = 0
                if n["starting batter"]:
                    bat_side = self._resolve_bat_side(n, game, side)
                    if bat_side is None:
                        continue
                adj = self._park_adjusted(n, v, bpf)
                bip = (
                    n["atBats"]
                    - n["batter strikeouts"]
                    - n["home runs"]
                    - v["stats"]["batting"].get("sacFlies", 0)
                )
                n.update(self._pitching_rates(n, adj))
                n.update(self._batting_rates(n, adj, bip, bat_side, bpf))
                rows.append(n)
            elif v.get("position", {}).get("type", "") == "Pitcher":
                self._accumulate_bullpen(bullpen, v)
        return rows, bullpen

    @staticmethod
    def _player_game_row(
        v,
        *,
        gameId,
        game_date,
        team,
        opponent,
        opp_pitcher,
        opp_pitcher_id,
        opp_pitcher_hand,
        is_home,
        starting_pitcher_id,
        inning1_runs,
        inning1_hits,
    ):
        """Base gamelog row (batting + pitching counting stats) for one player."""
        bat = v["stats"]["batting"]
        pit = v["stats"]["pitching"]
        ip_whole = int(pit.get("inningsPitched", "0.0").split(".")[0])
        ip_frac = int(pit.get("inningsPitched", "0.0").split(".")[1])
        is_sp = v["person"]["id"] == starting_pitcher_id
        return {
            "gameId": gameId,
            "gameDate": game_date,
            "playerId": v["person"]["id"],
            "playerName": remove_accents(v["person"]["fullName"]),
            "position": v.get("position", {"abbreviation": ""})["abbreviation"],
            "team": team,
            "opponent": opponent,
            "opponent pitcher": opp_pitcher,
            "opponent pitcher id": opp_pitcher_id,
            "opponent pitcher hand": opp_pitcher_hand,
            "home": is_home,
            "starting pitcher": is_sp,
            "starting batter": int(v.get("battingOrder", "001")[2]) == 0,
            "battingOrder": int(v.get("battingOrder", "000")[0]),
            "hits": bat.get("hits", 0),
            "total bases": bat.get("hits", 0)
            + bat.get("doubles", 0)
            + 2 * bat.get("triples", 0)
            + 3 * bat.get("homeRuns", 0),
            "singles": bat.get("hits", 0)
            - bat.get("doubles", 0)
            - bat.get("triples", 0)
            - bat.get("homeRuns", 0),
            "doubles": bat.get("doubles", 0),
            "triples": bat.get("triples", 0),
            "home runs": bat.get("homeRuns", 0),
            "batter strikeouts": bat.get("strikeOuts", 0),
            "runs": bat.get("runs", 0),
            "rbi": bat.get("rbi", 0),
            "hits+runs+rbi": bat.get("hits", 0) + bat.get("runs", 0) + bat.get("rbi", 0),
            "walks": bat.get("baseOnBalls", 0) + bat.get("hitByPitch", 0),
            "stolen bases": bat.get("stolenBases", 0),
            "atBats": bat.get("atBats", 0),
            "plateAppearances": bat.get("plateAppearances", 0),
            "pitcher strikeouts": pit.get("strikeOuts", 0),
            "pitcher win": pit.get("wins", 0),
            "walks allowed": pit.get("baseOnBalls", 0) + pit.get("hitByPitch", 0),
            "pitches thrown": pit.get("numberOfPitches", 0),
            "runs allowed": pit.get("runs", 0),
            "hits allowed": pit.get("hits", 0),
            "home runs allowed": pit.get("homeRuns", 0),
            "pitching outs": 3 * ip_whole + ip_frac,
            "batters faced": pit.get("battersFaced", 0),
            "1st inning runs allowed": inning1_runs if is_sp else 0,
            "1st inning hits allowed": inning1_hits if is_sp else 0,
            "hitter fantasy score": 3 * bat.get("hits", 0)
            + 2 * bat.get("doubles", 0)
            + 5 * bat.get("triples", 0)
            + 7 * bat.get("homeRuns", 0)
            + 2 * bat.get("runs", 0)
            + 2 * bat.get("rbi", 0)
            + 2 * bat.get("baseOnBalls", 0)
            + 2 * bat.get("hitByPitch", 0)
            + 5 * bat.get("stolenBases", 0),
            "pitcher fantasy score": 6 * pit.get("wins", 0)
            + 3 * pit.get("strikeOuts", 0)
            - 3 * pit.get("earnedRuns", 0)
            + 3 * ip_whole
            + ip_frac
            + (4 if ip_whole > 5 and pit.get("earnedRuns", 0) < 4 else 0),
            "hitter fantasy points underdog": 3 * bat.get("hits", 0)
            + 3 * bat.get("doubles", 0)
            + 5 * bat.get("triples", 0)
            + 7 * bat.get("homeRuns", 0)
            + 2 * bat.get("runs", 0)
            + 2 * bat.get("rbi", 0)
            + 3 * bat.get("baseOnBalls", 0)
            + 3 * bat.get("hitByPitch", 0)
            + 4 * bat.get("stolenBases", 0),
            "pitcher fantasy points underdog": 5 * pit.get("wins", 0)
            + 3 * pit.get("strikeOuts", 0)
            - 3 * pit.get("earnedRuns", 0)
            + 3 * ip_whole
            + (5 if ip_whole > 5 and pit.get("earnedRuns", 0) < 4 else 0),
            "hitter fantasy points parlay": 3 * bat.get("hits", 0)
            + 3 * bat.get("doubles", 0)
            + 6 * bat.get("triples", 0)
            + 9 * bat.get("homeRuns", 0)
            + 3 * bat.get("runs", 0)
            + 3 * bat.get("rbi", 0)
            + 3 * bat.get("baseOnBalls", 0)
            + 3 * bat.get("hitByPitch", 0)
            + 6 * bat.get("stolenBases", 0),
            "pitcher fantasy points parlay": 6 * pit.get("wins", 0)
            + 3 * pit.get("strikeOuts", 0)
            - 3 * pit.get("earnedRuns", 0)
            + 3 * ip_whole
            + ip_frac,
        }

    def _resolve_pitcher_hand(self, pid, name, game, side):
        """Throwing hand for a starting pitcher, caching it on ``self.players``.

        Returns ``None`` when the pitcher is absent from the feed's lineup, which
        signals ``parse_game`` to skip the whole game (the box score is unusable).
        """
        if pid in self.players and "throws" in self.players[pid]:
            return self.players[pid]["throws"]
        if str(pid) not in game[f"{side}_pitchers"]:
            return None
        hand = game[f"{side}_pitchers"][str(pid)][0]["p_throws"]
        if pid not in self.players:
            self.players[pid] = {"name": name, "throws": hand}
        else:
            self.players[pid]["throws"] = hand
        return hand

    def _resolve_bat_side(self, n, game, side):
        """Batting side for a starting batter, caching it on ``self.players``.

        Returns ``None`` when the batter is absent from the feed's lineup, which
        signals the caller to skip that player's row.
        """
        pid = n["playerId"]
        if pid in self.players and "bats" in self.players[pid]:
            return self.players[pid]["bats"]
        if str(pid) not in game[f"{side}_batters"]:
            return None
        bat_side = game[f"{side}_batters"][str(pid)][0]["stand"]
        if pid not in self.players:
            self.players[pid] = {"name": n["playerName"], "bats": bat_side}
        else:
            self.players[pid]["bats"] = bat_side
        return bat_side

    @staticmethod
    def _park_adjusted(n, v, bpf):
        """Park-factor-normalized counting stats used by the rate metrics."""
        bat = v["stats"]["batting"]
        return {
            "R": n["runs"] / bpf["R"],
            "RBI": n["rbi"] / bpf["R"],
            "H": n["hits"] / bpf["H"],
            "1B": n["singles"] / bpf["1B"],
            "2B": bat.get("doubles", 0) / bpf["2B"],
            "3B": bat.get("triples", 0) / bpf["3B"],
            "HR": n["home runs"] / bpf["HR"],
            "W": n["walks"] / bpf["BB"],
            "SO": n["batter strikeouts"] / bpf["K"],
            "RA": n["runs allowed"] / bpf["R"],
            "HA": n["hits allowed"] / bpf["H"],
            "HRA": n["home runs allowed"] / bpf["HR"],
            "BB": n["walks allowed"] / bpf["BB"],
            "K": n["pitcher strikeouts"] / bpf["K"],
        }

    @staticmethod
    def _pitching_rates(n, adj):
        sp_outs = n["starting pitcher"] and n["pitching outs"]
        return {
            "FIP": (
                3 * (13 * adj["HRA"] + 3 * adj["BB"] - 2 * adj["K"]) / n["pitching outs"]
                + _FIP_CONSTANT
            )
            if sp_outs
            else 0,
            "WHIP": (3 * (adj["BB"] + adj["HA"]) / n["pitching outs"]) if sp_outs else 0,
            "ERA": (9 * adj["RA"] / n["pitching outs"]) if sp_outs else 0,
            "K9": (27 * adj["K"] / n["pitching outs"]) if sp_outs else 0,
            "BB9": (27 * adj["BB"] / n["pitching outs"]) if sp_outs else 0,
            "PA9": (27 * n["batters faced"] / n["pitching outs"]) if sp_outs else 0,
            "IP": (n["pitching outs"] / 3) if n["starting pitcher"] else 0,
        }

    @staticmethod
    def _batting_rates(n, adj, bip, bat_side, bpf):
        has_ab = n["atBats"] > 0
        return {
            "OBP": ((n["hits"] + n["walks"]) / n["atBats"] / bpf["OBP"]) if has_ab else 0,
            "AVG": (n["hits"] / n["atBats"]) if has_ab else 0,
            "SLG": (n["total bases"] / n["atBats"]) if has_ab else 0,
            "PASO": (n["plateAppearances"] / adj["SO"])
            if (n["starting batter"] and adj["SO"])
            else n["plateAppearances"],
            "BABIP": ((n["hits"] - n["home runs"]) / bip) if (n["starting batter"] and bip) else 0,
            "batSide": bat_side if n["starting batter"] else 0,
        }

    @staticmethod
    def _accumulate_bullpen(bullpen, v):
        pit = v["stats"]["pitching"]
        bullpen["pitches thrown"] += pit.get("numberOfPitches", 0)
        bullpen["pitcher strikeouts"] += pit.get("strikeOuts", 0)
        bullpen["pitching outs"] += 3 * int(pit.get("inningsPitched", "0.0").split(".")[0]) + int(
            pit.get("inningsPitched", "0.0").split(".")[1]
        )
        bullpen["batters faced"] += pit.get("battersFaced", 0)
        bullpen["walks allowed"] += pit.get("baseOnBalls", 0) + pit.get("hitByPitch", 0)
        bullpen["hits allowed"] += pit.get("hits", 0)
        bullpen["home runs allowed"] += pit.get("homeRuns", 0)
        bullpen["runs allowed"] += pit.get("runs", 0)

    @staticmethod
    def _bullpen_adj(bullpen, bpf):
        return {
            "RA": bullpen["runs allowed"] / bpf["R"],
            "HA": bullpen["hits allowed"] / bpf["H"],
            "HRA": bullpen["home runs allowed"] / bpf["HR"],
            "BB": bullpen["walks allowed"] / bpf["BB"],
            "K": bullpen["pitcher strikeouts"] / bpf["K"],
        }

    @staticmethod
    def _team_row(
        team, opponent, gameId, game_date, boxscore, bpf, bullpen, bullpen_adj, *, me, opp
    ):
        """One team-level teamlog row; ``me``/``opp`` select the box-score side."""
        me_bat = boxscore["teams"][me]["teamStats"]["batting"]
        opp_bat = boxscore["teams"][opp]["teamStats"]["batting"]
        me_errors = boxscore["teams"][me]["teamStats"]["fielding"]["errors"]
        outs = bullpen["pitching outs"]
        return {
            "team": team,
            "opponent": opponent,
            "gameId": gameId,
            "gameDate": game_date,
            "WL": "W" if float(me_bat["runs"]) > float(opp_bat["runs"]) else "L",
            "runs": float(me_bat["runs"]),
            "OBP": float(me_bat["obp"]) / bpf["OBP"],
            "AVG": float(me_bat["avg"]),
            "SLG": float(me_bat["slg"]),
            "PASO": (me_bat["plateAppearances"] / me_bat["strikeOuts"])
            if me_bat["strikeOuts"]
            else me_bat["plateAppearances"],
            "BABIP": (me_bat["hits"] - me_bat["homeRuns"])
            / (me_bat["atBats"] - me_bat["strikeOuts"] - me_bat["homeRuns"] - me_bat["sacFlies"]),
            "DER": 1
            - (
                (opp_bat["hits"] + me_errors - opp_bat["homeRuns"])
                / (
                    opp_bat["plateAppearances"]
                    - opp_bat["baseOnBalls"]
                    - opp_bat["hitByPitch"]
                    - opp_bat["homeRuns"]
                    - opp_bat["strikeOuts"]
                )
            ),
            "FIP": (
                3 * (13 * bullpen_adj["HRA"] + 3 * bullpen_adj["BB"] - 2 * bullpen_adj["K"]) / outs
                + _FIP_CONSTANT
            )
            if outs
            else 0,
            "WHIP": (3 * (bullpen_adj["BB"] + bullpen_adj["HA"]) / outs) if outs else 0,
            "ERA": (9 * bullpen_adj["RA"] / outs) if outs else 0,
            "K9": (27 * bullpen_adj["K"] / outs) if outs else 0,
            "BB9": (27 * bullpen_adj["BB"] / outs) if outs else 0,
            "IP": outs / 3,
            "PA9": (27 * bullpen["batters faced"] / outs) if outs else 0,
        }

    def load(self):
        """Read the MLB gamelog bundle and the auxiliary park-factor / comp tables.

        Calls :meth:`Stats.load` first to populate ``gamelog`` / ``teamlog`` /
        ``players`` from the standard per-league artifact directory, then layers
        on the MLB-specific extras: the static park-factor lookup and the
        baseballsavant affinity CSVs that seed ``self.comps``. Other leagues
        compute their comps from rolling z-scored profiles; MLB inherits a
        fixed match-score table written by :meth:`update_player_comps`, so this
        loader is responsible for materializing it into the in-memory mapping.
        """
        super().load()

        filepath = pkg_resources.files(data) / "config" / "park_factor.json"
        if os.path.isfile(filepath):
            with open(filepath) as infile:
                self.park_factors = json.load(infile)

        self.comps["pitchers"] = self._load_affinity_csv("affinity_pitchersBySHV_matchScores.csv")
        self.comps["hitters"] = self._load_affinity_csv(
            "affinity_hittersByHittingProfile_matchScores.csv"
        )

    def _load_affinity_csv(self, filename):
        """Reshape a baseballsavant affinity match-score CSV into discretized comps.

        Returns ``{pid: {"comps": [pid, ...], "distances": [float, ...]}}`` with
        comps ordered closest-first (``distance = 1 - match_score``), keeping only
        same-handedness pairs at or above the match-score threshold. This is the
        same ``{"comps", "distances"}`` shape the other leagues' KNN comps carry,
        even though MLB's affinities come from a static Statcast table rather than
        a fitted BallTree.
        """
        filepath = pkg_resources.files(data) / "player_data" / "MLB" / filename
        if not os.path.isfile(filepath):
            return {}
        df = pd.read_csv(filepath)
        df = df.loc[
            (df.key1.str[-1] == df.key2.str[-1]) & (df.match_score >= _COMP_MATCH_SCORE_THRESHOLD)
        ]
        df = df.assign(
            pid=df.key1.str[:-2].astype(int),
            comp=df.key2.str[:-2].astype(int),
            distance=1 - df.match_score,
        ).sort_values("distance")
        return {
            pid: {"comps": grp.comp.to_list(), "distances": grp.distance.to_list()}
            for pid, grp in df.groupby("pid", sort=False)
        }

    def update_player_comps(self) -> None:
        """Refresh the Savant affinity CSVs, keeping the cached copy on a bot-block."""
        for filename in (
            "affinity_hittersByHittingProfile_matchScores.csv",
            "affinity_pitchersBySHV_matchScores.csv",
        ):
            df = scraper.get_csv(f"https://baseballsavant.mlb.com/app/affinity/{filename}")
            if not df.empty:
                df.to_csv(pkg_resources.files(data) / "player_data/MLB" / filename, index=False)

    def _update(self):
        """Fetch and append new MLB game logs, then trim to the rolling 4-year window.

        Queries a 60-day schedule window starting from the last logged date (or
        season start if the gamelog is empty) and ending no later than the last day
        of the schedule lookahead, parses each game whose box score is final, and
        writes the updated gamelog/teamlog/players bundle to disk.
        """
        today = datetime.today().date()
        if self.gamelog.empty:
            next_day = self.season_start
        else:
            next_day = pd.to_datetime(self.gamelog.gameDate).max().date()
        next_day = max(next_day, self.season_start)
        next_day = min(next_day, today)
        end_date = next_day + timedelta(days=_UPDATE_SPAN_DAYS)
        end_date = min(end_date, today + timedelta(days=SCHEDULE_LOOKAHEAD_DAYS - 1))
        mlb_games = mlb.schedule(
            start_date=next_day.strftime("%Y-%m-%d"), end_date=end_date.strftime("%Y-%m-%d")
        )
        mlb_teams = mlb.get("teams", {"sportId": MLB_SPORT_ID})
        self.upcoming_games, self.upcoming_games_by_date = build_mlb_upcoming_games(
            mlb_games, mlb_teams, today
        )
        self._refresh_handedness()

        prev_game_ids = [] if self.gamelog.empty else self.gamelog.gameId.unique()
        mlb_game_ids = mlb_final_game_ids(mlb_games, prev_game_ids)

        for id in tqdm(mlb_game_ids, desc="Getting MLB Stats"):
            self.parse_game(id)

        game_type_map = {g["game_id"]: g["game_type"] for g in mlb_games}
        for log_name in ("gamelog", "teamlog"):
            log = getattr(self, log_name)
            stamped = log["gameId"].map(game_type_map)
            if "game type" in log:
                stamped = stamped.fillna(log["game type"])
            log["game type"] = stamped

        self._trim_old_games(today)

        if self._full_clean_due():
            self.gamelog["playerName"] = self.gamelog["playerName"].apply(remove_accents)
            self._enrich_team_markets(self.gamelog, date_col="gameDate", team_col="team")

        write_gamelog("mlb", self.gamelog, self.teamlog, self.players)

    def _refresh_handedness(self):
        """Overwrite registry ``bats`` / ``throws`` from MLB's people feed.

        ``_resolve_bat_side`` learns a side from a player's first observed plate
        appearance and never revisits it, which freezes every switch hitter on
        whichever box he happened to stand in first -- the registry carried zero
        "S" before this ran. The people feed is authoritative and keyed by the
        same numeric player id, so existing entries are corrected in place.

        Correct, never add: an absent key is the resolvers' cache-miss signal, and
        both of them answer a miss with ``None`` to skip an unusable box score.
        Filling a key they have never seen would silently retire that guard, so a
        value is only overwritten where one already exists. Feed-only ids are not
        added and ``name`` is never touched either: registry names are the
        unaccented spelling downstream matches offers by ("Jose Ramirez"), while
        the feed returns the accented one.

        This runs in ``_update``'s prelude beside the other hard-failing feed
        calls rather than next to the write, so a people-feed outage cannot
        discard a parse loop that already ran; the cost is that a player first
        seen this run keeps his box-score value until the next cycle. The season
        is ``season_start.year`` because :meth:`Stats.update`'s season gate and
        opener adoption hold ``season_start`` on the season being fetched; a
        forced replay of an older window asks for the hand-set constant's season
        instead, which is harmless because handedness is career-stable.
        """
        feed = mlb.get(
            "sports_players",
            {
                "sportId": MLB_SPORT_ID,
                "season": self.season_start.year,
                "fields": "people,id,batSide,code,pitchHand",
            },
        )
        for person in feed["people"]:
            entry = self.players.get(person["id"])
            if entry is None:
                continue
            if "bats" in entry and "batSide" in person:
                entry["bats"] = person["batSide"]["code"]
            if "throws" in entry and "pitchHand" in person:
                entry["throws"] = person["pitchHand"]["code"]

    def _trim_old_games(self, today):
        four_years_ago = today - timedelta(days=GAMELOG_RETENTION_DAYS)
        self.gamelog = self.gamelog[
            self.gamelog["gameDate"].apply(
                lambda x: four_years_ago <= datetime.strptime(x, "%Y-%m-%d").date() <= today
            )
        ]
        self.gamelog = self.gamelog[~self.gamelog["opponent"].isin(["AL", "NL"])]
        self.teamlog = self.teamlog[
            self.teamlog["gameDate"].apply(
                lambda x: four_years_ago <= datetime.strptime(x, "%Y-%m-%d").date() <= today
            )
        ]
        self.gamelog.drop_duplicates(subset=["gameId", "playerId"], keep="last", inplace=True)
        self.teamlog.drop_duplicates(subset=["gameId", "team"], keep="last", inplace=True)

    def _playoff_flag(self, stats, date, games):
        """Flag postseason games from the stamped ``game type`` (historical) or the ``Playoff``
        bool of each player's own game in ``games`` (upcoming). MLB game IDs carry no
        season-type code, so the type is stamped at fetch; rows logged before the
        column existed (pre-backfill) carry no type and read as regular (0).
        """
        if date < datetime.today().date():
            todays = (
                self.gamelog.loc[pd.to_datetime(self.gamelog["gameDate"]).dt.date == date]
                .drop_duplicates("playerName")
                .set_index("playerName")
            )
            if "game type" in todays:
                playoff = todays["game type"].reindex(stats.index).isin(MLB_POSTSEASON_GAME_TYPES)
            else:
                playoff = pd.Series(False, index=stats.index)
        else:
            playoff = pd.Series({p: bool(games[p].get("Playoff")) for p in stats.index})
        stats["Playoff"] = playoff.astype(int)

    def _playoff_teamlog(self):
        """MLB game IDs carry no season-type code, so scope the series teamlog by the
        stamped ``game type``. Empty until the historical backfill stamps it.
        """
        if "game type" not in self.teamlog:
            return self.teamlog.iloc[0:0]
        return self.teamlog.loc[self.teamlog["game type"].isin(MLB_POSTSEASON_GAME_TYPES)]

    def _series_games_to_win(self, playoff_teamlog, team, opp, date, game):
        """Wins to clinch by MLB postseason round (Wild Card best-of-3 .. World Series
        best-of-7). The round is the matchup's ``game type`` -- read from the realized
        teamlog row (historical) or ``game``, the matchup's own schedule entry (upcoming).
        """
        date_col = self.log_strings["date"]
        tl_dates = pd.to_datetime(playoff_teamlog[date_col]).dt.date
        this_game = playoff_teamlog.loc[
            (playoff_teamlog[self.log_strings["team"]] == team)
            & (playoff_teamlog[self.log_strings["opponent"]] == opp)
            & (tl_dates == date)
        ]
        game_type = this_game["game type"].iloc[0] if not this_game.empty else game.get("game type")
        return _MLB_SERIES_GAMES_TO_WIN.get(game_type, _MLB_DEFAULT_SERIES_WINS)

    def profile_market(self, market, date=None):
        date = self._begin_profile_market(market, date)
        if date is None:
            return

        self.pitcherProfile = pd.DataFrame(columns=["z", "home", "moneyline gain", "totals gain"])

        # Filter non-starting pitchers or non-starting batters depending on the market
        if is_mlb_pitcher_market(market):
            gamelog = self.short_gamelog[self.short_gamelog["starting pitcher"]].copy()
        else:
            gamelog = self.short_gamelog[self.short_gamelog["starting batter"]].copy()

        # Filter players with at least 2 entries
        playerGroups = (
            gamelog.groupby("playerName")
            .filter(
                lambda x: (
                    (x[market].clip(0, 1).mean() > MIN_PARTICIPATION_RATE) & (x[market].count() > 1)
                )
            )
            .groupby("playerName")
        )

        defenseGroups = gamelog.groupby(["opponent", "gameId"])
        defenseGames = defenseGroups[[market, self.log_strings["home"], "moneyline", "totals"]].agg(
            {
                market: "sum",
                self.log_strings["home"]: lambda x: np.mean(x) > 0.5,
                "moneyline": "mean",
                "totals": "mean",
            }
        )
        defenseGroups = defenseGames.groupby("opponent")

        pitcherGroups = gamelog.groupby(["opponent pitcher", "gameId"])
        pitcherGames = pitcherGroups[[market, self.log_strings["home"], "moneyline", "totals"]].agg(
            {
                market: "sum",
                self.log_strings["home"]: lambda x: np.mean(x) > 0.5,
                "moneyline": "mean",
                "totals": "mean",
            }
        )
        pitcherGroups = (
            pitcherGames.groupby("opponent pitcher")
            .filter(lambda x: x[market].count() > 1)
            .groupby("opponent pitcher")
        )

        # Compute league average
        leagueavg = playerGroups[market].mean().mean()
        leaguestd = playerGroups[market].mean().std()
        if np.isnan(leagueavg) or np.isnan(leaguestd):
            return

        # A group whose market mean is 0 divides by it, and one whose moneyline or total never
        # moves has no slope to fit. Both leave NaN, which the fillna below reads as 0.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", np.RankWarning)
            self.playerProfile[["z", "home", "moneyline gain", "totals gain"]] = 0
            self.playerProfile["z"] = (playerGroups[market].mean() - leagueavg).div(leaguestd)
            self.playerProfile["home"] = (
                playerGroups.apply(
                    lambda x: x.loc[x["home"], market].mean() / x[market].mean(),
                    include_groups=False,
                )
                - 1
            )

            leagueavg = defenseGroups[market].mean().mean()
            leaguestd = defenseGroups[market].mean().std()
            self.defenseProfile[["avg", "z", "home", "moneyline gain", "totals gain"]] = 0
            self.defenseProfile["avg"] = defenseGroups[market].mean().div(leagueavg) - 1
            self.defenseProfile["z"] = (defenseGroups[market].mean() - leagueavg).div(leaguestd)
            self.defenseProfile["home"] = (
                defenseGroups.apply(
                    lambda x: x.loc[x["home"] == 1, market].mean() / x[market].mean()
                )
                - 1
            )

            leagueavg = pitcherGroups[market].mean().mean()
            leaguestd = pitcherGroups[market].mean().std()
            self.pitcherProfile[["avg", "z", "home", "moneyline gain", "totals gain"]] = 0
            self.pitcherProfile["avg"] = pitcherGroups[market].mean().div(leagueavg) - 1
            self.pitcherProfile["z"] = (pitcherGroups[market].mean() - leagueavg).div(leaguestd)
            self.pitcherProfile["home"] = (
                pitcherGroups.apply(
                    lambda x: x.loc[x["home"] == 1, market].mean() / x[market].mean()
                )
                - 1
            )

            self.playerProfile["moneyline gain"] = playerGroups.apply(
                lambda x: np.polyfit(
                    x.moneyline.fillna(0.5).values.astype(float) / 0.5
                    - x.moneyline.fillna(0.5).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0],
                include_groups=False,
            )

            self.playerProfile["totals gain"] = playerGroups.apply(
                lambda x: np.polyfit(
                    x.totals.fillna(self.default_total).values.astype(float) / self.default_total
                    - x.totals.fillna(self.default_total).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0],
                include_groups=False,
            )

            self.defenseProfile["moneyline gain"] = defenseGroups.apply(
                lambda x: np.polyfit(
                    x.moneyline.fillna(0.5).values.astype(float) / 0.5
                    - x.moneyline.fillna(0.5).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0]
            )

            self.defenseProfile["totals gain"] = defenseGroups.apply(
                lambda x: np.polyfit(
                    x.totals.fillna(self.default_total).values.astype(float) / self.default_total
                    - x.totals.fillna(self.default_total).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0]
            )

            self.pitcherProfile["moneyline gain"] = pitcherGroups.apply(
                lambda x: np.polyfit(
                    x.moneyline.fillna(0.5).values.astype(float) / 0.5
                    - x.moneyline.fillna(0.5).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0]
            )

            self.pitcherProfile["totals gain"] = pitcherGroups.apply(
                lambda x: np.polyfit(
                    x.totals.fillna(self.default_total).values.astype(float) / self.default_total
                    - x.totals.fillna(self.default_total).mean(),
                    x[market].values / x[market].mean() - 1,
                    1,
                )[0]
            )

        if not is_mlb_pitcher_market(market):
            self.pitcherProfile = self.pitcherProfile.join(
                self.playerProfile[self.stat_types["pitching"]]
            )

        self.defenseProfile.fillna(0.0, inplace=True)
        self.pitcherProfile.fillna(0.0, inplace=True)
        self.teamProfile.fillna(0.0, inplace=True)
        self.playerProfile.fillna(0.0, inplace=True)

    def get_volume_stats(self, offers, date, pitcher=False):
        if not pitcher:
            self._project_plate_appearances(offers, date)
            return
        load_volume_model_params(self, offers, "pitches thrown", date)

    def _training_dependency_markets(self, target_market: str) -> tuple[str, ...]:
        """Hitter cells use structural plate appearances, not the pitch-count model."""
        if target_market in self.volume_stats or not is_mlb_pitcher_market(target_market):
            return ()
        return tuple(self.volume_stats)

    def _project_plate_appearances(self, offers, date):
        """Structural batting-order plate-appearance projection (no trained model).

        ``get_depth`` resolves each hitter's slot into ``playerProfile["depth"]``
        (actual for settled games, posted-lineup or modal slot upcoming). This maps
        that slot through the measured home/away PA curve, scales by a bounded
        per-team offense multiplier, and writes ``proj plateAppearances mean/std``
        into ``playerProfile`` -- the same contract the pitcher volume model produces.
        """
        self.get_depth(offers, date)
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d").date()
        profile = self.playerProfile

        # playerProfile["team"] is the fillna(0) sentinel at projection time; the live
        # team assignment lives in the offers, so key team/home lookups off them.
        records = offers if isinstance(offers, list) else list(offers.values())
        team_of = {r["Player"]: r["Team"] for r in records}

        if date < datetime.today().date():
            day = self.gamelog[pd.to_datetime(self.gamelog["gameDate"]).dt.date == date]
            home_map = day.drop_duplicates("playerName").set_index("playerName")["home"].to_dict()
        else:
            home_map = {
                r["Player"]: self.upcoming_game(r["Team"], r["Date"]).get("Home") for r in records
            }

        teams = set(team_of.values())
        adjustment = self._mlb_offense_adjustment(teams, offers, date, home_map)

        means, stds = {}, {}
        for player in profile.index:
            raw = profile.at[player, "depth"]
            slot = int(raw) if pd.notna(raw) and 1 <= raw <= 9 else 0
            if slot == 0:
                means[player] = SLOT_PA_LEAGUE_AVG
                stds[player] = SLOT_STD_UNKNOWN
                continue
            is_home = home_map.get(player)
            curve = SLOT_PA_ALL if is_home is None else SLOT_PA_HOME if is_home else SLOT_PA_AWAY
            means[player] = curve[slot - 1] * adjustment.get(team_of.get(player), 1.0)
            stds[player] = SLOT_STD[slot - 1]

        profile["proj plateAppearances mean"] = pd.Series(means)
        profile["proj plateAppearances std"] = pd.Series(stds)
        profile.fillna(
            {
                "proj plateAppearances mean": SLOT_PA_LEAGUE_AVG,
                "proj plateAppearances std": SLOT_STD_UNKNOWN,
            },
            inplace=True,
        )

    def _mlb_offense_adjustment(self, teams, offers, date, home_map):
        """Bounded per-team PA multiplier (nominal 1.0).

        Blends an OBP-driven factor (team on-base talent x opposing-starter
        OBP-allowed x park) with a market anchor (book-implied team runs), then
        clips to +/-8%. A team missing OBP history falls back to the market factor
        alone; an unquoted game yields a neutral market factor via the archive default.
        """
        records = offers if isinstance(offers, list) else list(offers.values())

        if date < datetime.today().date():
            day = self.gamelog[pd.to_datetime(self.gamelog["gameDate"]).dt.date == date]
            starter_of = {}
            for team in teams:
                named = day.loc[day[self.log_strings["team"]] == team, "opponent pitcher"]
                starter_of[team] = named.mode().iloc[0] if not named.mode().empty else None
        else:
            # A team gets one multiplier, so its starter, opponent and park side have to
            # be one game's: the earliest its players are offered on.
            records = earliest_last(records)
            starter_of = {
                r["Team"]: self.upcoming_game(r["Team"], r["Date"]).get("Opponent Pitcher")
                for r in records
            }
        opponent_of = {r["Team"]: r["Opponent"] for r in records}
        home_by_team = {r["Team"]: home_map.get(r["Player"]) for r in records}

        adjustment = {}
        for team in teams:
            obp = self._obp_factor(
                team, opponent_of.get(team), home_by_team.get(team), starter_of.get(team), date
            )
            market = self._market_factor(team, date)
            blended = (
                OBP_ADJ_WEIGHT * obp + MARKET_ADJ_WEIGHT * market if obp is not None else market
            )
            adjustment[team] = float(np.clip(blended, *OFFENSE_ADJ_CLIP))
        return adjustment

    def _obp_factor(self, team, opponent, is_home, opp_starter, date):
        """Expected-OBP PA factor: team talent x park x opposing-starter OBP-allowed.

        Returns ``None`` when the team has no recent OBP so the caller can fall back
        to the market anchor alone.
        """
        if team not in self.teamProfile.index:
            return None
        obp_exp = self.teamProfile.at[team, "OBP"]
        park_team = team if is_home else opponent
        obp_exp *= self.park_factors.get(park_team, {}).get("OBP", 1.0)
        if opp_starter:
            # The gamelog OBP column is ~0 on pitcher rows (it holds the pitcher's own
            # batting), so compute OBP-allowed from the populated counting columns.
            starts = self.gamelog[
                (self.gamelog["playerName"] == opp_starter)
                & self.gamelog["starting pitcher"]
                & (pd.to_datetime(self.gamelog["gameDate"]).dt.date < date)
            ].tail(_TEAM_OBP_WINDOW)
            faced = pd.to_numeric(starts["batters faced"], errors="coerce").sum()
            if faced > 0:
                on_base = (
                    pd.to_numeric(starts["hits allowed"], errors="coerce").sum()
                    + pd.to_numeric(starts["walks allowed"], errors="coerce").sum()
                )
                obp_exp *= (on_base / faced) / LG_AVG_OBP
        obp_exp = min(obp_exp, _OBP_POLE_GUARD)
        return (1 - LG_AVG_OBP) / (1 - obp_exp)

    def _market_factor(self, team, date):
        """Book-implied team runs relative to league average (neutral 1.0 when unquoted)."""
        date_str = date.strftime("%Y-%m-%d") if not isinstance(date, str) else date
        return archive.get_total(self.league, date_str, team) / LG_AVG_TEAM_TOTAL

    def check_combo_markets(self, market, player, date):
        player_games = self.short_gamelog.loc[
            self.short_gamelog[self.log_strings["player"]] == player
        ]
        cv = stat_cv.get(self.league, {}).get(market, 1)
        dist = stat_dist.get(self.league, {}).get(market, "Gamma")
        if not isinstance(date, str):
            date = date.strftime("%Y-%m-%d")
        ev = 0
        if market in combo_props:
            ev = self._combo_market_ev(market, date, player, dist, cv)
        elif "fantasy" in market:
            ev = self._check_mlb_fantasy(market, date, player, dist, cv, player_games)
        return 0 if np.isnan(ev) else ev

    @staticmethod
    def _mlb_fantasy_props(market):
        if "pitcher" in market:
            if "underdog" in market:
                return [
                    ("pitcher win", 5),
                    ("pitcher strikeouts", 3),
                    ("runs allowed", -3),
                    ("pitching outs", 1),
                    ("quality start", 5),
                ]
            return [
                ("pitcher win", 6),
                ("pitcher strikeouts", 3),
                ("runs allowed", -3),
                ("pitching outs", 1),
                ("quality start", 4),
            ]
        if "underdog" in market:
            return [
                ("singles", 3),
                ("doubles", 6),
                ("triples", 8),
                ("home runs", 10),
                ("walks", 3),
                ("rbi", 2),
                ("runs", 2),
                ("stolen bases", 4),
            ]
        return [
            ("singles", 3),
            ("doubles", 5),
            ("triples", 8),
            ("home runs", 10),
            ("walks", 2),
            ("rbi", 2),
            ("runs", 2),
            ("stolen bases", 5),
        ]

    @staticmethod
    def _keep_positive(new, old):
        return new if not np.isnan(new) and new > 0 else old

    @staticmethod
    def _mlb_quality_start_ev(v_outs, v_runs, weight):
        if v_outs <= 0:
            return 0
        std = stat_cv.get("MLB", {}).get("quality start", 1) * v_outs
        p = norm.sf(_QS_MIN_OUTS, v_outs, std) + norm.pdf(_QS_MIN_OUTS, v_outs, std)
        p *= poisson.cdf(_QS_MAX_RUNS, v_runs) if v_runs > 0 else 0.5
        return p * weight

    def _mlb_hits_proportional_ev(self, submarket, date, player, dist, cv, player_games, weight):
        hits_cv = stat_cv.get("MLB", {}).get("hits", 1)
        hits_dist = stat_dist.get("MLB", {}).get("hits", "Gamma")
        v = archive.get_ev("MLB", "hits", date, player)
        subline = archive.get_reference_line("MLB", "hits", date, player)
        # No archived hits market to scale from: a missing hits EV is NaN and would make
        # get_ev invert a NaN under-prob (brentq raises); a 0 line is a degenerate source.
        if np.isnan(v) or subline == 0:
            return 0
        v = get_ev(subline, get_odds(subline, v, hits_dist, cv=hits_cv), cv=cv, dist=dist)
        share = (
            player_games[submarket].sum() / player_games["hits"].sum()
            if player_games["hits"].sum()
            else 0
        )
        return v * share * weight

    def _check_mlb_fantasy(self, market, date, player, dist, cv, player_games):
        ev = 0
        book_odds = False
        v_outs = 0
        v_runs = 0
        for submarket, weight in self._mlb_fantasy_props(market):
            sub_cv = stat_cv.get("MLB", {}).get(submarket, 1)
            sub_dist = stat_dist.get("MLB", {}).get(submarket, "Gamma")
            v = archive.get_ev("MLB", submarket, date, player)
            subline = archive.get_reference_line("MLB", submarket, date, player)
            if submarket == "pitcher win":
                ev += (1 - get_odds(subline, v, sub_dist, cv=sub_cv)) * weight
            elif submarket == "quality start":
                ev += self._mlb_quality_start_ev(v_outs, v_runs, weight)
            elif submarket in _HIT_TYPES and np.isnan(v):
                ev += self._mlb_hits_proportional_ev(
                    submarket, date, player, dist, cv, player_games, weight
                )
            else:
                v = self._convert_to_market_dist(v, subline, sub_cv, sub_dist, dist, cv)
                contribution, from_book = self._fantasy_default_contribution(
                    submarket, weight, v, subline, sub_cv, sub_dist, player_games
                )
                ev += contribution
                book_odds |= from_book

            if submarket == "runs allowed":
                v_runs = self._keep_positive(v, v_runs)
            if submarket == "pitching outs":
                v_outs = self._keep_positive(v, v_outs)

        return ev if book_odds else 0

    def _fantasy_combo_spec(self, market, player):
        """Component-sum spec for the four MLB fantasy markets (brief §8).

        Pure config: the marginal/Bernoulli/quality-start weights read straight
        off the `_mlb_fantasy_props` tables, and all player-dependent work (hit
        shares, the SP-win probability) happens at quote time inside the post
        builder and `_combo_bernoulli_p`.
        """
        if market not in FANTASY_COMBO_MARKETS:
            return None
        props = self._mlb_fantasy_props(market)
        weights = dict(props)
        if "pitcher" in market:
            return ComboSpec(
                marginals=tuple(
                    (sub, float(w))
                    for sub, w in props
                    if sub not in ("pitcher win", "quality start")
                ),
                bernoulli=(("pitcher win", float(weights["pitcher win"])),),
                post_builder=partial(
                    _build_quality_start_post, weight=float(weights["quality start"])
                ),
                analytics=("win_map",),
            )
        return ComboSpec(
            marginals=tuple((sub, float(w)) for sub, w in props if sub not in _HIT_TYPES),
            sampled=("hits",),
            post_builder=partial(_build_hit_split_post, market=market),
            analytics=("hit_shares", "hbp"),
            assumable=_ASSUMABLE_HITTER_COMPONENTS,
        )

    def _combo_bernoulli_p(self, name, player, date):
        """P(pitcher win) for the fantasy spec's Bernoulli component (brief §8b).

        The starter only takes the decision if he completes five innings and
        the bullpen holds, so the raw team moneyline overstates the pitcher
        fantasy mean by ~1 point (measured P(SP win)/P(team win) = 0.585
        overall). Maps the archived team moneyline through the lazily fitted
        logistic, or through the measured bucket-ratio step table when the fit
        is infeasible. NaN when the pitcher's team cannot be resolved, which
        makes the base layer omit the player.
        """
        team = self._pitcher_team(player, date)
        if team is None:
            return np.nan
        p_team = archive.get_moneyline(self.league, date, team)
        if self._sp_win_curve is None:
            self._sp_win_curve = self._fit_sp_win_curve()
        if self._sp_win_curve:
            a, b = self._sp_win_curve
            clipped = np.clip(p_team, _SP_WIN_P_CLIP, 1 - _SP_WIN_P_CLIP)
            return float(expit(a + b * logit(clipped)))
        edges = [edge for edge, _ in SP_WIN_RATIO_BUCKETS]
        return p_team * SP_WIN_RATIO_BUCKETS[bisect_left(edges, p_team)][1]

    def _pitcher_team(self, player, date):
        """Team abbreviation for a pitcher on ``date``.

        A settled date reads the player's gamelog row; otherwise the probable
        starters of ``date``'s own games, then of each team's next game: a pitcher
        offered a day ahead starts a game the next-game map does not hold.
        ``None`` when none of them knows the player.
        """
        if not isinstance(date, str):
            date = date.strftime("%Y-%m-%d")
        rows = self.gamelog[self.gamelog[self.log_strings["player"]] == player]
        day = rows[rows[self.log_strings["date"]].astype(str).str[:10] == date]
        if not day.empty:
            return day.iloc[-1][self.log_strings["team"]]
        on_date = [
            (team, game)
            for (team, game_date), game in self.upcoming_games_by_date.items()
            if game_date == date
        ]
        for team, game in [*on_date, *self.upcoming_games.items()]:
            if game.get("Pitcher") == player:
                # doubleheader entries key as e.g. "NYY2"; the archive stores
                # the bare abbreviation
                return team.rstrip("0123456789")
        return None

    def _fit_sp_win_curve(self):
        """Fit ``logit P(SP win) = a + b * logit P(team win)`` from the gamelog.

        Uses quoted starter rows: ``moneyline`` is the archive-backfilled team
        win probability, with exact 0.5 excluded as the unquoted-game default
        rather than a real pick'em. Returns ``(a, b)``, or ``()`` when the
        gamelog cannot support an honest fit — which routes
        `_combo_bernoulli_p` to SP_WIN_RATIO_BUCKETS.
        """
        log = self.gamelog
        if "moneyline" not in log.columns:
            return ()
        starts = log[log["starting pitcher"]]
        p_team = pd.to_numeric(starts["moneyline"], errors="coerce")
        won = pd.to_numeric(starts["pitcher win"], errors="coerce")
        mask = p_team.notna() & won.notna() & (p_team != 0.5)
        if int(mask.sum()) < _SP_WIN_FIT_MIN_STARTS:
            return ()
        x = logit(np.clip(p_team[mask].to_numpy(float), _SP_WIN_P_CLIP, 1 - _SP_WIN_P_CLIP))
        fit = LogisticRegression(penalty=None).fit(x.reshape(-1, 1), won[mask].to_numpy(float) > 0)
        return float(fit.intercept_[0]), float(fit.coef_[0][0])

    def get_depth(self, offers, date=None):
        if date is None:
            date = datetime.today().date()
        if isinstance(offers, dict):
            players = list(offers.keys())
            teams = {k: v["Team"] for k, v in offers.items()}
        else:
            players = [x["Player"] for x in offers]
            teams = {x["Player"]: x["Team"] for x in offers}

        for player in players.copy():
            if " + " in player.replace(" vs. ", " + "):
                split_players = player.replace(" vs. ", " + ").split(" + ")
                players.append(split_players[0])
                players.append(split_players[1])
                players.remove(player)

                split_teams = teams.pop(player).split("/")
                if len(split_teams) == 1:
                    split_teams = split_teams * 2

                teams[split_players[0]] = split_teams[0]
                teams[split_players[1]] = split_teams[1]

        players = set(players)
        self.base_profile(date)

        if date < datetime.today().date():
            games = self.gamelog.loc[pd.to_datetime(self.gamelog.gameDate).dt.date == date]
            games.index = games["playerName"]
            self.playerProfile["depth"] = games.loc[~games.index.duplicated(), "battingOrder"]
            self.playerProfile.fillna(0, inplace=True)

        else:
            dates = earliest_game_dates(offers)
            depth = {}
            self.lineup_source = {}
            for player in list(players):
                order = self.upcoming_game(teams[player], dates[player]).get("Batting Order", [])

                if player in order:
                    depth[player] = order.index(player) + 1
                    self.lineup_source[player] = "posted"
                else:
                    mode = self.short_gamelog.loc[
                        self.short_gamelog["playerName"] == player, "battingOrder"
                    ].mode()
                    if mode.empty:
                        continue

                    depth[player] = int(mode.iloc[-1])
                    self.lineup_source[player] = "fallback"

            self.playerProfile["depth"] = depth
