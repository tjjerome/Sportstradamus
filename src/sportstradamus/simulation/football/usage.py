"""What each NFL player and team did in every game, by quarter, from nflverse play-by-play.

The gamelog holds a game's totals. The engine also needs how a player was used (where his
targets came and how deep, his scrambles apart from his designed runs) and a first-half
projection needs each quarter apart, so the play-by-play is summed once here, under the
gamelog's stat names, into the league's period store. The store also holds who took the
field in each game, from nflverse snap counts: the play-by-play names only who touched the
ball, and the gamelog listed nobody else before 2025.
"""

import nflreadpy as nflr
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.helpers.io import LEAGUES_DIR, _atomic_write_parquet, read_parquet_safe
from sportstradamus.helpers.text import BOARD_TEAMS
from sportstradamus.simulation.football import fit
from sportstradamus.simulation.football import situation as sit
from sportstradamus.simulation.football.fit_clock import HALF_NUMBER, clock_class, spot_after

# Play-by-play columns the summary reads beyond ``fit.COLUMNS``.
COLUMNS = [
    *fit.COLUMNS,
    "fixed_drive", "fixed_drive_result", "qb_epa", "cpoe", "wp", "qb_dropback",
    "week", "season_type", "game_date", "qtr", "home_team", "away_team",
    "incomplete_pass", "passing_yards", "pass_touchdown", "first_down_pass", "cp",
    "xyac_mean_yardage", "rush_attempt", "rushing_yards", "rush_touchdown", "qb_kneel",
    "receiving_yards", "fumbled_1_player_id", "xpass", "total_home_score", "total_away_score",
]  # fmt: skip
RED_ZONE = 20
GAME_KEYS = ["game_id", "season", "week", "season_type", "game_date", "qtr"]
# The period store: player rows and team rows per game and quarter, and who took the field.
PERIODLOG_PATH = LEAGUES_DIR / "nfl" / "periodlog.parquet"
PERIOD_SCORES_PATH = LEAGUES_DIR / "nfl" / "period_scores.parquet"
FIELDED_PATH = LEAGUES_DIR / "nfl" / "fielded.parquet"
# The positions the simulation lists, as the snap counts spell them: some backs are HB or FB.
FIELDED_POSITIONS = ("QB", "RB", "HB", "FB", "WR", "TE")
# The first season the store holds: the play tables are fitted on six seasons and a
# player's rates decay inside two.
FIRST_SEASON = 2020


def update(season: int) -> None:
    """Bring the period store up to ``season``: every season it lacks, and ``season`` anew.

    nflverse republishes a season's play-by-play and snap counts as its games are played
    and corrected, so the newest season is read again on every call; an earlier one once.
    """
    paths = (
        PERIODLOG_PATH,
        PERIOD_SCORES_PATH,
        FIELDED_PATH,
        PERIODLOG_PATH.with_name("drive_efficiency.parquet"),
    )
    stored = [read_parquet_safe(path) for path in paths]
    held = set.intersection(*(set(frame["season"]) if len(frame) else set() for frame in stored))
    stale = [year for year in range(FIRST_SEASON, season + 1) if year == season or year not in held]
    known = nflr.load_players().to_pandas().dropna(subset=["pfr_id", "gsis_id"])
    gsis_ids = known.drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    fresh = []
    for year in tqdm(stale, desc="NFL period store", unit="season"):
        plays = nflr.load_pbp(year).select(COLUMNS).to_pandas()
        listed = fielded(nflr.load_snap_counts([year]).to_pandas(), gsis_ids)
        fresh.append((*summarize(plays), listed, drive_efficiency(plays)))
    for path, kept, new in zip(paths, stored, zip(*fresh, strict=True), strict=True):
        earlier = kept[~kept["season"].isin(stale)] if len(kept) else kept
        _atomic_write_parquet(pd.concat([earlier, *new], ignore_index=True), path)


def read_store() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The store's player rows, its team rows and its rows of who took the field."""
    paths = (PERIODLOG_PATH, PERIOD_SCORES_PATH, FIELDED_PATH)
    return tuple(pd.read_parquet(path) for path in paths)


def summarize(pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player rows and team rows per game and quarter.

    Args:
        pbp: nflverse play-by-play in play order, at least ``COLUMNS``.

    Returns:
        The player frame (``player id``, ``team`` and the summed stats per game and quarter)
        and the team frame (``team``, ``opponent``, ``home``, ``points`` and the offense's
        play counts per game and quarter).
    """
    plays = fit.with_next_snap(pbp[COLUMNS])
    plays[["posteam", "defteam", "home_team", "away_team"]] = plays[
        ["posteam", "defteam", "home_team", "away_team"]
    ].replace(BOARD_TEAMS["NFL"])
    snaps = plays[plays["is_snap"]].copy()
    snaps["call"] = fit.snap_calls(snaps)
    players = (
        pd.concat([_passing(snaps), _rushing(snaps), _receiving(snaps), _fumbles(snaps)])
        .groupby([*GAME_KEYS, "team", "player id"], as_index=False)
        .sum()
    )
    return players, _teams(plays, snaps)


def fielded(snap_counts: pd.DataFrame, gsis_ids: pd.Series) -> pd.DataFrame:
    """Who took the field in each game: every quarterback, back, receiver and tight end with a snap.

    A snap on offense or on special teams counts: what tells a player who dressed from one
    who sat is what an inactive list tells a run before the game.

    Args:
        snap_counts: nflverse snap counts, one row per player and game.
        gsis_ids: The play-by-play's player id by Pro Football Reference id.

    Returns:
        ``game_id``, ``season``, ``team`` and ``player id`` per player and game.
    """
    listed = snap_counts[snap_counts["position"].isin(FIELDED_POSITIONS)]
    rows = pd.DataFrame(
        {
            "game_id": listed["game_id"],
            "season": listed["season"],
            "team": listed["team"].replace(BOARD_TEAMS["NFL"]),
            "player id": listed["pfr_player_id"].map(gsis_ids),
        }
    )
    return rows.dropna(subset="player id").drop_duplicates(
        ["game_id", "player id"], ignore_index=True
    )


def _credits(plays: pd.DataFrame, player: str, stats: dict[str, pd.Series]) -> pd.DataFrame:
    """One row per play of ``plays`` crediting its ``player`` column's player with ``stats``."""
    frame = plays[GAME_KEYS].assign(team=plays["posteam"], **{"player id": plays[player]})
    return frame.assign(**{name: value.fillna(0) for name, value in stats.items()})


def _passing(snaps: pd.DataFrame) -> pd.DataFrame:
    thrown = snaps[["complete_pass", "incomplete_pass", "interception"]].sum(axis=1) > 0
    plays = snaps[(thrown | (snaps["sack"] == 1)) & snaps["passer_player_id"].notna()]
    attempt = thrown[plays.index].astype(float)
    aimed = attempt * plays["cp"].notna()
    return _credits(
        plays,
        "passer_player_id",
        {
            "starts": (~plays.duplicated(["game_id", "posteam"])).astype(float),
            "attempts": attempt,
            "completions": plays["complete_pass"],
            "passing yards": plays["passing_yards"],
            "passing tds": plays["pass_touchdown"] * attempt,
            "interceptions": plays["interception"],
            "sacks taken": plays["sack"],
            "passing first downs": plays["first_down_pass"] * attempt,
            "dropbacks": attempt + plays["sack"],
            "aimed attempts": aimed,
            "expected completions": plays["cp"] * aimed,
        },
    )


def _rushing(snaps: pd.DataFrame) -> pd.DataFrame:
    plays = snaps[(snaps["rush_attempt"] == 1) & snaps["rusher_player_id"].notna()]
    scramble = (plays["qb_scramble"] == 1).astype(float)
    kneel = (plays["qb_kneel"] == 1).astype(float)
    designed = 1 - scramble - kneel
    return _credits(
        plays,
        "rusher_player_id",
        {
            "carries": designed + scramble + kneel,
            "rushing yards": plays["rushing_yards"],
            "rushing tds": plays["rush_touchdown"],
            "dropbacks": scramble,
            "scrambles": scramble,
            "scramble yards": plays["rushing_yards"] * scramble,
            "designed carries": designed,
            "designed yards": plays["rushing_yards"] * designed,
            "designed gains": plays["rushing_yards"].clip(lower=0) * designed,
            "red zone carries": designed * (plays["yardline_100"] <= RED_ZONE),
        },
    )


def _receiving(snaps: pd.DataFrame) -> pd.DataFrame:
    thrown = snaps[["complete_pass", "incomplete_pass", "interception"]].sum(axis=1) > 0
    plays = snaps[thrown & snaps["receiver_player_id"].notna()]
    caught = plays["complete_pass"]
    return _credits(
        plays,
        "receiver_player_id",
        {
            "targets": pd.Series(1.0, index=plays.index),
            "receptions": caught,
            "receiving yards": plays["receiving_yards"],
            "receiving tds": plays["pass_touchdown"] * caught,
            "red zone targets": (plays["yardline_100"] <= RED_ZONE).astype(float),
            "depth targets": plays["air_yards"].notna().astype(float),
            "air yards": plays["air_yards"],
            "air gains": plays["air_yards"].clip(lower=0),
            "yards after catch": plays["yards_after_catch"] * caught,
            "expected receptions": plays["cp"],
            "expected yac": plays["xyac_mean_yardage"] * caught,
        },
    )


def _fumbles(snaps: pd.DataFrame) -> pd.DataFrame:
    """Fumbles lost by the passer, runner or receiver of the play."""
    lost = snaps[snaps["fumble_lost"] == 1]
    own = lost[["passer_player_id", "rusher_player_id", "receiver_player_id"]]
    lost = lost[own.eq(lost["fumbled_1_player_id"], axis=0).any(axis=1)]
    return _credits(lost, "fumbled_1_player_id", {"fumbles lost": pd.Series(1.0, index=lost.index)})


def _teams(plays: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Each team's points and its offense's play counts per game and quarter."""
    snaps = snaps[snaps["posteam"].notna()]
    half = snaps["game_half"].map(HALF_NUMBER).to_numpy()
    clock = sit.clock_bucket(half, snaps["half_seconds_remaining"].to_numpy().astype(int))
    left_running = clock_class(snaps)
    running = np.isin(left_running, sit.PACED)
    following = snaps["next_half_seconds_remaining"]
    paced = running & np.isin(clock, sit.UNHURRIED_CLOCKS) & following.notna().to_numpy()
    # What the league took to its next snap in the same spot: a team that leads lets the clock
    # run, and that is the game's doing and not its own pace.
    margin = snaps["score_differential"].to_numpy().astype(int)
    tempo = sit.tempo_cell(margin, clock, spot_after(snaps))
    seconds = (snaps["half_seconds_remaining"] - following).where(paced)
    usual = seconds.groupby(left_running * sit.N_TEMPOS + tempo).transform("mean")
    scrimmage = snaps["call"].isin([sit.PASS, sit.RUN]) & snaps["xpass"].notna()
    offense = (
        snaps[GAME_KEYS]
        .assign(
            team=snaps["posteam"],
            **{
                "dropbacks": (snaps["call"] == sit.PASS).astype(float),
                "designed runs": (snaps["call"] == sit.RUN).astype(float),
                "scrimmage plays": scrimmage.astype(float),
                "expected dropbacks": snaps["xpass"].where(scrimmage, 0.0),
                "paced plays": paced.astype(float),
                "paced seconds": seconds.fillna(0.0),
                "expected paced seconds": usual.where(paced, 0.0),
            },
        )
        .groupby([*GAME_KEYS, "team"], as_index=False)
        .sum()
    )
    scores = plays.groupby(GAME_KEYS, as_index=False).agg(
        home_team=("home_team", "first"),
        away_team=("away_team", "first"),
        home_score=("total_home_score", "max"),
        away_score=("total_away_score", "max"),
    )
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        before = scores.groupby("game_id")[f"{side}_score"].shift(1).fillna(0)
        sides.append(
            scores[GAME_KEYS].assign(
                team=scores[f"{side}_team"],
                opponent=scores[f"{other}_team"],
                home=side == "home",
                points=scores[f"{side}_score"] - before,
            )
        )
    teams = pd.concat(sides).merge(offense, on=[*GAME_KEYS, "team"], how="left")
    return teams.fillna(0.0).sort_values([*GAME_KEYS, "home"], ignore_index=True)


# Omit possessions killed at the half and dropbacks after the outcome is nearly known.
REGULATION = 4
WIN_FLOOR = 0.08


def drive_efficiency(plays: pd.DataFrame) -> pd.DataFrame:
    """Retain drive and passer summaries from the period store's single nflverse read."""
    keys = ["season", "game_id", "game_date", "posteam", "defteam"]
    plays = plays.dropna(subset=["posteam", "defteam"])
    starts = plays.loc[plays.play_type.isin(["pass", "run", "punt", "field_goal"])].drop_duplicates(
        ["game_id", "fixed_drive"]
    )
    starts = starts.loc[starts.qtr.le(REGULATION) & starts.fixed_drive_result.ne("End of half")]
    starts = starts.dropna(subset=["yardline_100", "fixed_drive_result"])
    drives = (
        starts.assign(
            td=starts.fixed_drive_result.eq("Touchdown"),
            fg=starts.fixed_drive_result.eq("Field goal"),
            turnover=starts.fixed_drive_result.isin(["Turnover", "Opp touchdown"]),
        )
        .groupby(keys)
        .agg(
            drives=("td", "size"),
            distance=("yardline_100", "mean"),
            td=("td", "mean"),
            fg=("fg", "mean"),
            turnover=("turnover", "mean"),
        )
    )
    drops = plays.loc[plays.qb_dropback.eq(1) & plays.wp.between(WIN_FLOOR, 1 - WIN_FLOOR)]
    by_qb = drops.dropna(subset=["passer_player_id", "qb_epa"]).groupby([*keys, "passer_player_id"])
    rates = by_qb[["qb_epa", "cpoe", "sack", "interception"]].sum().assign(n=by_qb.size())
    merged = rates.reset_index().merge(drives.reset_index(), how="outer", on=keys)
    merged[["posteam", "defteam"]] = merged[["posteam", "defteam"]].replace(BOARD_TEAMS["NFL"])
    return merged
