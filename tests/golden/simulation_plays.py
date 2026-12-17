"""Made-up football play-by-play in nflverse's columns, shared by the simulation tests."""

import numpy as np
import pandas as pd

TEAMS = np.array(["AWY", "HOM"])
# Each team's listed players by role. Its fullback takes touches too, and no gamelog lists him.
ROLES = {"QB": "QB", "QB2": "QB", "RB": "RB", "WR": "WR", "TE": "TE"}
UNLISTED = "FB"
# The game from which each team's second quarterback takes the snaps.
CHANGE_OF_PASSER = 37
FIRST_GAME = pd.Timestamp("2026-09-06")


def gamelog() -> pd.DataFrame:
    """What the gamelog knows of the made-up players: id, display name and position."""
    ids = [f"{team}-{role}" for team in TEAMS for role in ROLES]
    return pd.DataFrame(
        {
            "player id": ids,
            "player display name": [player.replace("-", " ") for player in ids],
            "position": [position for _ in TEAMS for position in ROLES.values()],
        }
    )


def snap_counts(pbp: pd.DataFrame) -> pd.DataFrame:
    """nflverse snap counts of made-up plays: a row for each player a play of a game credits.

    A player's Pro Football Reference id is his id in lower case (``gsis_ids``).
    """
    credited = pd.concat(
        [
            pbp[["game_id", "season", "posteam", column]].set_axis(
                ["game_id", "season", "team", "player"], axis=1
            )
            for column in ("passer_player_id", "receiver_player_id", "rusher_player_id")
        ]
    )
    rows = credited.dropna(subset="player").drop_duplicates(["game_id", "player"])
    role = rows["player"].str.split("-").str[1]
    return rows.assign(
        position=role.map(ROLES).fillna(UNLISTED), pfr_player_id=rows["player"].str.lower()
    ).drop(columns="player")


def gsis_ids() -> pd.Series:
    """Each made-up player's id by his Pro Football Reference id."""
    ids = [f"{team}-{role}" for team in TEAMS for role in (*ROLES, UNLISTED)]
    return pd.Series(ids, index=[player.lower() for player in ids])


def game_date(game: int) -> pd.Timestamp:
    return FIRST_GAME + pd.Timedelta(weeks=game)


def in_season(pbp: pd.DataFrame, season: int) -> pd.DataFrame:
    """Made-up plays as another season's: its own game ids, as many years off."""
    if season == FIRST_GAME.year:
        return pbp
    played = pd.to_datetime(pbp["game_date"]) + pd.DateOffset(years=season - FIRST_GAME.year)
    return pbp.assign(
        season=season,
        game_id=pbp["game_id"] + f"-{season}",
        game_date=played.dt.strftime("%Y-%m-%d"),
    )


def synthetic_pbp(games: int = 40, snaps: int = 80) -> pd.DataFrame:
    """Random plays between two teams: enough of every kind to fill every table."""
    rng = np.random.default_rng(0)
    n = games * 2 * snaps
    game = np.repeat(np.arange(games), 2 * snaps)
    slot = np.tile(np.arange(snaps), games * 2)
    down = rng.integers(1, 5, n).astype(float)
    to_goal = rng.integers(1, 100, n)
    kind = rng.choice(["pass", "run", "no_play", "qb_kneel"], n, p=[0.55, 0.38, 0.05, 0.02])
    kind = np.where(down == 4, np.where(to_goal < 38, "field_goal", "punt"), kind)
    kind = np.where(slot % 10 == 0, "kickoff", np.where(slot % 10 == 1, "extra_point", kind))
    down[np.isin(kind, ["kickoff", "extra_point"])] = np.nan
    togo = rng.integers(1, 15, n)
    thrown = kind == "pass"
    ran = np.isin(kind, ["run", "qb_kneel"])
    sack = thrown & (rng.random(n) < 0.07)
    caught = thrown & ~sack & (rng.random(n) < 0.62)
    picked = thrown & ~sack & ~caught & (rng.random(n) < 0.1)
    air = rng.integers(-4, 40, n)
    after = rng.integers(0, 12, n)
    gained = np.select(
        [caught, sack, kind == "run", kind == "qb_kneel"],
        [air + after, -rng.integers(1, 10, n), rng.integers(-3, 12, n), -1],
        0,
    )
    gained = np.minimum(gained, to_goal)
    handed_over = np.isin(kind, ["punt", "field_goal", "extra_point"])
    offense = np.cumsum(np.append(0, handed_over[:-1])) % 2
    fumbled = np.isin(kind, ["pass", "run"]) & (rng.random(n) < 0.02)
    scored = (np.isin(kind, ["pass", "run"]) & (gained == to_goal)) | (rng.random(n) < 0.01)
    scorer = np.where(fumbled, 1 - offense, offense)
    seconds = np.sort(rng.integers(1, 1801, (games * 2, snaps)), axis=1)[:, ::-1].reshape(-1)
    second_half = np.tile(np.repeat([False, True], snaps), games)

    def player(role: np.ndarray) -> np.ndarray:
        return np.char.add(np.char.add(TEAMS[offense], "-"), role)

    passer = player(np.where(game < CHANGE_OF_PASSER, "QB", "QB2"))
    receiver = player(rng.choice(["RB", "WR", "TE", UNLISTED], n, p=[0.2, 0.45, 0.25, 0.1]))
    carrier = rng.choice(["RB", "WR", "QB", UNLISTED], n, p=[0.7, 0.05, 0.15, 0.1])
    rusher = np.where((carrier == "QB") | (kind == "qb_kneel"), passer, player(carrier))
    aimed = thrown & ~sack & (caught | (rng.random(n) > 0.05))
    running_score = pd.DataFrame(
        {"game": game, "away": 7 * (scored & (scorer == 0)), "home": 7 * (scored & (scorer == 1))}
    )
    totals = running_score.groupby("game").cumsum()
    return pd.DataFrame(
        {
            "game_id": np.char.add("g", game.astype(str)),
            "season": 2026,
            "week": game + 1,
            "season_type": "REG",
            "game_date": (FIRST_GAME + pd.to_timedelta(game * 7, unit="D")).strftime("%Y-%m-%d"),
            "home_team": TEAMS[1],
            "away_team": TEAMS[0],
            "game_half": np.where(second_half, "Half2", "Half1"),
            "qtr": 1 + 2 * second_half + (seconds <= 900),
            "half_seconds_remaining": seconds.astype(float),
            "play_type": kind,
            "down": down,
            "ydstogo": togo,
            "fixed_drive": np.cumsum(handed_over),
            "fixed_drive_result": np.where(scored, "Touchdown", "Punt"),
            "qb_epa": gained / 20,
            "cpoe": caught.astype(float),
            "wp": 0.5,
            "qb_dropback": thrown.astype(float),
            "yardline_100": to_goal.astype(float),
            "score_differential": rng.integers(-20, 21, n).astype(float),
            "posteam": TEAMS[offense],
            "defteam": TEAMS[1 - offense],
            "yards_gained": gained.astype(float),
            "air_yards": np.where(thrown & ~sack, air, np.nan),
            "yards_after_catch": np.where(caught, after, np.nan),
            "complete_pass": caught.astype(float),
            "incomplete_pass": (thrown & ~sack & ~caught & ~picked).astype(float),
            "interception": picked.astype(float),
            "sack": sack.astype(float),
            "passing_yards": np.where(caught, gained, np.nan),
            "receiving_yards": np.where(caught, gained, np.nan),
            "pass_touchdown": (caught & scored & ~fumbled).astype(float),
            "first_down_pass": (caught & (gained >= togo)).astype(float),
            "cp": np.where(thrown & ~sack, rng.uniform(0.3, 0.9, n), np.nan),
            "xyac_mean_yardage": np.where(thrown & ~sack, rng.uniform(2.0, 8.0, n), np.nan),
            "xpass": np.where(np.isin(kind, ["pass", "run"]), rng.uniform(0.2, 0.9, n), np.nan),
            "rush_attempt": ran.astype(float),
            "rushing_yards": np.where(ran, gained, np.nan),
            "rush_touchdown": ((kind == "run") & scored & ~fumbled).astype(float),
            "qb_kneel": (kind == "qb_kneel").astype(float),
            "qb_scramble": ((kind == "run") & (carrier == "QB") & (rng.random(n) < 0.6)).astype(
                float
            ),
            "fumble_lost": fumbled.astype(float),
            "fumbled_1_player_id": np.where(
                fumbled, np.where(caught, receiver, np.where(thrown, passer, rusher)), None
            ),
            "touchdown": scored.astype(float),
            "td_team": np.where(scored, TEAMS[scorer], None),
            "total_home_score": totals["home"].astype(float),
            "total_away_score": totals["away"].astype(float),
            "return_yards": rng.integers(0, 30, n).astype(float),
            "field_goal_result": np.where(rng.random(n) < 0.8, "made", "missed"),
            "penalty_yards": np.where(kind == "no_play", rng.integers(5, 16, n), np.nan),
            "penalty_team": TEAMS[rng.integers(0, 2, n)],
            "first_down_penalty": (rng.random(n) < 0.3).astype(float),
            "two_point_attempt": ((kind == "extra_point") & (rng.random(n) < 0.2)).astype(float),
            "two_point_conv_result": np.where(rng.random(n) < 0.5, "success", "failure"),
            "extra_point_result": np.where(rng.random(n) < 0.94, "good", "failed"),
            "passer_player_id": np.where(thrown, passer, None),
            "receiver_player_id": np.where(aimed, receiver, None),
            "rusher_player_id": np.where(ran, rusher, None),
        }
    )
