"""Who a roster lists for a game, and how likely it holds each to play."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.simulation import roster
from sportstradamus.simulation.inputs import Game

WEEK = pd.Timedelta(weeks=1)
FIRST = pd.Timestamp("2026-09-06")
# The fifth week's game: the home team has played four before it, the away team three.
GAME = Game("NFL", "g4", FIRST + 4 * WEEK, 2026, "AWY", "HOM")
# How often a listed player plays by status, and an unlisted one by how many of his team's
# games it is since his last; one in its last game, by the tier of his part in it.
PLAY_SHARE = {
    "listed": {"Questionable": 0.7, "Doubtful": 0.02},
    "unlisted": [0.9, 0.3, 0.1],
    "last_game": [0.8, 0.97],
    # One who missed its last game, by the games since his last, two first, and by the tier
    # of his part in that one.
    "away": [[0.25, 0.5], [0.05, 0.15]],
    # The same for an unlisted player a named teammate ahead of whom sits.
    "promoted": {
        "unlisted": [0.95, 0.6, 0.4],
        "last_game": [0.85, 0.99],
        "away": [[0.5, 0.7], [0.3, 0.45]],
    },
}
# A table fitted before the absent went by tier.
BY_GAMES_ALONE = {
    key: share for key, share in PLAY_SHARE.items() if key not in ("away", "promoted")
} | {"promoted": {"unlisted": [0.95, 0.6, 0.4], "last_game": [0.85, 0.99]}}
# The games a player had the larger part in: every other is of the lower tier.
LARGE_PART = {("traded", "HOM2"), ("visitor", "AWY3"), ("missed two", "HOM1")}


def appearances(played: dict[str, tuple[str, list[int]]]) -> pd.DataFrame:
    """One row per player and game from ``{player: (team, weeks played)}``, oldest first.

    A player written ``name>TEAM`` plays his last listed week for that team instead.
    """
    rows = []
    for player, (team, weeks) in played.items():
        name, _, moved_to = player.partition(">")
        for week in weeks:
            wears = moved_to if moved_to and week == weeks[-1] else team
            rows.append(
                {
                    "game_id": f"{wears}{week}",
                    "game_date": FIRST + week * WEEK,
                    "team": wears,
                    "player id": name,
                }
            )
    frame = pd.DataFrame(rows).sort_values("game_date", kind="stable", ignore_index=True)
    large = [key in LARGE_PART for key in zip(frame["player id"], frame["game_id"], strict=True)]
    return frame.assign(tier=np.array(large, dtype=int), position="WR")


PLAYED = appearances(
    {
        "regular": ("HOM", [0, 1, 2, 3]),
        "missed one": ("HOM", [0, 1, 2]),
        "missed two": ("HOM", [0, 1]),
        "long gone": ("HOM", [0]),
        "traded>AWY": ("HOM", [0, 1, 2, 3]),
        "visitor": ("AWY", [1, 2, 3]),
    }
)


def test_games_since_counts_the_teams_games_from_a_players_last_the_next_as_one():
    since = roster.games_since(PLAYED, "HOM", GAME.date, games=3)

    assert since.to_dict() == {"regular": 1, "missed one": 2, "missed two": 3}


def test_a_player_who_has_since_played_elsewhere_counts_for_his_new_team_alone():
    assert "traded" not in roster.games_since(PLAYED, "HOM", GAME.date, games=3)
    assert roster.games_since(PLAYED, "AWY", GAME.date, games=3).to_dict() == {
        "traded": 1,
        "visitor": 1,
    }
    # Before the trade he is the home team's.
    assert roster.games_since(PLAYED, "HOM", FIRST + 3 * WEEK, games=3)["traded"] == 1


def test_a_listed_roster_holds_each_player_at_the_chance_his_status_or_his_absence_gives():
    report = pd.DataFrame(
        [
            ("HOM", "regular", "Questionable"),
            ("HOM", "missed one", "Injured Reserve"),
            # Another team's player of the same id, and a second row for one already named.
            ("AWY", "missed two", "Out"),
            ("HOM", "regular", "Questionable"),
        ],
        columns=["team", "player id", "status"],
    )

    # The game itself is no part of what a run before it knows: a history that holds it,
    # as a replay's does, must read the same.
    the_game = appearances({"visitor": ("AWY", [4])})
    replayed = pd.concat([PLAYED, the_game], ignore_index=True)

    listed = roster.listed(replayed, GAME, report, PLAY_SHARE).set_index("player id")

    assert listed["side"].to_dict() == {
        "traded": 0,
        "visitor": 0,
        "regular": 1,
        "missed one": 1,
        "missed two": 1,
    }
    assert listed["play_chance"].to_dict() == pytest.approx(
        {
            # The report names neither visitor, and both played their team's last game: one
            # a small part in it, though a larger the week before, and one a large part.
            "traded": 0.8,
            "visitor": 0.97,
            "regular": 0.7,
            # A status that leaves a game open is the only one a listed player plays under.
            "missed one": 0.0,
            # Unlisted, three of his team's games since his last, and a large part in it.
            "missed two": 0.15,
        }
    )


def test_a_player_who_missed_the_last_game_plays_at_the_share_of_his_tier_so_long_gone():
    nobody = pd.DataFrame(columns=["team", "player id", "status"])
    chance = {
        name: roster.listed(PLAYED, GAME, nobody, table).set_index("player id")["play_chance"]
        for name, table in {"by tier": PLAY_SHARE, "by games alone": BY_GAMES_ALONE}.items()
    }

    # Two games since a small part; three since a large one.
    assert chance["by tier"][["missed one", "missed two"]].tolist() == [0.25, 0.15]
    # A table fitted before the absent went by tier reads the games alone.
    assert chance["by games alone"][["missed one", "missed two"]].tolist() == [0.3, 0.1]
    # One in the last game reads his tier of it either way.
    assert chance["by tier"]["regular"] == chance["by games alone"]["regular"] == 0.8


def test_a_past_roster_plays_who_appeared_and_sits_who_of_late_did_not():
    played = pd.concat([PLAYED, appearances({"regular": ("HOM", [4]), "debut": ("HOM", [4])})])
    played = played.assign(game_id=played["game_id"].replace({"HOM4": GAME.game_id}))

    listed = roster.past(played, GAME, games=2).set_index("player id")

    assert listed["play_chance"].to_dict() == {
        "regular": 1.0,
        "debut": 1.0,
        "missed one": 0.0,
        "traded": 0.0,
        "visitor": 0.0,
    }


def test_an_unlisted_player_waits_on_the_named_teammates_ahead_of_him_at_his_position():
    played = appearances(
        {
            "starter": ("HOM", [0, 1, 2, 3]),
            "backup": ("HOM", [0, 1, 2, 3]),
            "third": ("HOM", [1]),
            "catcher": ("HOM", [0, 1, 2, 3]),
            "regular": ("HOM", [0, 1, 2, 3]),
            "shelved": ("HOM", [0, 1, 2]),
            "away passer": ("AWY", [1, 2, 3]),
            "visitor": ("AWY", [1, 2, 3]),
        }
    )
    passers = ["starter", "backup", "third", "away passer"]
    larger_part = ["starter", "third", "regular", "shelved", "visitor"]
    played = played.assign(
        position=np.where(played["player id"].isin(passers), "QB", "WR"),
        tier=played["player id"].isin(larger_part).astype(int),
    )
    report = pd.DataFrame(
        [
            ("HOM", "starter", "Out"),
            ("HOM", "shelved", "Injured Reserve"),
            ("AWY", "visitor", "Questionable"),
        ],
        columns=["team", "player id", "status"],
    )

    listed = roster.listed(played, GAME, report, PLAY_SHARE).set_index("player id")

    assert listed["ahead"].to_dict() == {
        # The report rules the starter out, and he had the larger part in the last game.
        "backup": ("starter",),
        # As large a part as the starter's, but three games ago.
        "third": ("starter",),
        "starter": (),
        # A teammate the report does not name lifts nobody, nor does one it names who was
        # not in the last game, nor one of another position or the other team.
        "catcher": (),
        "regular": (),
        "shelved": (),
        "away passer": (),
        "visitor": (),
    }
    chances = listed[["play_chance", "promoted_chance"]].T.to_dict("list")
    assert chances == pytest.approx(
        {
            "backup": [0.8, 0.85],
            # Three games since a large part, alone and promoted.
            "third": [0.15, 0.45],
            # A named player's chance is his status's, whoever sits.
            "starter": [0.0, 0.0],
            "shelved": [0.0, 0.0],
            "visitor": [0.7, 0.7],
            "catcher": [0.8, 0.85],
            "regular": [0.97, 0.99],
            "away passer": [0.8, 0.85],
        }
    )
    # A table fitted before the promoted shares were promotes nobody.
    own_alone = {key: share for key, share in PLAY_SHARE.items() if key != "promoted"}
    before = roster.listed(played, GAME, report, own_alone)
    assert before["promoted_chance"].tolist() == before["play_chance"].tolist()
    assert before["play_chance"].tolist() == listed["play_chance"].tolist()
    # One fitted before the absent went by tier promotes by the games alone.
    by_games = roster.listed(played, GAME, report, BY_GAMES_ALONE).set_index("player id")
    assert by_games.loc["third", ["play_chance", "promoted_chance"]].tolist() == [0.1, 0.4]


def test_a_player_is_active_at_his_promoted_chance_where_one_he_waits_on_sits():
    # The starter, the backup who waits on him, and a teammate who waits on nobody.
    play_chance, promoted_chance = np.array([0.7, 0.3, 0.6]), np.array([0.7, 0.9, 1.0])
    ahead = np.zeros((3, 3), dtype=bool)
    ahead[1, 0] = True
    uniform = np.array([[0.5, 0.5, 0.5], [0.8, 0.5, 0.65], [0.8, 0.95, 0.5], [0.5, 0.2, 0.5]])

    active = roster.active(uniform, play_chance, promoted_chance, ahead)

    assert active.tolist() == [
        [True, False, True],
        # The starter sits: the backup's draw falls under his promoted chance.
        [False, True, False],
        [False, False, True],
        [True, True, True],
    ]


def test_play_shares_of_those_who_missed_the_last_game_go_by_games_since_and_by_tier():
    # Six games of one team. The star plays every other; the bench player the first and
    # fourth; one more the first alone. A regular plays the first five and the report rules
    # him out of the sixth, so the two of smaller part who are listed for it wait on him.
    weeks = {
        "filler": range(6),
        "star": (0, 2, 4),
        "bench": (0, 3),
        "gone": (0,),
        "regular": range(5),
    }
    played = pd.DataFrame(
        [(player, week) for player, played_in in weeks.items() for week in played_in],
        columns=["player id", "week"],
    ).sort_values("week", kind="stable", ignore_index=True)
    players = played.assign(
        team="HOM",
        game_id="HOM" + played["week"].astype(str),
        game_date=FIRST + played["week"] * WEEK,
        tier=played["player id"].isin(["star", "regular"]).astype(int),
        position="WR",
    )
    teams = players[["game_id", "team", "game_date"]].drop_duplicates(ignore_index=True)
    reports = pd.DataFrame(
        [("HOM5", "HOM", "regular", "Out")], columns=["game_id", "team", "player id", "status"]
    )
    prior = 4.0

    shares = roster.play_shares(
        players, teams, reports, teams["game_id"], ("Questionable",), prior, 3, tiers=3
    )

    # Two games on, the star plays both times and neither of smaller part does once; three
    # on, the bench player plays and the other does not. A cell counts beside ``prior``
    # players at its tier's share of all who missed the last game: 1 of 4 of smaller part,
    # 2 of 2 of larger. A tier nobody missed a game in reads the share of them all, 3 of 6.
    small = 1 / 4
    assert np.asarray(shares["away"]) == pytest.approx(
        np.array(
            [
                [prior * small / (2 + prior), 1.0, 0.5],
                [(1 + prior * small) / (2 + prior), 1.0, 0.5],
            ]
        )
    )
    # The bench player waits on the regular for the sixth game, two on from his last, and
    # sits: he counts beside ``prior`` players at the share of those who waited on nobody.
    promoted = shares["promoted"]["away"]
    assert promoted[0][0] == pytest.approx(prior * shares["away"][0][0] / (1 + prior))
    assert promoted[0][1:] == shares["away"][0][1:]
    assert promoted[1] == shares["away"][1]
    # The shares by games alone leave him out too.
    assert shares["unlisted"] == pytest.approx([8 / 14, 2 / 4, 1 / 2])
