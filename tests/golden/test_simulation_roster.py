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
}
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
    return frame.assign(tier=np.array(large, dtype=int))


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
            # Unlisted, and three of his team's games since his last, whatever his part in it.
            "missed two": 0.1,
        }
    )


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
