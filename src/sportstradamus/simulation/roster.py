"""Who is listed for a game, and how likely each is to play."""

from collections.abc import Collection, Mapping

import numpy as np
import pandas as pd

from sportstradamus.simulation.inputs import Game
from sportstradamus.simulation.rates import shrunk


def games_since(appearances: pd.DataFrame, team: str, date: pd.Timestamp, games: int) -> pd.Series:
    """By player, how many of ``team``'s games it is since his last, the one on ``date`` included.

    1 for a player in its last game before ``date``, 2 for one who sat that game out. A
    player whose last game was for another team is left out: he was traded or cut.

    Args:
        appearances: One row per player and game: ``game_id``, ``game_date``, ``team`` and
            ``player id``, oldest first.
        team: The team's code.
        date: Only games before this count.
        games: The most a listed player may read; one longer gone is left out.

    Returns:
        The count by ``player id``.
    """
    # Only the columns read: a league's appearances run to a hundred, and every game of a
    # run cuts them at its date.
    earlier = appearances.loc[appearances["game_date"] < date, ["game_date", "team", "player id"]]
    latest = earlier.drop_duplicates("player id", keep="last")
    latest = latest[latest["team"] == team]
    played = earlier.loc[earlier["team"] == team, "game_date"].drop_duplicates().to_numpy()
    since = (played[None, :] > latest["game_date"].to_numpy()[:, None]).sum(axis=1) + 1
    return pd.Series(since, latest["player id"].to_numpy())[since <= games]


def past(appearances: pd.DataFrame, game: Game, games: int) -> pd.DataFrame:
    """The roster of a game already played: who appeared, and who of late did not.

    A player who appeared plays; one who was in his team's last ``games`` games and did not
    appear sits, so his share is handed to those who played. This is what a run before the
    game could know only if every inactive list were certain.

    Returns:
        ``listed``'s columns, ``play_chance`` 1 or 0 and nobody waiting on anybody.
    """
    played = appearances[appearances["game_id"] == game.game_id]
    sides = []
    for side, team in enumerate((game.away, game.home)):
        appeared = played.loc[played["team"] == team, "player id"]
        sat = set(games_since(appearances, team, game.date, games).index) - set(appeared)
        sides.append(
            pd.DataFrame(
                {
                    "player id": [*appeared, *sorted(sat)],
                    "side": side,
                    "play_chance": [1.0] * len(appeared) + [0.0] * len(sat),
                }
            )
        )
    listed = pd.concat(sides, ignore_index=True)
    return listed.assign(promoted_chance=listed["play_chance"], ahead=[()] * len(listed))


def listed(
    appearances: pd.DataFrame, game: Game, report: pd.DataFrame, play_share: Mapping
) -> pd.DataFrame:
    """The roster a run before the game can know: who played of late, and what the report says.

    A player the report names plays at the share players of his status went on to play, and
    not at all under a status that leaves no game open. One it does not name plays at the
    share of unlisted players as many of their team's games on from their last: few of those
    who have missed one since, who have mostly left the active roster without a report
    saying so, and most of those in its last game, the more surely the larger his part in it.
    Where a teammate the report names stands ahead of him (``named_ahead``) and sits, he
    plays at the share of unlisted players so placed instead: ``active`` draws it.

    Args:
        appearances: As ``games_since`` reads them, with ``position`` and ``tier``: the
            league's whole-number band of the player's part in the game, 0 the smallest.
        game: The game.
        report: The injury report: ``team``, ``player id`` and ``status``. A row counts for
            the player of that id on that team.
        play_share: ``listed``, the share who played by status; ``unlisted``, the same for
            players no report named by ``games_since``, 1 first, its length how far back
            the roster looks; ``last_game``, the same for those in their team's last game by
            the ``tier`` of their part in it; ``promoted``, its own ``unlisted`` and
            ``last_game`` for those a named teammate ahead of sat.

    Returns:
        ``player id``, ``side`` (0 away, 1 home), ``play_chance``, ``promoted_chance`` (his
        chance where one of ``ahead`` sits; his ``play_chance`` where the report names him)
        and ``ahead`` (the ``player id`` of each teammate he waits on).
    """
    # A table fitted before the promoted shares were reads each player's own.
    shares = {"own": play_share, "promoted": play_share.get("promoted", play_share)}
    status = report.drop_duplicates(["team", "player id"]).set_index(["team", "player id"])
    earlier = appearances[appearances["game_date"] < game.date]
    latest = earlier.drop_duplicates("player id", keep="last").set_index("player id")
    sides = []
    for side, team in enumerate((game.away, game.home)):
        since = games_since(appearances, team, game.date, len(play_share["unlisted"]))
        named = status["status"].reindex([(team, player) for player in since.index])
        sides.append(
            latest.loc[since.index, ["position", "tier"]].assign(
                side=side, since=since, status=named.to_numpy()
            )
        )
    players = pd.concat(sides).rename_axis("player id").reset_index()
    players["named"] = players["status"].notna()
    chance = {}
    for state, share in shares.items():
        unlisted, last_game = np.asarray(share["unlisted"]), np.asarray(share["last_game"])
        chance[state] = np.where(
            players["since"] == 1, last_game[players["tier"]], unlisted[players["since"] - 1]
        )
    by_status = players["status"].map(play_share["listed"]).fillna(0.0)
    waits = named_ahead(players, ["side"])
    ahead = pd.Series(players["player id"].to_numpy()[waits["ahead"]])
    waits_on = ahead.groupby(waits["behind"].to_numpy()).agg(tuple).to_dict()
    return pd.DataFrame(
        {
            "player id": players["player id"],
            "side": players["side"],
            "play_chance": by_status.where(players["named"], chance["own"]),
            "promoted_chance": by_status.where(players["named"], chance["promoted"]),
            "ahead": [waits_on.get(player, ()) for player in players.index],
        }
    )


def play_shares(
    players: pd.DataFrame,
    teams: pd.DataFrame,
    reports: pd.DataFrame,
    reported: Collection[str],
    game_time: Collection[str],
    promoted_prior: float,
    recent_games: int,
    tiers: int,
) -> dict:
    """How often a player a roster lists went on to play, by what the report said of him.

    A player counts toward each of his team's next ``recent_games`` games after one he was
    part of, until he is part of one for another team: the games ``listed`` lists him for.

    Args:
        players: One row per player and game, oldest first: ``game_id``, ``team``,
            ``player id``, ``position`` and ``tier`` (``listed``'s ``appearances``).
        teams: One row per team and game, oldest first: ``game_id``, ``team``, ``game_date``.
        reports: Each game's injury report as a run before it read one: ``game_id``,
            ``team``, ``player id`` and ``status``, None for a player named without one.
        reported: The games a report was read for. Only they count: in any other, a player
            a report ruled out would pass for one it never named.
        game_time: The statuses that leave a player's game open.
        promoted_prior: Players a promoted share is pulled toward the share of those nobody
            sat ahead of: a cell nobody was promoted in promotes nobody.
        recent_games: How many of his team's games on from his last a roster lists a player.
        tiers: How many tiers a player's part in a game falls in.

    Returns:
        ``listed``'s ``play_share``. ``listed``: by game-time status, the share who played.
        ``unlisted``: the same for the players no report gave a status, by ``games_since``,
        1 first; 0 where nobody has been that long gone. ``last_game``: the same for those
        of them in their team's last game, by tier; a tier nobody was in reads the share of
        them all. Those three leave out an unlisted player a named teammate ahead of whom
        sat (``named_ahead``); ``promoted`` holds ``unlisted`` and ``last_game`` for them,
        each pulled toward the share above it.
    """
    game = ["game_id", "team"]
    numbered = teams[[*game, "game_date"]].assign(number=teams.groupby("team").cumcount())
    fielded = players[[*game, "player id", "tier", "position"]].merge(numbered, on=game)
    following = fielded.groupby("player id")[["team", "game_date"]].shift(-1)
    fielded = fielded.assign(next_team=following["team"], next_date=following["game_date"])
    ahead = pd.concat(
        [
            fielded.assign(number=fielded["number"] + since, since=since)
            for since in range(1, recent_games + 1)
        ]
    ).drop(columns=["game_id", "game_date"])
    # His latest game for the team is the one fewest games back.
    ahead = ahead.sort_values("since").drop_duplicates(["player id", "team", "number"])
    listed = ahead.merge(numbered, on=["team", "number"])
    moved = (listed["next_team"] != listed["team"]) & (listed["next_date"] < listed["game_date"])
    listed = listed[~moved & listed["game_id"].isin(reported)].merge(
        reports.drop_duplicates([*game, "player id"]), on=[*game, "player id"], how="left"
    )
    again = fielded.set_index(["player id", "team", "number"]).index
    listed["played"] = listed.set_index(["player id", "team", "number"]).index.isin(again)
    listed["named"] = listed["status"].notna()
    waits = named_ahead(listed, ["team", "number"])
    sat = ~listed["played"].to_numpy()[waits["ahead"]]
    promoted = listed.index.isin(waits.loc[sat, "behind"])
    (by_since, by_tier), (promoted_since, promoted_tier) = (
        (
            rows.groupby("since")["played"]
            .agg(["sum", "count"])
            .reindex(range(1, recent_games + 1), fill_value=0),
            rows[rows["since"] == 1]
            .groupby("tier")["played"]
            .agg(["sum", "count"])
            .reindex(range(tiers), fill_value=0),
        )
        for rows in (listed[~listed["named"] & ~promoted], listed[~listed["named"] & promoted])
    )
    unlisted = (by_since["sum"] / by_since["count"]).fillna(0.0)
    last_game = (by_tier["sum"] / by_tier["count"]).fillna(unlisted[1])
    named = listed[listed["status"].isin(game_time)]
    return {
        "listed": named.groupby("status")["played"].mean().to_dict(),
        "unlisted": unlisted.tolist(),
        "last_game": last_game.tolist(),
        "promoted": {
            "unlisted": shrunk(
                promoted_since["sum"], promoted_since["count"], unlisted, promoted_prior
            ).tolist(),
            "last_game": shrunk(
                promoted_tier["sum"], promoted_tier["count"], last_game, promoted_prior
            ).tolist(),
        },
    }


def named_ahead(listed: pd.DataFrame, team: list[str]) -> pd.DataFrame:
    """Each listed player beside each teammate the report names who stands ahead of him.

    A teammate stands ahead of a player where he plays the same position, was in the team's
    last game, and had the larger part in his latest game or as large a part more lately.
    Only one the report names counts: where he sits a run could know it, and the share of
    those behind him who play rises, while a teammate who sits unnamed has mostly left the
    roster, and lifts nobody.

    Args:
        listed: One row per listed player of a game: ``position``, ``tier`` (of his latest
            game for the team), ``since`` (``games_since``) and ``named``, under a unique
            index.
        team: The columns that set one team's game apart from every other.

    Returns:
        ``behind`` and ``ahead``: each pair's labels in ``listed``.
    """
    rows = listed[[*team, "position", "tier", "since"]].rename_axis("behind").reset_index()
    front = rows[(listed["named"] & (listed["since"] == 1)).to_numpy()]
    pairs = rows.merge(
        front.rename(columns={"behind": "ahead"}), on=[*team, "position"], suffixes=("", "_ahead")
    )
    larger = pairs["tier_ahead"] > pairs["tier"]
    as_large_and_later = (pairs["tier_ahead"] == pairs["tier"]) & (pairs["since"] > 1)
    return pairs.loc[larger | as_large_and_later, ["behind", "ahead"]]


def waits(players: pd.DataFrame) -> np.ndarray:
    """``active``'s ``ahead`` of a game's players.

    Args:
        players: One row per player in the simulation's order, under a 0-to-n index:
            ``player id`` and ``ahead`` (``listed``'s).

    Returns:
        (players, players) whether the row's player waits on the column's.
    """
    slot = pd.Series(players.index, players["player id"])
    ahead = np.zeros((len(players), len(players)), dtype=bool)
    for behind, waited_on in players["ahead"].items():
        ahead[behind, slot[list(waited_on)]] = True
    return ahead


def active(
    uniform: np.ndarray, play_chance: np.ndarray, promoted_chance: np.ndarray, ahead: np.ndarray
) -> np.ndarray:
    """Who is active in each simulated game, a player promoted where one he waits on sits.

    One uniform draw a player decides both his chances, so he is active at the higher
    wherever he is at the lower, and two simulations of one seed differ only where a chance
    does.

    Args:
        uniform: (games, players) draws on 0 to 1.
        play_chance: (players,) each player's chance to be active.
        promoted_chance: (players,) the same where a teammate he waits on is not.
        ahead: (players, players) whether the row's player waits on the column's
            (``listed``'s ``ahead``). One waited on is named by the report, so his own two
            chances are one and a single pass settles everybody.

    Returns:
        (games, players) whether each player is active.
    """
    alone = uniform < play_chance
    promoted = (~alone).astype(np.float32) @ ahead.T.astype(np.float32) > 0
    return np.where(promoted, uniform < promoted_chance, alone)
