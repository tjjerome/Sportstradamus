"""Each game's links between two players' play, read off its play-by-play, stored per league.

A same-game entry prices how two players' legs go together, and what is specific to two
teammates comes through a link their play leaves in the play-by-play: in the NBA the pass, in
the NHL the goal both earn a point on off the power play. :func:`update`, run nightly by
reflect, collects them, one request a finished game, into
``data/leagues/<league>/pair_links.parquet``:

- ``game_id`` and ``date`` (``YYYY-MM-DD``): the gamelog's game id and date, as text.
- ``one`` and ``two``: player ids as the gamelog spells them, as text. In the NBA ``one`` is
  the passer and ``two`` the scorer; in the NHL they are two teammates, ``one < two``.
- ``links``: the NBA's assists from ``one`` to ``two`` in the game; the NHL's goals both earned
  a point on that were not scored on the power play.

A fetched game with no link holds one row with ``one`` and ``two`` blank and ``links`` 0, so no
game is fetched twice; a game whose fetch fails is not stored, so the next run tries it again.
Sources: the NBA's ``PlayByPlayV3`` through :func:`nba_client.fetch`, which spaces and retries
its requests, and api-web's ``gamecenter/{game}/play-by-play`` for the NHL, one attempt a game.
:func:`trailing` reads a pair of teammates' link out of the store.

The same payload feeds the game simulation's play-by-play store (``PLAY_STORES``):
:func:`update` fetches a game either store lacks, once, and hands it to each that does. MLB's
and the WNBA's games are fetched for that store alone: no table reads a link of either. MLB's
come from the stats API's ``game/{game}/playByPlay``, the WNBA's off the NBA's endpoint on the
WNBA's host.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from itertools import combinations
from math import inf
from time import monotonic, sleep

import pandas as pd
from nba_api.stats.endpoints import playbyplayv3
from tqdm import tqdm

from sportstradamus.helpers.io import LEAGUES_DIR, atomic_write_parquet
from sportstradamus.helpers.plain_log import logger
from sportstradamus.simulation import play_store
from sportstradamus.simulation.baseball import usage as baseball
from sportstradamus.simulation.basketball import pbp
from sportstradamus.simulation.basketball import usage as basketball
from sportstradamus.simulation.failures import guarded
from sportstradamus.simulation.hockey import usage as hockey
from sportstradamus.stats import nba_client
from sportstradamus.stats.base import Stats, scraper

# The leagues whose play-by-play holds a link: the NBA's pass and the NHL's shared goal.
LEAGUES = ("NBA", "NHL")
# Each league's play-by-play store of the simulation, which adds a game from its payload.
PLAY_STORES = {"NBA": basketball, "NHL": hockey, "MLB": baseball, "WNBA": basketball}
# The research read the links on every game since the 2025-26 seasons opened.
FIRST_DATE = "2025-10-01"
# A run starts no new game after this many seconds: a night's games take well under it, and a
# season's backfill (the research's read of the NHL's 1,805 games took 13 minutes) spreads over
# several runs instead of holding up the job that calls it.
BUDGET_S = 300.0
# Fetches failing in a row that stop a league's pass: a block or an outage is not hammered.
_MAX_FAILURES_IN_A_ROW = 3
NHL_PLAY_BY_PLAY_URL = "https://api-web.nhle.com/v1/gamecenter/{game}/play-by-play"
# api-web publishes no rate limit; the research read its 1,805 games at this spacing.
_NHL_REQUEST_GAP_S = 0.2
MLB_PLAY_BY_PLAY_URL = "https://statsapi.mlb.com/api/v1/game/{game}/playByPlay"
# The stats API publishes no rate limit either; three seasons were read at this spacing.
_MLB_REQUEST_GAP_S = 1.0
# The store's columns and types: a game with no link stores NA in ``one`` and ``two``, and the
# string type keeps both text columns even then.
_STORE_DTYPES = {
    "game_id": "string",
    "date": "string",
    "one": "string",
    "two": "string",
    "links": "float64",
}
# The gamelog's player id column, which the store's ``one`` and ``two`` spell.
_PLAYER_ID = {"NBA": "PLAYER_ID", "NHL": "playerId", "MLB": "playerId", "WNBA": "PLAYER_ID"}
# A pair of teammates' link is read over their last this many games together that the store
# holds, once ``LINK_MIN_GAMES`` of them are in (docs/handoffs/pair-correlation.md §5).
LINK_WINDOW = 15
LINK_MIN_GAMES = 5


def update(stats: dict[str, Stats], budget_s: float = BUDGET_S) -> int:
    """Fetch and store the links of each game since ``FIRST_DATE`` the store lacks, newest first.

    One request a game, in each league of ``PLAY_STORES`` that ``stats`` holds; the others are
    passed over. The games the simulation's play-by-play store lacks are fetched too, and each
    payload goes to whichever store lacks its game; a league outside ``LEAGUES`` keeps no
    links. No new game starts once ``budget_s`` seconds have passed since the call began, nor
    in a league after ``_MAX_FAILURES_IN_A_ROW`` of its fetches in a row fail; a failed game is
    logged and left for the next run. A league's fetched games are written once, at its end,
    the links first: a failure in the simulation's store costs them nothing.

    Args:
        stats: Each league's ``Stats`` with its gamelog loaded, by league, as reflect holds them.
        budget_s: Seconds into the call after which no new game is started.

    Returns:
        How many games' links were stored.
    """
    deadline = monotonic() + budget_s
    stored_games = 0
    for league in sorted(stats.keys() & PLAY_STORES.keys()):
        keys, gamelog = stats[league].log_strings, stats[league].gamelog
        path = LEAGUES_DIR / league.lower() / "pair_links.parquet"
        try:
            stored = pd.read_parquet(path)
        except FileNotFoundError:
            stored = pd.DataFrame(columns=list(_STORE_DTYPES)).astype(_STORE_DTYPES)
        games = _played(league, gamelog, keys)[["game_id", "date"]].drop_duplicates("game_id")
        games = games[games["date"] >= FIRST_DATE].sort_values(["date", "game_id"], ascending=False)
        days = dict(zip(games["game_id"], games["date"], strict=True))
        # A league that keeps no links is fetched for the simulation's store alone.
        unlinked = set(days) - set(stored["game_id"]) if league in LEAGUES else set()
        if league == "NBA":
            players = gamelog.drop_duplicates("PLAYER_ID")
            names = dict(zip(players["PLAYER_ID"], players[keys["player"]], strict=True))
            parse = partial(_nba_links, names=names)
        else:
            parse = _nhl_links
        unsimulated = play_store.lacking(league, days)
        missing = [game_id for game_id in days if game_id in unlinked | unsimulated]
        fetched, payloads = [], {}
        for game_id, payload in play_by_plays(
            league, tqdm(missing, desc=f"{league} pair links", unit="game"), deadline
        ):
            if game_id in unlinked:
                fetched.append(parse(payload, days[game_id]))
            if game_id in unsimulated:
                payloads[game_id] = payload
        if fetched:
            atomic_write_parquet(pd.concat([stored, *fetched], ignore_index=True), path)
        stored_games += len(fetched)
        if payloads:
            guarded(PLAY_STORES[league].update, league, payloads.items(), gamelog)
    return stored_games


def play_by_plays(
    league: str, games: Iterable[str], deadline: float = inf
) -> Iterator[tuple[str, dict]]:
    """Each of ``games`` with its play-by-play payload, one request a game, in their order.

    A game whose fetch fails is logged and passed over. No game is asked for once
    ``deadline`` (a ``monotonic`` time) has passed, nor after ``_MAX_FAILURES_IN_A_ROW``
    fetches in a row fail: a block or an outage is not hammered.
    """
    fetch = _FETCHES[league]
    failures = 0
    for game_id in games:
        if monotonic() >= deadline:
            return
        payload = fetch(game_id)
        if payload:
            failures = 0
            yield game_id, payload
            continue
        failures += 1
        logger.warning(
            f"{league} play-by-play of game {game_id} unavailable ({failures} in a row); "
            "the next run tries it again"
        )
        if failures == _MAX_FAILURES_IN_A_ROW:
            return


def trailing(league: str, log: pd.DataFrame, keys: Mapping[str, str]) -> pd.DataFrame:
    """Each pair of teammates' link through every game of theirs together the store holds.

    A row's ``link`` is the links from ``one`` to ``two`` a game (the NHL's shared goals, either
    way) over the two's last ``LINK_WINDOW`` such games through the row's, read once
    ``LINK_MIN_GAMES`` of them are in. It counts the row's own game: a read going into a date
    takes each pair's last row before it. A game the store lacks is no game together.

    Args:
        league: The gamelog's league.
        log: Its gamelog, one row a player's game.
        keys: Its ``Stats.log_strings``.

    Returns:
        ``one`` and ``two`` (player names as the gamelog spells them), ``date`` (``YYYY-MM-DD``)
        and ``link``, oldest first; no row for a league without a store.
    """
    columns = ["one", "two", "date", "link"]
    try:
        store = pd.read_parquet(LEAGUES_DIR / league.lower() / "pair_links.parquet")
    except FileNotFoundError:
        return pd.DataFrame(columns=columns)
    played = _played(league, log, keys)
    played = played[played["game_id"].isin(store["game_id"])]
    together = played.merge(played, on=["game_id", "date", "team"], suffixes=("_one", "_two"))
    links = store.dropna(subset="one").rename(columns={"one": "id_one", "two": "id_two"})
    if league == "NHL":
        links = pd.concat([links, links.rename(columns={"id_one": "id_two", "id_two": "id_one"})])
    together = (
        together[together["id_one"] != together["id_two"]]
        .merge(links, how="left", on=["game_id", "date", "id_one", "id_two"])
        .fillna({"links": 0.0})
        .sort_values("date")
    )
    by_pair = together.groupby(["id_one", "id_two"], sort=False)["links"]
    rolling = by_pair.rolling(LINK_WINDOW, min_periods=LINK_MIN_GAMES).mean()
    together["link"] = rolling.droplevel([0, 1])
    read = together.dropna(subset="link").rename(columns={"name_one": "one", "name_two": "two"})
    return read[columns].reset_index(drop=True)


def _played(league: str, log: pd.DataFrame, keys: Mapping[str, str]) -> pd.DataFrame:
    """A gamelog's rows as the store spells them.

    ``game_id``, ``date`` (``YYYY-MM-DD``), ``team``, and the player's ``id`` and ``name``.
    """
    return pd.DataFrame(
        {
            "game_id": log[keys["game"]].astype(str),
            # The day alone: the NBA's gamelog writes 2026-11-21T00:00:00.
            "date": log[keys["date"]].astype(str).str[:10],
            "team": log[keys["team"]],
            "id": log[_PLAYER_ID[league]].astype(str),
            "name": log[keys["player"]],
        }
    )


def _stats_play_by_play(host: nba_client.StatsHost, game_id: str) -> dict:
    """The game's ``PlayByPlayV3`` payload off ``host``, or ``{}`` once ``nba_client`` gives up on it."""
    try:
        return nba_client.fetch(playbyplayv3.PlayByPlayV3, host=host, game_id=game_id).get_dict()
    except nba_client.NBAStatsError:
        return {}


def _nhl_play_by_play(game_id: str) -> dict:
    """api-web's play-by-play of the game, or ``{}`` when the one attempt fails."""
    sleep(_NHL_REQUEST_GAP_S)
    return scraper.get(NHL_PLAY_BY_PLAY_URL.format(game=game_id), max_attempts=1)


def _mlb_play_by_play(game_id: str) -> dict:
    """The stats API's play-by-play of the game, or ``{}`` when the one attempt fails."""
    sleep(_MLB_REQUEST_GAP_S)
    return scraper.get(MLB_PLAY_BY_PLAY_URL.format(game=game_id), max_attempts=1)


# Each league's fetch of one game's play-by-play: the WNBA's is the NBA's endpoint on its own host.
_FETCHES = {
    "NBA": partial(_stats_play_by_play, nba_client.NBA_HOST),
    "NHL": _nhl_play_by_play,
    "MLB": _mlb_play_by_play,
    "WNBA": partial(_stats_play_by_play, nba_client.WNBA_HOST),
}


def _nba_links(payload: dict, day: str, names: dict[int, str]) -> pd.DataFrame:
    """A game's assists, counted by passer and scorer.

    A made shot's description names its passer by last name, with the start of his first name
    where two teammates share it. He is resolved among his team's players with an action in the
    game by their full names in ``names`` (the gamelog's, by player id), both sides without
    accents, case, apostrophes or a generational suffix. A name that fits no one, or two, is
    left out and counted in one log line.
    """
    game = payload["game"]
    teams: dict[int, dict[int, str]] = {}
    for action in game["actions"]:
        person = action["personId"]
        if person in names:
            teams.setdefault(action["teamId"], {})[person] = pbp.plain(names[person])
    pairs, left_out = [], []
    for action in game["actions"]:
        found = pbp.ASSIST.search(action["description"])
        if action["actionType"] != "Made Shot" or found is None:
            continue
        passers = pbp.fitting(found.group(1), teams.get(action["teamId"], {}))
        if len(passers) == 1:
            pairs.append((str(passers[0]), str(action["personId"])))
        else:
            left_out.append(found.group(1))
    if left_out:
        logger.info(
            f"NBA game {game['gameId']}: {len(left_out)} assists left out, no single teammate "
            f"fits {', '.join(left_out)}"
        )
    return _store_rows(game["gameId"], day, pairs)


def _nhl_links(payload: dict, day: str) -> pd.DataFrame:
    """A game's goals two teammates both earned a point on off the power play, by pair.

    A goal's points go to its scorer and up to two assisters; a shootout goal earns none. A goal
    is on the power play when the scoring side has more skaters on the ice, so one scored with
    the goalie pulled for an extra attacker counts as one too.
    """
    away = payload["awayTeam"]["id"]
    pairs = []
    for play in payload["plays"]:
        if play["typeDescKey"] != "goal" or play["periodDescriptor"]["periodType"] == "SO":
            continue
        details, situation = play["details"], play["situationCode"]
        # The situation code's digits: away goalie, away skaters, home skaters, home goalie.
        away_skaters, home_skaters = int(situation[1]), int(situation[2])
        if details["eventOwnerTeamId"] == away:
            power_play = away_skaters > home_skaters
        else:
            power_play = home_skaters > away_skaters
        if power_play:
            continue
        earners = [
            details.get(key) for key in ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId")
        ]
        pairs.extend(combinations(sorted(str(player) for player in earners if player), 2))
    return _store_rows(str(payload["id"]), day, pairs)


def _store_rows(game_id: str, day: str, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """A game's rows in the store: one a pair with its count, or one blank row for no pair."""
    counts = Counter(pairs) or {(None, None): 0}
    return pd.DataFrame(
        [(game_id, day, one, two, links) for (one, two), links in counts.items()],
        columns=list(_STORE_DTYPES),
    ).astype(_STORE_DTYPES)
