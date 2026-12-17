"""Pillar 3: the game simulation's price of each offer: ``Sim Prob`` and ``Sim Mean``.

``Sim Prob`` is the simulation's chance that the side ``Bet`` names wins, at the offer's own
line (the side convention of ``Win Prob`` and ``Book Prob``); NaN where it did not simulate
the game or the game does not hold the player. The EV fit weighs it beside the books and the
model (``blend.live_fit``). ``Sim Mean`` is the offer's market mean over the same simulated
games, the same on both sides of a line, and NaN where ``Sim Prob`` is. ``legs`` holds the
whole distribution each player-market of a run was priced off.

A game is simulated once, at ``run.N_SIMS`` games, and kept (``store``). What follows keeps
every scoring run inside its time without ever simulating fewer:

- A run rebuilds each game's inputs as of its own moment and simulates the game afresh only
  where they changed: a player ruled out or back, new games in the gamelog, a new weekly
  table.
- A line move changes no input. Each run weighs the stored games to the books' team totals
  as they now stand (``anchor.meet_book``), and simulates afresh only where so few of them
  would still count that the price would be read off under ``run.EFFECTIVE_FLOOR``.
- ``reflect`` simulates every game of the days ahead overnight (``prewarm``), and a run
  stops simulating after ``RUN_BUDGET_S``: a game left over is read off its stored games.

A league's failure at any of these costs the others nothing and goes on record
(``failures``).

Once the night's games are stored, ``monitor`` replays each finished one on the table that
served it and ``health`` judges those replays and the pillar's plumbing. A caller imports
the two itself: they read the validation, which imports the scorecard in ``training``, which
imports this package.

Anything the simulation fits recurs inside ``reflect`` (nightly) or ``meditate`` (weekly),
never as a manual step; a meditate output it reads on prod goes into
``scripts/sync_to_prod.sh``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from sportstradamus.helpers import BOARD_TEAMS
from sportstradamus.helpers.archive import archive_market
from sportstradamus.helpers.io import (
    SIM_LEG_KEYS,
    SIM_SCORES_PATH,
    _atomic_write_parquet,
    read_parquet_safe,
)
from sportstradamus.simulation import game_lines, snapshot, store
from sportstradamus.simulation.basketball import live as basketball
from sportstradamus.simulation.failures import guarded
from sportstradamus.simulation.football import live as football
from sportstradamus.simulation.inputs import TEAM_TOTALS, Game, named_games
from sportstradamus.simulation.run import Simulated, chances_and_legs, offer_chances, read_game
from sportstradamus.simulation.store import Stored
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats

# What a scoring run stamps on each offer.
COLS: list[str] = ["Sim Prob", "Sim Mean"]
# Each simulated league's module. It gives ``stats`` (its ``Stats``, loaded as a reader that
# writes nothing), ``load`` (the league from its ``Stats``), ``games`` (the season's),
# ``inputs`` (a game's, as of a moment), ``as_of`` (the league with the games before a day
# alone), ``simulate`` (the engine), ``TEAM_TOTAL_BAND`` (the team totals a book may quote
# before a game), ``PREWARM_AHEAD`` (how far ahead of a game the boards post its players, at
# the longest), ``update`` (the nightly store of the games played), ``due`` (why the weekly
# table wants a refit, or None), ``refit`` (the weekly table), ``held_fit`` (what the table
# held says of its fit, or None), ``stored_games`` (those the store holds, and for a league
# played outdoors whether the weather history holds each) and ``KNOWN_STATUSES`` (the injury
# report statuses it has been seen to read); a loaded league holds its
# ``rates["book_weight"]``.
LEAGUES = {"NFL": football, "NBA": basketball}
# Seconds of full simulation one scoring run may spend, both platforms' calls together. The
# overnight pre-warm leaves a run only what the day's news changed; this caps a day when
# everything changed at once.
RUN_BUDGET_S = 120.0
# A game's date is its day in this zone.
GAME_DAY_ZONE = "US/Eastern"
# The first day a run's injury report was captured. No earlier row can be priced as its
# run saw the game.
FIRST_CAPTURE = pd.Timestamp("2026-11-13")
# Seconds one night's fill of history may take. A backlog fills newest first over a few
# nights; after that the fill finds nothing to do.
FILL_BUDGET_S = 900.0
# The nightly update (reflect, 2am Central, done within two hours) has stored a day's games
# by this long after the midnight UTC that follows them.
NIGHTLY_STORE_LAG = pd.Timedelta(hours=10)


@dataclass
class _Run:
    """What the calls of one scoring run, one a platform, share.

    Attributes:
        leagues: Each league and schedule as loaded, by code.
        games: Each game the run has read, by league code and game id: the date its offers
            carry, and its simulated games as the run reads them.
        legs: Each priced player-market's ``(values, mass)`` (``chances_and_legs``), by league
            code, the date its offers carry, player and stat.
        spent: Seconds of full simulation so far.
    """

    leagues: dict = field(default_factory=dict)
    games: dict[tuple[str, str], tuple[str, Simulated]] = field(default_factory=dict)
    legs: dict = field(default_factory=dict)
    scores: list[dict] = field(default_factory=list)
    forecasts: dict[str, dict[str, game_lines.Forecast]] = field(default_factory=dict)
    spent: float = 0.0
    game_aliases: dict[tuple[str, str], str] = field(default_factory=dict)

    def remember(
        self, game: Game, offer_date: str, simulated: Simulated, scored_at: pd.Timestamp
    ) -> None:
        code = game.league
        forecast = self.forecasts[code].get(game.game_id)
        if game.start is not None and scored_at < game.start:
            full = simulated.weights @ simulated.draws.score
            half = simulated.weights @ simulated.draws.first_score
            self.scores.append(
                {
                    "league": code,
                    "game_id": game.game_id,
                    "scored_at": scored_at,
                    "book_total": np.nan if forecast is None else forecast.total,
                    "book_margin": np.nan if forecast is None else forecast.margin,
                    "book_home": np.nan if forecast is None else forecast.book_home,
                    "sim_home_win": simulated.weights
                    @ (simulated.draws.score[:, 1] > simulated.draws.score[:, 0]),
                    "sim_away_score": full[0],
                    "sim_home_score": full[1],
                    "sim_away_first": half[0],
                    "sim_home_first": half[1],
                }
            )
        if forecast is not None:
            simulated = game_lines.calibrated(simulated, forecast)
        self.games[code, game.game_id] = (offer_date, simulated)


@lru_cache(maxsize=1)
def _run(scored_at: pd.Timestamp) -> _Run:
    """The run stamped ``scored_at``; the run before it is forgotten."""
    return _Run()


def stamp(
    offers: pd.DataFrame, scored_at: pd.Timestamp, stats: Mapping[str, Stats], archive
) -> pd.DataFrame:
    """``COLS`` for one scoring run's offers, on ``offers``' index.

    A league's failure is logged and leaves its offers NaN: the pillar must cost the board,
    and another league, nothing. Each priced game's legs are kept for ``legs``.

    Args:
        offers: A platform's scored records under history's column names (``League``,
            ``Date``, ``Team``, ``Player``, ``Line``, ``Bet``), with ``Market`` under the
            gamelog's name.
        scored_at: The run's stamp: the games are read as of it.
        stats: The loaded ``Stats`` by league; a league without one is not simulated.
        archive: A loaded ``Archive``.
    """
    stamped = pd.DataFrame(np.nan, index=offers.index, columns=COLS)
    for code, rows in offers.groupby("League"):
        if code in LEAGUES and code in stats:
            chances = guarded(_stamp_league, code, rows, scored_at, stats[code], archive)
            if chances is not None:
                stamped.loc[rows.index] = chances
    return stamped


def legs(scored_at: pd.Timestamp) -> pd.DataFrame:
    """Each player-market's simulated distribution that the run stamped ``scored_at`` has read.

    Every ``stamp`` call of the run feeds it, one a platform: a player-market two platforms
    post has one row.

    Args:
        scored_at: The run's stamp, as ``stamp`` was given it. A stamp no run holds starts a
            new run and forgets the last (``_run``).

    Returns:
        ``League``, ``Date`` (as the offers carry it), ``Player``, ``Stat`` (the offers'
        ``Market``), ``Values`` (the market's simulated values to ``run.LEG_DECIMALS``, unique
        and rising) and ``Mass`` (the share of the player's weight at each); no rows where the
        run has priced nothing.
    """
    return pd.DataFrame(
        [(*key, *leg) for key, leg in _run(scored_at).legs.items()],
        columns=[*SIM_LEG_KEYS, "Values", "Mass"],
    )


def games(scored_at: pd.Timestamp) -> pd.DataFrame:
    """Each game the run stamped ``scored_at`` has read: its scores and game lines.

    Args:
        scored_at: The run's stamp, as ``stamp`` was given it. A stamp no run holds starts a
            new run and forgets the last (``_run``).

    Returns:
        ``snapshot.game_rows``: one row a game, ``Date`` as the offers carry it; no rows where
        the run has read no game.
    """
    return snapshot.game_rows(_run(scored_at).games)


def record_scores(scored_at: pd.Timestamp) -> None:
    """Retain the last pregame means before calibration for the weekly bias estimate."""
    records = _run(scored_at).scores
    if not records:
        return
    existing = read_parquet_safe(SIM_SCORES_PATH)
    combined = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
    latest = combined.sort_values("scored_at").drop_duplicates(["league", "game_id"], keep="last")
    _atomic_write_parquet(latest, SIM_SCORES_PATH)


def game_draws(scored_at: pd.Timestamp, league: str, game_id: str) -> Simulated | None:
    """The in-memory simulated game shared by pricing and same-game correlation."""
    run = _run(scored_at)
    official = run.game_aliases.get((league, game_id), game_id)
    game = run.games.get((league, official))
    return None if game is None else game[1]


def update(stats: Mapping[str, Stats]) -> None:
    """Store the games each simulated league has played since its store was last updated.

    ``reflect`` runs it nightly, ahead of ``fill_history`` and ``prewarm``, which read the
    store. A league's failure is logged and costs no other league its update.

    Args:
        stats: The loaded ``Stats`` by league, their gamelogs updated.
    """
    for code in LEAGUES.keys() & stats.keys():
        guarded(_update_league, code, stats[code])


def refit_due(stats: Mapping[str, Stats], now: pd.Timestamp) -> None:
    """Refit each simulated league's weekly table where one is due.

    Run it after ``update``, whose store says whether games have come in since the table's
    fit. A league's failure is logged and costs no other league its refit; its table stays.

    Args:
        stats: The loaded ``Stats`` by league, their gamelogs updated.
        now: Naive UTC.
    """
    for code in LEAGUES.keys() & stats.keys():
        guarded(_refit_if_due, code, stats[code], now)


def game_day(now: pd.Timestamp) -> pd.Timestamp:
    """The day, at midnight, that ``now`` (naive UTC) falls on where games are dated."""
    return now.tz_localize("UTC").tz_convert(GAME_DAY_ZONE).normalize().tz_localize(None)


def prewarm(stats: Mapping[str, Stats], archive, now: pd.Timestamp) -> None:
    """Simulate every game of the days ahead that its inputs have left behind.

    ``reflect`` runs it last, once the night's games are stored, so the morning's first
    scoring run finds every game simulated and simulates only what the news since changed.
    A stored game whose day has passed is deleted.

    Args:
        stats: The loaded ``Stats`` by league.
        archive: A loaded ``Archive``.
        now: The moment the games are read as of, UTC.
    """
    today = game_day(now)
    for code in LEAGUES.keys() & stats.keys():
        guarded(_prewarm_league, code, now, today, stats[code], archive)
    store.prune(today)


def fill_history(
    history: pd.DataFrame, stats: Mapping[str, Stats], archive, since: pd.Timestamp
) -> pd.DataFrame:
    """History with ``COLS`` filled on the games no scoring run simulated.

    A game scored before the simulation served, or by a run whose simulation failed, is
    priced as that run could have priced it: on the roster, the injury report and the
    books' team totals as of its ``Scored At``, and the games stored by then. Only the weekly
    table is today's. A game some row of the run has a ``Sim Prob`` for was simulated then,
    and its blank rows are players it could not price. A value a row holds is never replaced.

    Runs are taken newest first until ``FILL_BUDGET_S`` is spent. Nothing is stored.

    Args:
        history: The history frame.
        stats: The loaded ``Stats`` by league.
        archive: A loaded ``Archive``.
        since: The first game date to fill, the oldest the EV fit reads. No row dated
            before ``FIRST_CAPTURE`` is filled either way.
    """
    # A history written before a column was stamped does not hold it.
    history = history.assign(**history.reindex(columns=COLS))
    recent = history[pd.to_datetime(history["Date"]) >= max(since, FIRST_CAPTURE)]
    deadline = perf_counter() + FILL_BUDGET_S
    fills = [
        guarded(_fill_league, code, rows, stats[code], archive, deadline)
        for code, rows in recent.groupby("League")
        if code in LEAGUES and code in stats
    ]
    empty = pd.DataFrame(columns=COLS, dtype=float)
    filled = pd.concat([empty, *(fill for fill in fills if fill is not None)])
    return history.assign(**history[COLS].fillna(filled.reindex(history.index)))


def _update_league(code: str, stat_data: Stats) -> None:
    """Bring one league's store up to date, and log what it took."""
    start = perf_counter()
    LEAGUES[code].update(stat_data)
    logger.info(f"[{code}] simulation store updated in {perf_counter() - start:.0f} s")


def _refit_if_due(code: str, stat_data: Stats, now: pd.Timestamp) -> None:
    """Refit one league's weekly table where it is due, saying why."""
    module = LEAGUES[code]
    reason = module.due(stat_data, now)
    if reason is not None:
        logger.info(f"[{code}] simulation table due: {reason}")
        module.refit(stat_data)


def _stamp_league(
    code: str, offers: pd.DataFrame, scored_at: pd.Timestamp, stat_data: Stats, archive
) -> pd.DataFrame:
    """``COLS`` of one league's offers, each game simulated only where it must be.

    The legs reach the run only once every game is read: a league that fails part-way leaves
    its offers NaN, and no leg may stand for a price that never reached the board.
    """
    module, run = LEAGUES[code], _run(scored_at)
    if code not in run.leagues:
        league = module.load(stat_data)
        by_id = {game.game_id: game for game in module.games(stat_data)}
        today = game_day(scored_at)
        upcoming = [game for game in by_id.values() if game.date >= today]
        run.forecasts[code] = game_lines.forecasts(stat_data, upcoming, scored_at)
        run.leagues[code] = league, by_id
    league, by_id = run.leagues[code]
    ids = named_games(by_id.values(), offers, BOARD_TEAMS.get(code, {}))
    named = [(by_id[game_id], rows) for game_id, rows in offers.groupby(ids)]
    if "Game Window" in offers:
        for game, rows in named:
            aliases = rows.loc[rows["Game Window"].notna(), "Game ID"].unique()
            run.game_aliases.update({(code, alias): game.game_id for alias in aliases})
    # Where the budget runs out, the games never simulated have had it first, then the
    # earliest: only a game never simulated is left with no price at all.
    named.sort(key=lambda pair: (store.path_of(pair[0]).exists(), pair[0].date))
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, {game.date for game, _ in named})
    chances = pd.DataFrame(np.nan, offers.index, COLS)
    league_legs = {}
    afresh = 0
    for game, rows in named:
        key, offer_date = (code, game.game_id), rows["Date"].iloc[0]
        if key not in run.games:
            inputs = module.inputs(league, game, scored_at)
            start, may_simulate = perf_counter(), run.spent < RUN_BUDGET_S
            simulated, fresh = read_game(
                module, league, game, inputs, scored_at, quotes, store.read(game), may_simulate
            )
            if fresh is not None:
                store.write(game, fresh)
                run.spent += perf_counter() - start
                afresh += 1
            if simulated is None:
                continue
            run.remember(game, offer_date, simulated, scored_at)
        chances.loc[rows.index], game_legs = chances_and_legs(run.games[key][1], rows)
        for leg in game_legs.itertuples(index=False):
            league_legs[code, offer_date, leg.Player, leg.Market] = (leg.Values, leg.Mass)
    run.legs.update(league_legs)
    logger.info(
        f"[{code}] simulation: {len(named)} games read, {afresh} simulated afresh; "
        f"{run.spent:.0f} s of the run's {RUN_BUDGET_S:.0f} spent"
    )
    return chances


def _prewarm_league(
    code: str, now: pd.Timestamp, today: pd.Timestamp, stat_data: Stats, archive
) -> None:
    """Simulate one league's games of the days ahead where their stored games fell behind."""
    module = LEAGUES[code]
    league = module.load(stat_data)
    ahead = [
        game
        for game in module.games(stat_data)
        if today <= game.date <= today + module.PREWARM_AHEAD
    ]
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, {game.date for game in ahead})
    start, afresh = perf_counter(), 0
    for game in ahead:
        inputs = module.inputs(league, game, now)
        _, fresh = read_game(module, league, game, inputs, now, quotes, store.read(game), True)
        if fresh is not None:
            store.write(game, fresh)
            afresh += 1
    logger.info(
        f"[{code}] simulation pre-warm: {afresh} of {len(ahead)} games simulated afresh "
        f"in {perf_counter() - start:.0f} s"
    )


def _fill_league(
    code: str, rows: pd.DataFrame, stat_data: Stats, archive, deadline: float
) -> pd.DataFrame:
    """``COLS`` of one league's history rows whose run simulated no game of theirs."""
    module, start = LEAGUES[code], perf_counter()
    league = module.load(stat_data)
    offers = rows.assign(Market=[archive_market(code, market) for market in rows["Market"]])
    by_id = {game.game_id: game for game in module.games(stat_data)}
    ids = named_games(by_id.values(), offers, BOARD_TEAMS.get(code, {}))
    runs = pd.MultiIndex.from_arrays([offers["Scored At"], ids])
    simulated_then = runs.isin(runs[offers["Sim Prob"].notna().to_numpy()])
    # Today's weekly table cannot stand in for a missing published game probability.
    games = offers.reindex(columns=["Game Market"])["Game Market"].notna()
    pending = offers[ids.notna().to_numpy() & ~simulated_then & ~games.to_numpy()]
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, set(pd.to_datetime(pending["Date"])))
    kept: dict[str, Stored] = {}
    chances = [pd.DataFrame(columns=COLS, dtype=float)]
    # A row with no ``Scored At`` falls out here: groupby drops the missing key.
    by_run = sorted(pending.groupby("Scored At"), key=lambda pair: pair[0], reverse=True)
    for scored_at, run in by_run:
        if perf_counter() >= deadline:
            break
        then = module.as_of(league, (scored_at - NIGHTLY_STORE_LAG).normalize())
        named = run.groupby(ids[run.index])
        # Only the games this run names stay in memory for the next, older run.
        kept = {game_id: kept[game_id] for game_id in named.groups if game_id in kept}
        for game_id, game_rows in named:
            game = by_id[game_id]
            inputs = module.inputs(then, game, scored_at)
            simulated, fresh = read_game(
                module, then, game, inputs, scored_at, quotes, kept.get(game_id), True
            )
            if fresh is not None:
                kept[game_id] = fresh
            chances.append(offer_chances(simulated, game_rows))
    logger.info(
        f"[{code}] simulation fill: {sum(map(len, chances))} history rows read "
        f"in {perf_counter() - start:.0f} s"
    )
    return pd.concat(chances)
