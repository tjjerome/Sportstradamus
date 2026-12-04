"""Pillar 3: the game simulation's price of each offer, ``Sim Prob``.

``Sim Prob`` is the simulation's chance that the side ``Bet`` names wins, at the offer's own
line (the side convention of ``Win Prob`` and ``Book Prob``); NaN where it did not simulate
the game or the game does not hold the player. The EV fit weighs it beside the books and the
model (``blend.live_fit``).

A game is simulated once, at ``run.N_SIMS`` games, and kept (``store``). What follows keeps
every scoring run inside its time without ever simulating fewer:

- A run rebuilds each game's inputs as of its own moment and simulates the game afresh only
  where they changed: a player ruled out or back, new games in the gamelog, a new weekly
  table.
- A line move changes no input. Each run weighs the stored games to the books' team totals
  as they now stand (``anchor.reanchor``), and simulates afresh only where so few of them
  would still count that the price would be read off under ``EFFECTIVE_FLOOR``.
- ``reflect`` simulates every game of the days ahead overnight (``prewarm``), and a run
  stops simulating after ``RUN_BUDGET_S``: a game left over is read off its stored games.

Anything the simulation fits recurs inside ``reflect`` (nightly) or ``meditate`` (weekly),
never as a manual step; a meditate output it reads on prod goes into
``scripts/sync_to_prod.sh``.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from sportstradamus.helpers.archive import archive_market
from sportstradamus.simulation import anchor, store
from sportstradamus.simulation.draws import chance_over, market_values, stat_weights
from sportstradamus.simulation.football import live as football
from sportstradamus.simulation.inputs import Game, book_totals
from sportstradamus.simulation.run import Simulated, anchored, simulate_game
from sportstradamus.simulation.store import Stored
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats

# What a scoring run stamps on each offer.
COLS: list[str] = ["Sim Prob"]
# Each simulated league's module. It gives ``load`` (the league from its ``Stats``),
# ``games`` (the season's), ``inputs`` (a game's, as of a moment), ``as_of`` (the league
# with the games before a day alone), ``simulate`` (the engine) and ``TEAM_TOTAL_BAND``
# (the team totals a book may quote before a game); a loaded league holds its
# ``rates["book_weight"]``.
LEAGUES = {"NFL": football}
# Seconds of full simulation one scoring run may spend, both platforms' calls together. The
# overnight pre-warm leaves a run only what the day's news changed; this caps a day when
# everything changed at once.
RUN_BUDGET_S = 120.0
# Simulated games a stored simulation must still be worth once weighed to a moved line
# (``anchor.effective_number``). Under it the game is simulated afresh at the new line.
EFFECTIVE_FLOOR = 8_000
# The archive's market of a book's implied team total.
TEAM_TOTALS = "Totals"
# A game's date is its day in this zone.
GAME_DAY_ZONE = "US/Eastern"
# How far ahead of a game the boards post its players, at the longest.
PREWARM_AHEAD = pd.Timedelta(days=7)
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
        leagues: Each league as loaded, by code.
        spent: Seconds of full simulation so far.
    """

    leagues: dict = field(default_factory=dict)
    spent: float = 0.0


@lru_cache(maxsize=1)
def _run(scored_at: pd.Timestamp) -> _Run:
    """The run stamped ``scored_at``; the run before it is forgotten."""
    return _Run()


def stamp(
    offers: pd.DataFrame, scored_at: pd.Timestamp, stats: Mapping[str, Stats], archive
) -> pd.DataFrame:
    """``COLS`` for one scoring run's offers, on ``offers``' index.

    A league's failure is logged and leaves its offers NaN: the pillar must cost the board,
    and another league, nothing.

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
            chances = _guarded(_stamp_league, code, rows, scored_at, stats[code], archive)
            if chances is not None:
                stamped.loc[rows.index, "Sim Prob"] = chances
    return stamped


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
    today = now.tz_localize("UTC").tz_convert(GAME_DAY_ZONE).normalize().tz_localize(None)
    for code in LEAGUES.keys() & stats.keys():
        _guarded(_prewarm_league, code, now, today, stats[code], archive)
    store.prune(today)


def fill_history(
    history: pd.DataFrame, stats: Mapping[str, Stats], archive, since: pd.Timestamp
) -> pd.DataFrame:
    """History with ``Sim Prob`` filled on the games no scoring run simulated.

    A game scored before the simulation served, or by a run whose simulation failed, is
    priced as that run could have priced it: on the roster, the injury report and the
    books' team totals as of its ``Scored At``, and the games stored by then. Only the weekly
    table is today's. A game some row of the run has a price for was simulated then, and its
    blank rows are players it could not price.

    Runs are taken newest first until ``FILL_BUDGET_S`` is spent. Nothing is stored.

    Args:
        history: The history frame.
        stats: The loaded ``Stats`` by league.
        archive: A loaded ``Archive``.
        since: The first game date to fill, the oldest the EV fit reads. No row dated
            before ``FIRST_CAPTURE`` is filled either way.
    """
    recent = history[pd.to_datetime(history["Date"]) >= max(since, FIRST_CAPTURE)]
    deadline = perf_counter() + FILL_BUDGET_S
    fills = [
        _guarded(_fill_league, code, rows, stats[code], archive, deadline)
        for code, rows in recent.groupby("League")
        if code in LEAGUES and code in stats
    ]
    filled = pd.concat([pd.Series(dtype=float), *(fill for fill in fills if fill is not None)])
    stamped = history.reindex(columns=COLS)["Sim Prob"]
    return history.assign(**{"Sim Prob": stamped.fillna(filled.reindex(history.index))})


def _guarded(step: Callable, code: str, *args):
    """One league's ``step``; a failure is logged with its traceback and returns None."""
    try:
        return step(code, *args)
    except FileNotFoundError as missing:
        # A box the weekly table or the period store has yet to reach.
        logger.warning(f"[{code}] simulation not set up on this box: no {missing.filename}")
    except Exception:
        logger.exception(f"[{code}] simulation failed in {step.__name__}")
    return None


def _stamp_league(
    code: str, offers: pd.DataFrame, scored_at: pd.Timestamp, stat_data: Stats, archive
) -> pd.Series:
    """``Sim Prob`` of one league's offers, each game simulated only where it must be."""
    module, run = LEAGUES[code], _run(scored_at)
    if code not in run.leagues:
        run.leagues[code] = module.load(stat_data)
    ids, games = _named_games(module, stat_data, offers)
    named = [(games[game_id], rows) for game_id, rows in offers.groupby(ids)]
    # Where the budget runs out, the games never simulated have had it first, then the
    # earliest: only a game never simulated is left with no price at all.
    named.sort(key=lambda pair: (store.path_of(pair[0]).exists(), pair[0].date))
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, {game.date for game, _ in named})
    chances = pd.Series(np.nan, offers.index)
    afresh = 0
    for game, rows in named:
        start = perf_counter()
        simulated, fresh = _simulation(
            module,
            run.leagues[code],
            game,
            scored_at,
            quotes,
            store.read(game),
            run.spent < RUN_BUDGET_S,
        )
        if fresh is not None:
            store.write(game, fresh)
            run.spent += perf_counter() - start
            afresh += 1
        if simulated is not None:
            chances[rows.index] = _chances(simulated, rows)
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
        game for game in module.games(stat_data) if today <= game.date <= today + PREWARM_AHEAD
    ]
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, {game.date for game in ahead})
    start, afresh = perf_counter(), 0
    for game in ahead:
        _, fresh = _simulation(module, league, game, now, quotes, store.read(game), True)
        if fresh is not None:
            store.write(game, fresh)
            afresh += 1
    logger.info(
        f"[{code}] simulation pre-warm: {afresh} of {len(ahead)} games simulated afresh "
        f"in {perf_counter() - start:.0f} s"
    )


def _fill_league(
    code: str, rows: pd.DataFrame, stat_data: Stats, archive, deadline: float
) -> pd.Series:
    """``Sim Prob`` of one league's history rows whose run simulated no game of theirs."""
    module = LEAGUES[code]
    league = module.load(stat_data)
    offers = rows.assign(Market=[archive_market(code, market) for market in rows["Market"]])
    ids, games = _named_games(module, stat_data, offers)
    runs = pd.MultiIndex.from_arrays([offers["Scored At"], ids])
    simulated_then = runs.isin(runs[offers["Sim Prob"].notna().to_numpy()])
    pending = offers[ids.notna().to_numpy() & ~simulated_then]
    quotes = archive.get_team_quotes(code, TEAM_TOTALS, set(pd.to_datetime(pending["Date"])))
    kept: dict[str, Stored] = {}
    chances = [pd.Series(dtype=float)]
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
            simulated, fresh = _simulation(
                module, then, games[game_id], scored_at, quotes, kept.get(game_id), True
            )
            if fresh is not None:
                kept[game_id] = fresh
            chances.append(_chances(simulated, game_rows))
    logger.info(f"[{code}] simulation fill: {sum(map(len, chances))} history rows read")
    return pd.concat(chances)


def _simulation(
    module,
    league,
    game: Game,
    at: pd.Timestamp,
    quotes: pd.DataFrame,
    stored: Stored | None,
    may_simulate: bool,
) -> tuple[Simulated | None, Stored | None]:
    """A game's simulated games as a run at ``at`` reads them.

    The stored games stand while their inputs do and, weighed to the books' team totals as
    the run sees them, are still worth ``EFFECTIVE_FLOOR`` of them. Otherwise the game is
    simulated afresh at those totals where ``may_simulate``; where not, the stored games are
    read behind their news, at the new totals.

    Returns:
        The simulated games, None where none are stored and none may be simulated; and the
        simulation to keep where the game was simulated afresh.
    """
    inputs = module.inputs(league, game, at)
    book = book_totals(quotes, game, at, module.TEAM_TOTAL_BAND)
    weight = league.rates["book_weight"]
    print_of_inputs = store.fingerprint(inputs)
    held = None
    if stored is not None:
        held = anchored(stored.draws, stored.strength, stored.own, book, weight)
        stands = stored.fingerprint == print_of_inputs
        if stands and anchor.effective_number(held.weights) >= EFFECTIVE_FLOOR:
            return held, None
    if may_simulate:
        simulated = simulate_game(module.simulate, inputs, game, book, weight)
        fresh = Stored(simulated.draws, simulated.strength, simulated.own, print_of_inputs, at)
        return simulated, fresh
    read_off = "no price" if stored is None else f"read off {stored.simulated_at:%m-%d %H:%M}'s"
    logger.warning(
        f"[{game.league}] {game.away}@{game.home} {game.date:%m-%d}: over the run's "
        f"simulation budget, {read_off}"
    )
    return held, None


def _named_games(module, stat_data: Stats, offers: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Each offer's game: the one its team plays on its date.

    Returns:
        By offer, the game's id, None where the schedule holds no such game; and the season's
        games by id.
    """
    games = module.games(stat_data)
    id_of = {(game.date, team): game.game_id for game in games for team in (game.away, game.home)}
    keys = zip(pd.to_datetime(offers["Date"]), offers["Team"], strict=True)
    ids = pd.Series([id_of.get(key) for key in keys], offers.index, dtype=object)
    return ids, {game.game_id: game for game in games}


def _chances(simulated: Simulated, offers: pd.DataFrame) -> pd.Series:
    """``Sim Prob`` of one game's offers, off its simulated games.

    NaN for a player the game does not list, one who sits in every simulated game, and a
    market its box cannot form.
    """
    draws = simulated.draws
    position = {name: at for at, name in enumerate(draws.players)}
    chances = pd.Series(np.nan, offers.index)
    listed = offers[offers["Player"].isin(position)]
    for market, rows in listed.groupby("Market"):
        weights = stat_weights(market, draws.stats, draws.scoring)
        if weights is None:
            continue
        players = rows["Player"].map(position).to_numpy()
        values, share = market_values(draws, players, weights, simulated.weights)
        over = chance_over(values, share, rows["Line"].to_numpy(float))
        chances[rows.index] = np.where(rows["Bet"] == "Over", over, 1 - over)
    return chances
