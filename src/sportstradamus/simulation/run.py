"""One game, from its inputs to simulated games that meet the book's line."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.game_lines import game_results
from sportstradamus.helpers import key_rng
from sportstradamus.simulation import anchor, store
from sportstradamus.simulation.draws import GameDraws, chance_over, market_values, stat_weights
from sportstradamus.simulation.inputs import Game, book_totals, margin_spread
from sportstradamus.simulation.store import Stored
from sportstradamus.spiderLogger import logger

# Simulated games behind every price: a chance read off them is good to about half a point.
N_SIMS = 10_000
# Paired with a game's league, date and teams (``key_rng``): both platforms and every run
# read the same simulated games, and a game's price moves only when its inputs do.
SEED = 3
# Simulated games a stored simulation must still be worth once weighed to a moved line
# (``anchor.effective_number``). Under it the game is simulated afresh at the new line.
EFFECTIVE_FLOOR = 8_000
# Decimals a leg's values keep. The dashboard re-reads a player-market's simulated distribution
# from a small parquet sidecar: values to the cent lose nothing once binned to units downstream,
# and merging equal ones keeps the file small (an integer stat collapses to a few dozen values).
LEG_DECIMALS = 2


@dataclass(frozen=True)
class Simulated:
    """A game's simulated games, and what makes them meet a line.

    Attributes:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        targets: (2,) the mean scores the line asks of them (``anchor.meet_book``).
        weights: (simulations,) each simulated game's weight at the strength that meets
            ``targets`` (``anchor.weigh``).
        book: (2,) the book's implied team totals they were weighed to; None where no book
            quotes the game.
    """

    draws: GameDraws
    strength: np.ndarray
    own: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    book: np.ndarray | None


@dataclass(frozen=True)
class MarketRead:
    """One market of a game's offers, read off its simulated games once per player.

    Attributes:
        market: The market, under the gamelog's name.
        offers: Its offers, of the players the game lists.
        players: The distinct players among them, in the order they first appear.
        column: (offers,) each offer's player, as an index into ``players``.
        values: (simulations, players) ``market_values``.
        share: Their shares.
    """

    market: str
    offers: pd.DataFrame
    players: pd.Index
    column: np.ndarray
    values: np.ndarray
    share: np.ndarray


def simulate_game(
    simulate: Callable[..., GameDraws],
    inputs,
    game: Game,
    book: np.ndarray | None,
    book_weight: float,
    n_sims: int = N_SIMS,
    seed: int = SEED,
) -> Simulated:
    """Simulate a game at the strength that meets the book's line.

    Args:
        simulate: The league's engine: ``simulate(inputs, n_sims, rng)``.
        inputs: The engine's inputs, a dataclass with a (2,) ``strength``.
        game: The game; its league, date and teams seed every run.
        book: (2,) the book's implied team totals, away then home; None when no book quotes
            the game, and the engine's own expectation stands.
        book_weight: Weight on the book in the target (``anchor.meet_book``).
        n_sims: Simulated games.
        seed: Another seed draws other games of the same matchup: how far two runs' prices
            lie apart is the simulation's own noise.
    """
    key = f"{game.league}/{game.date:%Y-%m-%d}/{game.away}@{game.home}"

    def at(strength: np.ndarray, sims: int) -> GameDraws:
        shifted = replace(inputs, strength=inputs.strength + strength)
        return simulate(shifted, sims, key_rng(seed, key))

    strength, own = anchor.solve_strength(
        lambda shift: at(shift, anchor.PILOT_SIMS), book, book_weight
    )
    simulated = anchored(at(strength, n_sims), strength, own, book, book_weight)
    if anchor.effective_number(simulated.weights) >= EFFECTIVE_FLOOR / N_SIMS * n_sims:
        return simulated
    # The pilots' noise left these games further from the line than they can be read across
    # in full. They are a better pilot than any, so the game is simulated once more where
    # they point.
    _, shift = anchor.meet_book(simulated.draws, own, book, book_weight)
    return anchored(at(strength + shift, n_sims), strength + shift, own, book, book_weight)


def anchored(
    draws: GameDraws,
    strength: np.ndarray,
    own: np.ndarray,
    book: np.ndarray | None,
    book_weight: float,
) -> Simulated:
    """Simulated games weighed to meet the book's line as it now stands.

    Args:
        draws: The simulated games.
        strength: (2,) the strength shift they were simulated at.
        own: (2,) the engine's mean scores at no shift.
        book: (2,) the book's implied team totals; None when no book quotes the game.
        book_weight: Weight on the book in the target.
    """
    if book is None:
        # With no book the simulated games are their own target, and weigh alike.
        targets, shift = draws.score.astype(float).mean(axis=0), np.zeros(2)
    else:
        targets, shift = anchor.meet_book(draws, own, book, book_weight)
    weights = anchor.weigh(draws, shift)
    return Simulated(
        draws=draws, strength=strength, own=own, targets=targets, weights=weights, book=book
    )


def read_game(
    module,
    league,
    game: Game,
    inputs,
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

    Args:
        module: The league's module (``simulation.LEAGUES``).
        league: The league as its module loaded it.
        game: The game.
        inputs: The game's inputs as of ``at`` (the module's ``inputs``).
        at: The run's moment: the books' totals are read as of it.
        quotes: ``Archive.get_team_quotes`` of the league's team totals on the game's date.
        stored: The game's simulation kept from an earlier run, if any.
        may_simulate: Whether the run has time left to simulate.

    Returns:
        The simulated games, None where none are stored and none may be simulated; and the
        simulation to keep where the game was simulated afresh.
    """
    book = book_totals(quotes, game, at, module.TEAM_TOTAL_BAND, margin_spread(league.rates))
    weight = league.rates["book_weight"]
    fingerprint = store.fingerprint(inputs)
    held = None
    if stored is not None:
        held = anchored(stored.draws, stored.strength, stored.own, book, weight)
        stands = stored.fingerprint == fingerprint
        if stands and anchor.effective_number(held.weights) >= EFFECTIVE_FLOOR:
            return held, None
    if may_simulate:
        simulated = simulate_game(module.simulate, inputs, game, book, weight)
        fresh = Stored(simulated.draws, simulated.strength, simulated.own, fingerprint, at)
        return simulated, fresh
    read_off = "no price" if stored is None else f"read off {stored.simulated_at:%m-%d %H:%M}'s"
    logger.warning(
        f"[{game.league}] {game.away}@{game.home} {game.date:%m-%d}: over the run's "
        f"simulation budget, {read_off}"
    )
    return held, None


def chances_and_legs(
    simulated: Simulated, offers: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Offer probabilities and each player-market's distribution from the published game draws.

    Args:
        simulated: The game's simulated games.
        offers: Its offers: ``Player``, ``Market`` (the gamelog's name), ``Line`` and ``Bet``.

    Returns:
        ``Sim Prob`` and ``Sim Mean``; and a row for each player-market the game prices (its
        chance is not NaN, whatever the side or the line): ``Values``, the market's simulated
        values to ``LEG_DECIMALS``, unique and rising, and ``Mass``, the share of the player's
        weight at each, which sums to 1. A value only games he sat out held is left out.
    """
    chances = pd.DataFrame(np.nan, offers.index, ["Sim Prob", "Sim Mean"])
    legs = []
    if "Game Window" in offers:
        game = offers["Game Window"].notna()
        chances.loc[game] = _game_chances(simulated, offers[game])
        offers = offers[~game]
    for read in _market_reads(simulated, offers):
        chances.loc[read.offers.index] = _chances(read)
        # A player who sits in every simulated game has a share of NaN: no distribution.
        for at in np.flatnonzero(~np.isnan(read.share).all(axis=0)):
            values = np.round(read.values[:, at], LEG_DECIMALS)
            mass = pd.Series(read.share[:, at]).groupby(values).sum()
            mass = mass[mass > 0]
            legs.append((read.players[at], read.market, mass.index.to_numpy(), mass.to_numpy()))
    return chances, pd.DataFrame(legs, columns=["Player", "Market", "Values", "Mass"])


def _game_chances(simulated: Simulated, offers: pd.DataFrame) -> pd.DataFrame:
    chances = pd.DataFrame(np.nan, index=offers.index, columns=["Sim Prob", "Sim Mean"])
    draws, weights = simulated.draws, simulated.weights
    for index, offer in offers.iterrows():
        score = draws.scores(offer["Game Window"])
        if score is None:
            continue
        away, home = score.T if draws.teams[1] == offer["Team"] else score[:, ::-1].T
        outcome = game_results(offer, away, home)
        live = weights @ (outcome != 0)
        if live > 0:
            chances.loc[index, "Sim Prob"] = (weights @ (outcome == 1)) / live
        values = home + away if offer["Game Market"] == "total" else home - away
        chances.loc[index, "Sim Mean"] = weights @ values
    return chances


def _market_reads(simulated: Simulated, offers: pd.DataFrame) -> Iterator[MarketRead]:
    """Each market of ``offers`` the game's box can form, read off its simulated games.

    A market is read once per player, however many sides and lines its offers post for him.
    Players the game does not list are left out.
    """
    draws = simulated.draws
    position = {name: at for at, name in enumerate(draws.players)}
    listed = offers[offers["Player"].isin(position)]
    for market, rows in listed.groupby("Market"):
        weights = stat_weights(market, draws.stats, draws.scoring)
        if weights is None:
            continue
        column, players = pd.factorize(rows["Player"])
        at = players.map(position).to_numpy()
        values, share = market_values(draws, at, weights, simulated.weights)
        yield MarketRead(market, rows, players, column, values, share)


def _chances(read: MarketRead) -> np.ndarray:
    """(offers, 2) ``Sim Prob`` and ``Sim Mean`` of one market's offers."""
    rows = read.offers
    over = chance_over(
        read.values[:, read.column], read.share[:, read.column], rows["Line"].to_numpy(float)
    )
    mean = (read.share * read.values).sum(axis=0)[read.column]
    return np.column_stack([np.where(rows["Bet"] == "Over", over, 1 - over), mean])


def strength_fits(
    simulate: Callable,
    inputs: Iterable,
    games: Sequence[Game],
    lines: pd.DataFrame,
    played: pd.DataFrame,
    gap: float,
    form_sd: float | None,
    keep: Callable[[Game, GameDraws], GameDraws] = lambda game, pilot: pilot,
) -> tuple[dict[str, float], float, list[GameDraws]]:
    """The home edge, the weight on the book's team totals and form's spread, off pilots.

    Each game is run as a pilot at no home edge. Read at an edge, the pilots say how far it
    parts home and away points, which gives the edge that parts them as the league's games
    did (``anchor.fit_edge``). Read at that edge they are the engine's own expectation, set
    beside each closing line and the score played (``anchor.fit_book_weight``). Their
    points, split by the form drawn, say what spread of a team's form has simulated points
    spread around their mean as played ones did around the book's (``anchor.fit_form``).

    Args:
        simulate: The league's engine.
        inputs: Each game's inputs at a home edge of 0, in ``games``' order.
        games: The games, each with a closing line.
        lines: By ``game_id``, the book's closing ``away`` and ``home`` team totals: of
            ``games``, and of every other game whose played points are read for how wide
            they spread around the book's.
        played: By ``game_id``, the points scored, the away team's column first.
        gap: Half the log of home points over away points in the league's games.
        form_sd: The spread of a team's form that ``inputs`` are simulated at; None for a
            league that draws none, whose scores spread no wider than its events make them.
        keep: What to hold on to of a game's pilot, read as it is run: its scores, its tilt
            and any exposure at the least.

    Returns:
        ``home_edge``, ``book_weight`` and any ``form_sd``, and the engine's own expected total
        of a pilot game at that edge less the book's closing total, in points, on average;
        and the pilots, for a league's own reads.
    """
    pilots = piloted(simulate, inputs, games, keep)
    return *pilot_fits(pilots, games, lines, played, gap, form_sd), pilots


def piloted(
    simulate: Callable,
    inputs: Iterable,
    games: Sequence[Game],
    keep: Callable[[Game, GameDraws], GameDraws] = lambda game, pilot: pilot,
) -> list[GameDraws]:
    """``strength_fits``' pilots: each of ``games`` simulated at the strength of its ``inputs``."""
    paired = zip(inputs, games, strict=True)
    return [
        keep(game, simulate(each, anchor.PILOT_SIMS, key_rng(SEED, game.game_id)))
        for each, game in tqdm(
            paired, total=len(games), desc=f"{games[0].league} strength fits", unit="game"
        )
    ]


def pilot_fits(
    pilots: Sequence[GameDraws],
    games: Sequence[Game],
    lines: pd.DataFrame,
    played: pd.DataFrame,
    gap: float,
    form_sd: float | None,
) -> tuple[dict[str, float], float]:
    """``strength_fits``' fits and its own miss, off pilots already run (``piloted``)."""
    edge = anchor.fit_edge(pilots, gap)
    weights = [anchor.weigh(pilot, edge * anchor.EDGE_BY_TEAM) for pilot in pilots]
    ids = [game.game_id for game in games]
    scores = [pilot.score for pilot in pilots]
    quoted = lines.loc[ids, ["away", "home"]].to_numpy()
    book_weight = anchor.fit_book_weight(scores, weights, quoted, played.loc[ids].to_numpy())
    own = np.array([weight @ score for weight, score in zip(weights, scores, strict=True)])
    own_miss = float((own - quoted).sum(axis=1).mean())
    fits = {"home_edge": edge, "book_weight": book_weight}
    if form_sd is not None:
        missed = played.loc[lines.index].to_numpy() - lines[["away", "home"]].to_numpy()
        fits["form_sd"] = anchor.fit_form(pilots, form_sd, float(missed.var(axis=0).mean()))
    return fits, own_miss
