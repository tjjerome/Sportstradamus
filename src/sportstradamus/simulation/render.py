"""A simulated game as terminal text: the banner, the scoreboard, histograms and player tables.

Every public function but ``spread`` and ``read_market``, the numbers a table reads, returns
text and ``cli`` prints it. The colour is ``click.style``'s, which ``click.echo`` drops where
the output is no terminal, so a report reads the same in a file.
"""

from collections.abc import Callable, Mapping, Sequence

import click
import numpy as np
from tabulate import tabulate

from sportstradamus.simulation import anchor
from sportstradamus.simulation.draws import market_values, quantiles, ranked, stat_weights
from sportstradamus.simulation.run import Simulated
from sportstradamus.simulation.validate import Past

# DESIGN.md's ``goldColor``.
GOLD = (201, 162, 39)
TITLE = "S P O R T S T R A D A M U S"
# A ball through the uprights: the NFL's art beside the banner's text.
FIELD_GOAL = (
    r"||    .-'-.    ||",
    r"||   < +-+ >   ||",
    r"||    '-.-'    ||",
    r"||=============||",
    r"       ||        ",
)
# A ball over a rim and its net: the NBA's.
HOOP = (
    r"      .-'-.      ",
    r"     (  +  )     ",
    r"   ___'-.-'___   ",
    r"   \_\_\|/_/_/   ",
    r"     \_\|/_/     ",
)
# Crossed sticks over a puck: the NHL's.
STICKS = (
    r"  \\         //  ",
    r"    \\     //    ",
    r"      \\ //      ",
    r"  ____// \\____  ",
    r" (____) = (____) ",
)
# A ball inside the diamond: MLB's.
DIAMOND = (
    r"       /\        ",
    r"      /  \       ",
    r"     < () >      ",
    r"      \  /       ",
    r"       \/        ",
)
# Each simulated league's art: rows of one width, so the text beside them lines up.
ART = {"NFL": FIELD_GOAL, "NBA": HOOP, "NHL": STICKS, "MLB": DIAMOND, "WNBA": HOOP}
# A histogram's bars, lowest first.
BLOCKS = " ▁▂▃▄▅▆▇█"
# The most bars a histogram is drawn with.
BARS = 32
# The share of the weight a histogram leaves off each end, so one freak game sets no scale.
TAIL = 0.005
# The shares of a distribution a table shows: the tenth, the middle and the ninetieth.
LEVELS = (0.1, 0.5, 0.9)
# A spread nearer level than this is a pick.
PICK = 0.05
# A tie less likely than this would print as 0.0%, so the scoreboard leaves it off.
TIE_FLOOR = 0.0005
# A table notes a player who takes the field in a smaller share of the simulated games than
# this. A regular no report names plays in 92 to 98 % of them, and a note on every row says
# nothing.
SURE = 0.9
# What each league's first segment is called.
FIRST_SEGMENT = {
    "NFL": "1st half",
    "NBA": "1st half",
    "WNBA": "1st half",
    "NHL": "1st period",
    "MLB": "1st inning",
}
INDENT = "  "


def banner(league: str, lines: Sequence[str]) -> str:
    """The league's art with the title and up to four lines of text beside it."""
    art = ART[league]
    beside = [TITLE, *lines, *[""] * len(art)][: len(art)]
    # An art row's trailing blanks stay outside its colour, so a row with no text strips clean.
    rows = [
        f"{INDENT}{click.style(drawn.rstrip(), fg=GOLD)}{drawn[len(drawn.rstrip()) :]}   {text}"
        for drawn, text in zip(art, beside, strict=True)
    ]
    return "\n".join(row.rstrip() for row in rows)


def framed(lines: Sequence[str]) -> str:
    """``lines`` in a box as wide as the longest."""
    width = max(map(len, lines))
    edge = click.style(f"{INDENT}+{'-' * (width + 4)}+", fg=GOLD)
    side = click.style("|", fg=GOLD)
    return "\n".join([edge, *(f"{INDENT}{side}  {line:<{width}}  {side}" for line in lines), edge])


def spread(values: np.ndarray, share: np.ndarray, levels: Sequence[float] = LEVELS) -> np.ndarray:
    """(1 + levels, columns) the mean of each column of ``values``, then its ``levels``.

    Args:
        values: (simulations, columns) what each simulated game gave.
        share: (simulations, columns) each simulated game's share of the column's weight.
        levels: Shares of the weight to read the value at.
    """
    rising, weight = ranked(values, share)
    return np.vstack([(weight * rising).sum(axis=0), quantiles(rising, weight, levels)])


def histogram(values: np.ndarray, weights: np.ndarray) -> str:
    """``values`` as a row of bars a whole number or more wide, and the range the bars cover.

    Args:
        values: (simulations,) what each simulated game gave.
        weights: (simulations,) each simulated game's weight.
    """
    _, low, high = spread(values[:, None], weights[:, None] / weights.sum(), (TAIL, 1 - TAIL))[:, 0]
    low, high = np.floor(low), np.ceil(high)
    width = max(1.0, np.ceil((high - low + 1) / BARS))
    edges = np.arange(low - 0.5, high + 0.5 + width, width)
    heights, _ = np.histogram(values, bins=edges, weights=weights)
    steps = np.ceil(heights / heights.max() * (len(BLOCKS) - 1)).astype(int)
    bars = "".join(BLOCKS[step] for step in steps)
    return f"{click.style(bars, fg=GOLD)}  {low:.0f} to {high:.0f}"


def scoreboard(
    simulated: Simulated,
    book: np.ndarray | None,
    marks: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    past: Past | None,
) -> str:
    """The game's lines in a box, then the shape of its spread and total.

    Args:
        simulated: The simulated games.
        book: (2,) the books' team totals the games were weighed to; None where none.
        marks: By name, a league's yes-or-no reading of (games, 2) scores.
        past: What happened in the game, once it has been played.
    """
    draws, weights = simulated.draws, simulated.weights
    away, home = draws.teams
    first = FIRST_SEGMENT[draws.league]
    score = draws.score.astype(int)
    points, early = weights @ score, weights @ draws.first_score
    margin, total = score[:, 1] - score[:, 0], score.sum(axis=1)
    level = weights @ (margin == 0)
    tied = f"    tie {level:.1%}" if level >= TIE_FLOOR else ""
    quoted = "no book" if book is None else f"book {_favorite(draws.teams, book)}"
    booked = "" if book is None else f" (book {book.sum():.1f})"
    # A book's total is the one a game is as likely to go over as under, not its mean.
    even = anchor.even_line(total, weights)
    lines = [
        f"{away} {points[0]:5.1f}  {weights @ (margin < 0):6.1%}     @     "
        f"{home} {points[1]:5.1f}  {weights @ (margin > 0):6.1%}{tied}",
        f"spread {_favorite(draws.teams, points)} ({quoted})     over/under {even:.1f}{booked}",
        f"{first}  {away} {early[0]:.1f}  {home} {early[1]:.1f}  total {early.sum():.1f}",
    ]
    if past is not None:
        lines.append(
            f"final  {away} {past.score[0]:.0f}  {home} {past.score[1]:.0f}     "
            f"{first} {past.first_score[0]:.0f}-{past.first_score[1]:.0f}"
        )
    chances = "   ".join(f"{name} {weights @ mark(score):.1%}" for name, mark in marks.items())
    # The spread's histogram reads as the box's spread line does, for the team that line names
    # (the home team on a pick): below zero, that team wins by that much.
    favorite = int(points[1] - points[0] > -PICK)
    spreads = score[:, 1 - favorite] - score[:, favorite]
    label = f"spread {draws.teams[favorite]}"
    width = len(label) + 2
    _, low, middle, high = spread(total[:, None], weights[:, None])[:, 0]
    return "\n".join(
        [
            framed(lines),
            f"{INDENT}{label:<{width}}{histogram(spreads, weights)}   {chances}",
            f"{INDENT}{'total':<{width}}{histogram(total, weights)}   "
            f"p10 {low:.0f}  p50 {middle:.0f}  p90 {high:.0f}",
        ]
    )


def _favorite(teams: tuple[str, str], points: np.ndarray) -> str:
    """The favourite and the points it gives, as a spread is written: ``BUF -2.5``."""
    edge = points[1] - points[0]
    return "pick" if abs(edge) < PICK else f"{teams[int(edge > 0)]} {-abs(edge):.1f}"


def team_tables(simulated: Simulated, headlines: Mapping[str, int], past: Past | None) -> str:
    """Each team's leading players in each headline market, away team first.

    Args:
        simulated: The simulated games.
        headlines: By market, how many of a team's players to list.
        past: What happened in the game, once it has been played: an ``actual`` column.
    """
    draws = simulated.draws
    tables = []
    for side, team in enumerate(draws.teams):
        players = np.flatnonzero(draws.side == side)
        rows = []
        for market, most in headlines.items():
            read = read_market(simulated, players, market, past)
            expected = read["expected"]
            leaders = [at for at in np.argsort(-expected, kind="stable")[:most] if expected[at] > 0]
            for nth, at in enumerate(leaders):
                label = market if nth == 0 else ""
                rows.append([label, draws.players[players[at]], *_cells(read, at)])
        tables.append(table([team, "", *_columns(draws.league, past)], rows, texts=2))
    return "\n\n".join(tables)


def player_table(
    simulated: Simulated, player: int, markets: Sequence[str], past: Past | None
) -> str:
    """One player's every market the box can form.

    Args:
        simulated: The simulated games.
        player: His index among the simulation's players.
        markets: The league's markets.
        past: What happened in the game, once it has been played.
    """
    draws = simulated.draws
    rows = [
        [market, *_cells(read_market(simulated, np.array([player]), market, past), 0)]
        for market in markets
        if stat_weights(market, draws.stats, draws.scoring) is not None
    ]
    name = f"{draws.players[player]} ({draws.teams[draws.side[player]]})"
    return table([name, *_columns(draws.league, past)], rows, texts=1)


def line_report(simulated: Simulated, legs: Sequence[tuple[int, str, float]], first: bool) -> str:
    """Each leg's distribution and its chance over its line; with two legs, of both at once.

    A leg is read over the simulated games its player takes the field in, and two legs over
    the games both do.

    Args:
        simulated: The simulated games.
        legs: Each leg's player index, market and line.
        first: Read the first segment instead of the full game.
    """
    draws = simulated.draws
    segment = FIRST_SEGMENT[draws.league] if first else "full game"
    lines, overs, counted = [], [], []
    for player, market, line in legs:
        weights = stat_weights(market, draws.stats, draws.scoring)
        values, share = market_values(draws, np.array([player]), weights, simulated.weights, first)
        values, share = values[:, 0], share[:, 0]
        plays = share > 0
        over, push = share @ (values > line), share @ np.isclose(values, line)
        lines += [
            f"{INDENT}{click.style(draws.players[player], fg=GOLD)}  {market}, {segment}",
            f"{INDENT}{histogram(values[plays], share[plays])}   mean {share @ values:.1f}",
            f"{INDENT}over {line:g}: {over:.1%}   under: {1 - over - push:.1%}   push: {push:.1%}",
        ]
        overs.append(values > line)
        counted.append(plays)
    if len(legs) == 2:
        both = simulated.weights * (counted[0] & counted[1])
        both = both / both.sum()
        alone = [both @ over for over in overs]
        lines.append(
            f"{INDENT}both over: {both @ (overs[0] & overs[1]):.1%}   "
            f"as if unrelated: {alone[0] * alone[1]:.1%}   "
            f"correlation {_correlation(overs[0], overs[1], both):+.2f}"
        )
    return "\n".join(lines)


def _correlation(one: np.ndarray, other: np.ndarray, weights: np.ndarray) -> float:
    """The weighted correlation of two yes-or-no readings of the simulated games."""
    apart = [flags - weights @ flags for flags in (one, other)]
    spreads = np.sqrt([weights @ gap**2 for gap in apart])
    return float(weights @ (apart[0] * apart[1]) / spreads.prod()) if spreads.all() else 0.0


def _columns(league: str, past: Past | None) -> list[str]:
    """A player table's number columns: ``_cells``' headers."""
    actual = [] if past is None else ["actual"]
    return ["mean", *actual, "p10", "p50", "p90", FIRST_SEGMENT[league], ""]


def read_market(simulated: Simulated, players: np.ndarray, market: str, past: Past | None) -> dict:
    """One market of several players, each over the simulated games he takes the field in.

    Args:
        simulated: The simulated games.
        players: Indices among the simulation's players.
        market: The market, which the box must be able to form.
        past: What happened in the game, once it has been played.

    Returns:
        By name, one entry a player: ``mean``, ``levels`` (the value at each of
        ``LEVELS``), ``first`` (the first segment's mean), ``plays`` (the share of the
        games he takes the field in), ``expected`` (what he is expected to add: his mean
        times that share, so a star who may sit ranks lower) and ``actual`` (None before
        the game; NaN for a player who did not appear).
    """
    draws = simulated.draws
    weights = stat_weights(market, draws.stats, draws.scoring)
    values, share = market_values(draws, players, weights, simulated.weights)
    early, _ = market_values(draws, players, weights, simulated.weights, first=True)
    mean, *levels = spread(values, share)
    plays = simulated.weights @ draws.played[:, players]
    return {
        "mean": np.nan_to_num(mean),
        "levels": levels,
        "first": np.nan_to_num((share * early).sum(axis=0)),
        "plays": plays,
        "expected": np.nan_to_num(mean) * plays,
        "actual": None
        if past is None
        else np.where(past.appeared[players], past.box[players] @ weights, np.nan),
    }


def _cells(read: dict, at: int) -> list[str]:
    """One player's cells of ``read_market`` under ``_columns``; the last notes who may sit."""
    actual = [] if read["actual"] is None else [_number(read["actual"][at])]
    plays = "" if read["plays"][at] >= SURE else f"plays {read['plays'][at]:.0%}"
    return [
        f"{read['mean'][at]:.1f}",
        *actual,
        *(_number(level[at]) for level in read["levels"]),
        f"{read['first'][at]:.1f}",
        plays,
    ]


def _number(value: float) -> str:
    """A count as a whole number, a fantasy score to a tenth, and a blank for none."""
    if np.isnan(value):
        return ""
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def table(headers: list[str], rows: list[list[str]], texts: int) -> str:
    """Rows of text under a gold header.

    Args:
        headers: One a column.
        rows: Each row's cells, already formatted.
        texts: How many leading columns hold names. Those and the last column, a note,
            sit left; the numbers between sit right.
    """
    align = ["left"] * texts + ["right"] * (len(headers) - texts - 1) + ["left"]
    drawn = tabulate(
        rows, headers=headers, tablefmt="plain", colalign=align, disable_numparse=True
    ).split("\n")
    return "\n".join(
        f"{INDENT}{line}".rstrip() for line in [click.style(drawn[0].rstrip(), fg=GOLD), *drawn[1:]]
    )
