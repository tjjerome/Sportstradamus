"""Scoring-column semantics — the one home for what the snapshot's score columns mean.

You play against DFS (Underdog payout table / Sleeper boost), not against the book, so each
Board EV is the estimated contribution at the selected contest size, break-even at
1.00. ``EV`` prices the win chance fitted to how past posted picks settled (``Fit Prob``,
shown as **Win %**); ``Model EV`` prices the model's own chance (``Win Prob``). The Board's
grid and phone cards show neither: their projection is ``Fit Median`` (shown as
**Proj**), the median of the fit's distribution, the one the deep dive draws, which sits
on the side Win % favours; ``Projection`` itself stays the model pillar's served mean.
``Market EV`` is the same payout scored with the consensus book's probability, so
``Market EV − 1`` (**Consensus Edge**) is how soft the book thinks the DFS line is — above 0 it
agrees, below 0 you're contrarian. This module relabels the columns, attaches header tooltips,
and derives Consensus Edge plus the Board's matchup, market-name, start-time and line-movement
columns and its player-or-team search.
Display-only: the raw snapshot columns are unchanged. A blank number (no model behind a team,
matchup or game line; no fit distribution drawn) reads "—" (``number_text``).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence

import pandas as pd

from sportstradamus.dashboard.components.spark_svg import movement_summary, movement_svg
from sportstradamus.dashboard.narrative import match_label
from sportstradamus.dashboard.theme import team_name
from sportstradamus.helpers import market_display_name
from sportstradamus.helpers.io import LINE_MOVEMENT_KEYS

CONSENSUS_EDGE = "Consensus Edge"
MOVE = "Move"
MOVE_SPARK = "Move Spark"
MOVE_SUMMARY = "Move Summary"
MOVE_TEXT = "Move Text"
STARTS = "Starts"
# EV is the expected return of one unit staked, so an offer breaks even at 1.
EV_BREAK_EVEN = 1.0

LABELS = {
    "Fit Prob": "Win %",
    "Fit Median": "Proj",
    CONSENSUS_EDGE: "Cons Edge",
    "Market Display": "Market",
}

HELP = {
    "App gap": "Win probability minus the app’s implied probability at the snapshot. Fees and settlement rules can change the return.",
    "Win %": "The chance this side wins, fitted to how past posted picks settled.",
    "EV": "Estimated contribution to a 3-pick Power entry at the fitted Win %. Above 1.000 clears break-even. Game contracts use their quoted price.",
    "Proj": "The projection: the median of the fit's distribution, in the line's units: the model's, the "
    "books' and the simulation's distributions pooled by the weights they earned in the EV "
    "fit and tilted to every line either app posts of this player's market, the one curve the "
    "deep dive's Model tab draws. Half its chance lies either side, so it sits on the side the "
    "Win % favours.",
    "Cons Edge": "The sportsbook consensus edge at the same contest size. Above 0% "
    "the book agrees the line is soft; below 0% the book disagrees (you're contrarian).",
    MOVE: "How far the fair line has moved since the offer opened, in the stat's own units, on "
    "this row's Platform — the DFS app you'd bet, not the consensus. The fair line is where "
    "the app's price would be even money, so a multiplier change counts even while the posted "
    "line holds. The trace runs green when it moved toward your side (down for an Over, up "
    "for an Under), red when it moved away, and gray when it came back; a flat gray rule "
    "means neither the line nor its price ever moved.",
    "Kelly": "The share of a bankroll the Kelly rule stakes on this leg alone at its Win % and "
    "the payout its EV implies. 0% at or under break-even.",
    STARTS: "Time until the game starts; Live once it has.",
}


# What a cell with no value prints: the Board's grid and cards through ``number_text``, a
# Lab or Receipts table as its ``st.dataframe`` placeholder (the grid paints that over a
# missing cell whatever a Styler wrote there; unset, it paints "None").
BLANK_CELL = "—"


def number_text(value: float | None, spec: str) -> str:
    """``value`` formatted by ``spec``, or ``BLANK_CELL`` when it is blank."""
    return BLANK_CELL if pd.isna(value) else format(value, spec)


def format_countdown(minutes: float) -> str:
    """Minutes to the start as "2h 05m" or "43m"."""
    hours, mins = divmod(int(minutes), 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins}m"


def start_epoch_ms(df: pd.DataFrame) -> pd.Series:
    """``Commence`` as milliseconds since the epoch, the unit JavaScript's clock reads; NaN
    unknown.
    """
    commence = pd.to_datetime(df["Commence"], utc=True, errors="coerce")
    return (commence - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(milliseconds=1)


def add_minutes_to_start(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``Starts``, minutes from now to ``Commence``: negative once live, NaN unknown."""
    now_ms = pd.Timestamp.now(tz="UTC").timestamp() * 1000
    return df.assign(**{STARTS: (start_epoch_ms(df) - now_ms) / 60_000})


def search_mask(offers: pd.DataFrame, query: str) -> pd.Series:
    """The rows a "Player or team" search names.

    A row matches on its ``Player``, or on one of its teams by code or full name: a player's
    own ``Team``, or both teams of a line's game, so a team's search lists its players and
    every line of its games.
    """
    needle = query.strip().casefold()

    def names_team(league: str, team: str) -> bool:
        return isinstance(team, str) and (
            team.casefold() == needle or needle in team_name(league, team).casefold()
        )

    lines = offers["Market Level"].ne("player")
    teams = [
        names_team(league, team) or (line and names_team(league, opponent))
        for league, team, opponent, line in zip(
            offers["League"], offers["Team"], offers["Opponent"], lines, strict=True
        )
    ]
    named = offers["Player"].str.contains(needle, case=False, na=False, regex=False)
    return named | pd.Series(teams, index=offers.index)


def add_consensus_edge(df: pd.DataFrame) -> pd.DataFrame:
    """Append the derived ``Consensus Edge`` (``Market EV − 1``) when ``Market EV`` is present."""
    df = df.copy()
    if "Market EV" in df.columns:
        df[CONSENSUS_EDGE] = pd.to_numeric(df["Market EV"], errors="coerce") - EV_BREAK_EVEN
    return df


def add_match_column(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``Match`` (``"LVA v IND"`` / ``"LVA @ IND"``), the player-team-first
    matchup label ``match_label`` builds from ``Team``/``Opponent``/``Home``.
    ``Home`` defaults to away (``False``) when the column is absent, matching
    ``narrative.py``'s existing guard for the same optional-shaped column.
    """
    df = df.copy()
    home = df["Home"] if "Home" in df.columns else pd.Series(False, index=df.index)
    df["Match"] = [
        match_label(t, o, h) for t, o, h in zip(df["Team"], df["Opponent"], home, strict=True)
    ]
    return df


def _move_text(posted: Sequence[float]) -> str:
    """The phone card's ``"209.5 → 213.5 ▲"``, or ``""`` when the posted line netted zero.

    The arrow is the posted line's own direction: the fair line's can run the other way, and
    this text names the posted line. A round trip reads as no movement here on purpose —
    "2.5 → 2.5" spends a line of a 390px card to say nothing — and so does a price-only
    move, which the phone leaves to the desktop trace.
    """
    if posted[0] == posted[-1]:
        return ""
    arrow = "▲" if posted[-1] > posted[0] else "▼"
    return f"{posted[0]:.10g} → {posted[-1]:.10g} {arrow}"


def add_line_movement(df: pd.DataFrame, movement: pd.DataFrame) -> pd.DataFrame:
    """Append the DFS book's line-movement columns from a ``current_line_movement`` frame.

    The fair line drives every encoding: ``Move`` is its signed delta (``fair_move``) — the
    grid cell's *value*, so the column click-sorts on it — and ``Move Spark`` the sparkline
    SVG its cellRenderer draws, titled with ``Move Summary`` (:func:`movement_summary`),
    which also rides along on its own for surfaces that print the words. ``Move Text`` is
    the phone card's posted-line text. An offer with no movement row, or one from a
    snapshot written before the fair-line columns, gets NaN and empty strings, which every
    surface renders as no movement at all; on a same-day slate that is most of the board.
    An old row's posted-only numbers never stand in: they would draw every price move as
    held and sort ``Move`` by a different quantity than the rest of the board.

    Args:
        df: Offers carrying the ``LINE_MOVEMENT_KEYS`` columns and ``Bet``.
        movement: A ``current_line_movement`` frame with every ``LINE_MOVEMENT_COLS``
            column, as ``dashboard.data.load_current_line_movement`` returns it.

    Returns:
        A copy of ``df``, index unchanged, with ``Move``, ``Move Spark``, ``Move Summary``
        and ``Move Text`` appended.
    """
    df = df.copy()
    keyed = movement.set_index(LINE_MOVEMENT_KEYS)
    joined = df.join(
        keyed[["fair_move", "fair_series", "series", "n_moves", "n_price_moves"]],
        on=LINE_MOVEMENT_KEYS,
    )
    df[MOVE] = pd.to_numeric(joined["fair_move"], errors="coerce")
    sparks, summaries, texts = [], [], []
    for fair_json, posted_json, bet, n_moves, n_price_moves in zip(
        joined["fair_series"],
        joined["series"],
        df["Bet"],
        joined["n_moves"],
        joined["n_price_moves"],
        strict=True,
    ):
        spark = summary = text = ""
        if isinstance(fair_json, str):
            fair, posted = json.loads(fair_json), json.loads(posted_json)
            summary = movement_summary(
                fair, posted, n_moves=int(n_moves), n_price_moves=int(n_price_moves)
            )
            spark = movement_svg(
                fair, bet=bet, n_changes=int(n_moves + n_price_moves), title=summary
            )
            text = _move_text(posted)
        sparks.append(spark)
        summaries.append(summary)
        texts.append(text)
    df[MOVE_SPARK] = sparks
    df[MOVE_SUMMARY] = summaries
    df[MOVE_TEXT] = texts
    return df


def market_titles(league: str, markets: Sequence[str]) -> list[str]:
    """Each of ``league``'s markets as the Board names it, by its slug where it names two alike.

    The Board calls an NHL goalie's and a skater's fantasy points both "Fantasy Points".
    """
    names = [market_display_name(league, market) for market in markets]
    counts = Counter(names)
    return [
        name if counts[name] == 1 else market for name, market in zip(names, markets, strict=True)
    ]


def add_market_display(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``Market Display``, the prose label for ``Market``'s slug. ``Market``
    itself is left unchanged — offer matching and lens/filter logic key off the slug.
    """
    df = df.copy()
    if "Game Fair Prob" in df and df["Game Fair Prob"].notna().any():
        df["App gap"] = df["Fit Prob"] - df["Game Fair Prob"]
    # A label its platform's map lacks reaches the board with no ``Market``: it reads blank.
    df["Market Display"] = [
        market_display_name(lg, m)
        for lg, m in zip(df["League"], df["Market"].fillna(""), strict=True)
    ]
    return df
