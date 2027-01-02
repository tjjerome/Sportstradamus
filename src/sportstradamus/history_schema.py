"""Canonical schema for the flat prediction-history frame.

`prophecize` (``prediction/cli.py``) writes player predictions to the history
parquet as one row per ``(Player, League, Date, Market)`` x book offer —
prediction-level columns (Team, Projection, Dist, ...) are duplicated across
every offer row for the same prediction. `reflect` (``clv.py`` and
``analysis.py``) reads that frame back to fold in closing-line value and to
compute per-offer outcomes. The writer and both readers must agree on the
exact column set; this module is the single source of truth so a schema
change lands in one place instead of three.

A single ``(Player, League, Date, Market)`` never spans more than one
``Team`` in production history (verified against 14,776 real groups), so
``Team`` is a prediction-level column, not part of the identity key.
"""

from sportstradamus.game_lines import GAME_FIELDS, GAME_QUOTE_COLS

PREDICTION_KEY = ["Player", "League", "Date", "Market"]
HISTORY_RETENTION_DAYS = 365
GAME_HISTORY_COLS = [
    *(column for column in GAME_FIELDS.values() if column != "Commence"),
    *GAME_QUOTE_COLS,
    "Game Model Push Prob",
    "Game Sim Push Prob",
    "Game Published At",
    "Game Result",
]

# The ``Model Version`` of a leg scored off devigged book odds: a withheld cell, or one with
# no trained model.
BOOK_FALLBACK_VERSION = "book_fallback"

PREDICTION_LEVEL_COLS = [
    # What the line is about: player, team, matchup or game (older rows read as player).
    "Market Level",
    "Team",
    "Projection",
    "Market Projection",
    "Dist",
    "CV",
    "Model Param",
    "Gate",
    "Temperature",
    "Disp Cal",
    "Step",
    # Identity of the model that produced this prediction (train-time stamp, or a
    # synthesized ``legacy.<sha>`` for pre-stamp pickles). WS-1 era-aware live reads
    # join on it; pre-stamp history rows carry NaN and fall back to the era backfill.
    "Model Version",
]

OFFER_LEVEL_COLS = [
    "Line",
    "Boost",
    "Platform",
    "Bet",
    "Win Prob",
    "Market Prob",
    "Close Market Prob",
    "Market CLV",
    "Model CLV",
    # |Line - reference line| > tolerance, stamped at write time (cli.py). The reference
    # is Consensus Line, else the entry's line of record, which is not stored.
    "Alt Line",
    # Full decimal payout of each side on the platform (0 = side not posted); named
    # "Payout" because `Boost` on this frame is Underdog's raw multiplier. Underdog's are at
    # the UNDERDOG_BOOST_BASELINE in force when the row was scored, so read a side's raw
    # multiplier as `Payout {side} x Boost / Payout {Bet}` (where the chosen side was posted).
    "Payout Over",
    "Payout Under",
]

# Decision-time context: what the scorer saw when it chose the side. Research reads it
# back from history; reporting reads only the columns whose comment names the reader.
# Offer-level, NaN before the column existed. Never backfill missing live forecasts.
DECISION_COLS = [
    *GAME_HISTORY_COLS,
    # One UTC stamp per prophecize run, so a row joins the archive state that run saw. A
    # row is the last scoring whose board went out before its game
    # (prediction.cli.recordable_rows); realized.settled_offers counts a prop at the lines
    # that scoring still held.
    "Scored At",
    # The sportsbook consensus line, NaN when no sportsbook posts one.
    "Consensus Line",
    # Kickoff: an ISO UTC string on Underdog rows, "" on Sleeper's. clv.commence_times
    # resolves it to the instant a row's close waits for and is read as of.
    "Commence",
    "Opponent",
    "Home",
    "Player position",
    "Moneyline",
    "O/U",
    "DVPOA",
    "Avg 5",
    "Avg H2H",
    "Push Prob",
    "Projection STD",
    "Books STD",
    "Model EV",
    "Kelly",
    # The pickle's model/book blend weight (0.0 on the book-fallback path).
    "Model Weight",
    # Provenance of the book quote behind the serve; None/NaN when the leg was unquoted.
    "Quote Source",
    "Quote Authenticity",
    "Quote Books",
    "Quote Line",
    "Quote Observed At",
    # Win Prob before its cut at offer_records.MAX_CONFIDENCE, a float32; NaN where the cut did
    # not reach it. No reader yet: it is kept to judge the cut by.
    "Uncut Win Prob",
    # P(chosen side) from the model alone, before the book blend and all calibration.
    "Standalone Prob",
    # The skew of the SkewNormal served, Skew Cal included; Model Param holds its sigma.
    "Served Skew",
    # The skew shift added after the blend (skew_cal; reset to 0.0 with a diverged fit).
    "Skew Cal",
    # The runtime zero-rate gate no pickle records: stat_zi where the serve reads it, else 0.
    "Hist Gate",
    # True when no sportsbook priced the leg and Market Prob is the payout-implied price.
    "Market Prob Implied",
    # Scored At of the run that first wrote the key; a key older than this column stays NaN.
    "First Scored At",
    # The EV stamp (blend/ev_stamp.py); live_fit.fit reads Book Prob, Book Class and Sim Prob.
    #
    # The sportsbooks' weighted consensus chance of the Bet side at this exact line
    # (book_consensus); NaN when none prices it. Their plain mean on a row stamped before
    # Book Mean existed.
    "Book Prob",
    # The plain mean of the same quotes, kept to read the consensus against.
    "Book Mean",
    # How many sportsbooks price this exact line.
    "Book Count",
    # A: a sportsbook prices this line. B: books price only other lines. C: none quotes the player.
    "Book Class",
    # When the newest quote behind Book Prob was observed.
    "Book Observed At",
    # The simulation's chance of the Bet side at this line; NaN where it did not price the offer.
    "Sim Prob",
    # The simulation's mean of the player's stat over the games he plays; NaN where Sim Prob is.
    "Sim Mean",
    # The EV fit's chance that the Bet side wins at this offer alone (live_fit.score): the control.
    "Offer Fit Prob",
    # The chance that the Bet side wins: its player-market's one curve (blend/fit_curve) read at
    # the line, else Offer Fit Prob where no curve is drawn; NaN when that side is unposted.
    "Fit Prob",
    # The one-sided 95 % lower bound on Fit Prob.
    "Fit Prob Low",
    # Fit Prob times the Bet side's payout.
    "EV",
    # The served model's share of the fit's distribution (blend/fit_curve); NaN off a player line.
    "Model Share",
    # The books' share: each share is its pillar's part of the weight the EV fit earned.
    "Book Share",
    # The simulation's share; the three sum to 1.
    "Sim Share",
    # The mean of the player-market's one curve (blend/fit_curve); NaN where no curve is drawn.
    "Fit Mean",
    # The median of that curve, the board's Projection; NaN where Fit Mean is.
    "Fit Median",
    # True on the rows the board called picks: per platform, league, game date and pick kind,
    # the players with the highest EV, each at their highest-EV offer (live_fit.picks).
    "Pick",
    # The side the board named the row at, which Pick and the board's EV were for: Bet, or the
    # other side of an offer sold both ways where the fit valued that one higher (ev_stamp).
    # Bet stays the model's side there. NaN on a row stored before the column: the board
    # named Bet.
    "Board Bet",
]

HISTORY_COLS = (
    PREDICTION_KEY + PREDICTION_LEVEL_COLS + OFFER_LEVEL_COLS + DECISION_COLS + ["Actual"]
)
