"""Lab EV Fit — the fit behind the board's EV, and every play's record.

The nightly job fits EV's win chance per league, app, class of sportsbook coverage and market
level, one row a pick kind (``live_fit.fit``), and grades each play's settled legs over its
trailing window (``plays.play_record``). This page shows both tables as the job wrote them.
"""

import pandas as pd
import streamlit as st

from sportstradamus.dashboard.columns import BLANK_CELL
from sportstradamus.dashboard.components.hero import (
    desk_only_notice,
    empty_mark,
    page_hero,
    section,
)
from sportstradamus.dashboard.data import load_live_fit, load_play_record, sport_filtered
from sportstradamus.plays import POWER_ENTRY_SIZES

# The fit's coefficients (``live_fit.TERMS``), named for what each one weighs.
_TERMS = {
    "a1": "App price",
    "w_book": "Books",
    "w_model": "Model",
    "w_fb": "Book stand-in",
    "w_sim": "Simulation",
}

_FIT_KEYS = {
    "league": ("League", None),
    "kind": ("Pick kind", None),
    "book_class": (
        "Class",
        "Book coverage. A: a book prices the line; B: books price only other lines; "
        "C: no book quotes the player.",
    ),
    "level": ("Level", "A player's stat, a team's, a pick between the teams or the game's."),
    "n_legs": ("Legs", None),
}

# Play record columns (``plays.PLAY_RECORD_COLS``): label, hover help, and whether the value
# is a rate shown as a percent.
_RECORD_COLS = {
    "play": ("Play", "ev_pick is the board's picks, model_edge the old 5% edge rule.", False),
    "league": ("League", None, False),
    "kind": ("Pick kind", None, False),
    "n": ("Legs", "Settled legs in the trailing window.", False),
    "dates": ("Dates", "Game dates the legs span.", False),
    "first_date": ("From", None, False),
    "last_date": ("To", None, False),
    "claim": ("Claim", "The model's mean probability of the picked sides.", True),
    "hit_rate": ("Hit", None, True),
    "breakeven_rate": ("Break-even", "The mean of each leg's own break-even.", True),
    "excess": ("Excess", "Hit rate less break-even.", True),
    "cs_lo": ("Excess lo", "Low end of the excess's sequence bound.", True),
    "cs_hi": ("Excess hi", "High end of the excess's sequence bound.", True),
    "roi": ("ROI", "Return per $1 a leg, every leg at its own payout.", False),
    "roi_lo": ("ROI lo", "95% low bound, resampling whole game dates.", False),
    "roi_hi": ("ROI hi", "95% high bound, resampling whole game dates.", False),
}
for _size in POWER_ENTRY_SIZES:
    _RECORD_COLS |= {
        f"power{_size}_roi": (
            f"Power {_size} ROI",
            f"Mean return of the legs' {_size}-pick Power entries on their date.",
            False,
        ),
        f"power{_size}_roi_lo": (f"Power {_size} lo", "95% low bound.", False),
        f"power{_size}_roi_hi": (f"Power {_size} hi", "95% high bound.", False),
    }
# The record's least-read columns, an expander each: the dates its legs span with the single
# leg's bounds, and the entries' bounds. All fifteen in one ran off the expander's right edge.
_RECORD_FOLDS = {
    "Dates and bounds": ["first_date", "last_date", "cs_lo", "cs_hi", "roi_lo", "roi_hi"],
    "Power entry bounds": [
        f"power{size}_roi_{end}" for size in POWER_ENTRY_SIZES for end in ("lo", "hi")
    ],
}


def _show(frame: pd.DataFrame, labels: dict) -> None:
    """Draw ``frame`` under readable column names with hover help.

    ``labels`` maps a raw column to ``(label, help, is_rate)``; a column it leaves out keeps its
    name. Floats show three places, rates a percent, a blank cell a dash.
    """
    shown = frame.rename(columns={col: spec[0] for col, spec in labels.items()})
    config, formats = {}, {}
    for col in frame.columns:
        label, hint, is_rate = labels.get(col, (col, None, False))
        config[label] = st.column_config.Column(help=hint)
        if pd.api.types.is_float_dtype(frame[col]):
            formats[label] = "{:,.2%}" if is_rate else "{:.3f}"
    st.dataframe(
        shown.style.format(formats),
        placeholder=BLANK_CELL,
        hide_index=True,
        width="stretch",
        column_config=config,
    )


def _show_folded(
    frame: pd.DataFrame, labels: dict, keys: list[str], folds: dict[str, list[str]]
) -> None:
    """Draw ``frame`` less its folded columns, then each of ``folds`` (expander name to columns)
    beside ``keys`` in its expander.

    Every column at once ran a table off its right edge with no sign that it scrolled.
    """
    _show(frame.drop(columns=[col for cols in folds.values() for col in cols]), labels)
    for name, cols in folds.items():
        with st.expander(name):
            _show(frame[[*keys, *cols]], labels)


page_hero("EV FIT")
desk_only_notice()

section(
    "Fit weights",
    hint="One fit per league, app, class of book coverage and level. An app's pick kinds share "
    "the Books, Model, Book stand-in and Simulation weights; each keeps its own slope on the "
    "app's price. An app's offers with one side posted (lone) are fitted apart. Each weight is "
    "zero where EV's win chance is the app's own price, and blank where its fit has no such "
    "term.",
)
fit = sport_filtered(load_live_fit())
if fit.empty:
    empty_mark("No fit yet: the nightly job writes it.")
else:
    labels = {key: (name, hint, False) for key, (name, hint) in _FIT_KEYS.items()}
    for term, name in _TERMS.items():
        labels |= {term: (name, None, False), f"se_{term}": (f"{name} SE", None, False)}
    # A table fitted before levels and the simulation's weight shows those columns blank.
    _show_folded(
        fit.reindex(columns=list(labels)),
        labels,
        ["league", "kind", "book_class", "level"],
        {"Standard errors": [f"se_{term}" for term in _TERMS]},
    )

section(
    "Play record",
    hint="Each play's settled legs by league and pick kind over the trailing window, every leg "
    "at its own payout. Hover a column for its meaning.",
)
record = sport_filtered(load_play_record())
if record.empty:
    empty_mark("No play record yet: the nightly job writes it.")
else:
    _show_folded(record, _RECORD_COLS, ["play", "league", "kind"], _RECORD_FOLDS)
