"""Model Lab's nightly game-line scorecard."""

import streamlit as st

from sportstradamus.dashboard.data import load_game_replay, sport_filtered
from sportstradamus.game_lines import WINDOW_LABELS

_PERIODS = {"14d": "14 days", "3mo": "3 months"}
_CELL = ["League", "Game Window", "Game Market", "Pillar"]


def render_game_replay() -> None:
    """Pair each pillar's shared Brier score with its separately priced weekly wagers."""
    st.header("Game line replay")
    scores = sport_filtered(load_game_replay())
    if not scores.empty:
        scores = scores.loc[
            scores["Pillar"].isin(("Model", "Simulation"))
            & scores["League"].ne("All leagues")
            & scores["Game Window"].isin(WINDOW_LABELS)
            & scores["Game Market"].ne("all")
        ]
    if scores.empty:
        st.caption("No game lines to replay for this selection yet.")
        return

    periods = [period for period in _PERIODS if period in scores["Horizon"].values]
    period = st.segmented_control(
        "Replay period",
        periods,
        format_func=_PERIODS.get,
        default=periods[0],
        key="game_replay_horizon",
        label_visibility="collapsed",
    )
    rows = scores.loc[scores["Horizon"].eq(period or periods[0])]
    forecasts = rows.loc[rows["Price Source"].eq("Published forecast"), [*_CELL, "Brier", "Lines"]]
    prices = rows.loc[
        rows["Price Source"].eq("Pooled prices"), [*_CELL, "ROI", "Wagers", "Pending"]
    ]
    table = forecasts.merge(prices, how="outer", on=_CELL, validate="one_to_one")
    counts = ["Lines", "Wagers", "Pending"]
    table[counts] = table[counts].fillna(0).astype(int)
    table["Game Window"] = table["Game Window"].map(WINDOW_LABELS)
    table["Game Market"] = table["Game Market"].str.title()
    st.caption(
        "Brier counts each posted side once across both apps. Lower is better. "
        "The replay pools Underdog and Sleeper prices, keeps the best edge per game, "
        "window and market, then takes the weekly top 10% and skips nonpositive edges."
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Game Window": "Window",
            "Game Market": "Market",
            "Brier": st.column_config.NumberColumn("Shared Brier", format="%.4f"),
            "Lines": st.column_config.NumberColumn("Sides", format="localized"),
            "ROI": st.column_config.NumberColumn(
                "Pooled ROI",
                format="percent",
                help="Return per dollar wagered. Blank until a selected week settles.",
            ),
            "Wagers": st.column_config.NumberColumn(format="localized"),
            "Pending": st.column_config.NumberColumn(
                format="localized", help="Selected wagers in weeks that still have an open result."
            ),
        },
    )
