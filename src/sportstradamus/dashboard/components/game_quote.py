"""Capture a standalone game selection's all-in app preview."""

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
import streamlit as st

from sportstradamus.books.game_quotes import write_game_quote
from sportstradamus.dashboard.legs import offer_subject
from sportstradamus.game_lines import WINDOW_LABELS, contract_ev
from sportstradamus.helpers.io import GAME_QUOTES_PATH


def render_game_quote(lines: pd.DataFrame, platform: str) -> None:
    """Save an order preview for the exact selection and price it against the board forecast."""
    if "Game Option ID" not in lines:
        return
    picks = lines.loc[lines["Game Option ID"].notna() & lines["Commence"].ne("")]
    if picks.empty:
        return
    with st.expander("Record a game quote"):
        selection = st.selectbox(
            "App selection", picks.index, format_func=lambda idx: offer_subject(picks.loc[idx])
        )
        with st.form("game_quote"):
            cost_text = st.text_input("Total cost including fees")
            return_text = st.text_input("Total returned if the selection wins")
            saved = st.form_submit_button("Save app quote")
        if not saved:
            return
        row = picks.loc[selection]
        try:
            cost, proceeds = Decimal(cost_text), Decimal(return_text)
            write_game_quote(
                GAME_QUOTES_PATH,
                platform,
                row,
                cost=cost,
                payout=proceeds,
                quoted_at=datetime.now(UTC),
            )
        except (InvalidOperation, ValueError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else "Enter both amounts in dollars.")
            return
        validated, probability = row.get("Game Validated"), row.get("Fit Prob")
        if pd.isna(validated) or not validated or pd.isna(probability):
            st.success("Quote saved. The forecast is still collecting validation results.")
            return
        push = row["Push Prob"] if pd.notna(row["Push Prob"]) else 0.0
        edge = contract_ev(probability, push, cost, proceeds, row["Game Tie"]) - 1
        st.success(f"Quote saved. Estimated edge {edge:+.1%} per dollar.")


def render_sleeper_selection(
    home: str, away: str, commence: str, league: str, date: str, windows: list[str]
) -> None:
    """Record a selection the user sees in the Sleeper Team Picks app."""
    with st.expander("Record a Sleeper Team Pick"):
        market = st.selectbox("Market", ("total", "spread", "moneyline"), format_func=str.title)
        window = st.selectbox("Game window", windows, format_func=WINDOW_LABELS.__getitem__)
        outcomes = {
            "total": ("over", "under"),
            "spread": ("home", "away"),
            "moneyline": ("home", "away", "draw", "not_home", "not_away", "not_draw"),
        }
        with st.form("sleeper_game_selection"):
            side = st.selectbox(
                "Selection",
                outcomes[market],
                format_func=lambda value: value.replace("_", " ").title(),
            )
            line = (
                0.0
                if market == "moneyline"
                else st.number_input("Home handicap" if market == "spread" else "Total", step=0.5)
            )
            equality = st.selectbox(
                "Settlement when the score lands on the line", ("loss", "win", "push")
            )
            start = st.text_input("Scheduled start with UTC offset", value=commence)
            cost_text = st.text_input("Total cost including fees")
            return_text = st.text_input("Total returned if the selection wins")
            if not st.form_submit_button("Save Team Pick"):
                return
        game_id = f"{date}/{away}@{home}/{start}"
        option = f"{game_id}/{window}/{market}/{side}/{line:g}/{equality}"
        selection = {
            "League": league,
            "Team": home,
            "Opponent": away,
            "Date": date,
            "Commence": start,
            "Game Market": market,
            "Game Window": window,
            "Game Outcome": side,
            "Game Tie": equality,
            "Line": line,
            "Platform Game ID": game_id,
            "Game Option ID": option,
        }
        try:
            cost, payout = Decimal(cost_text), Decimal(return_text)
            selection["Game Fair Prob"] = float(cost / payout) if 0 < cost < payout else np.nan
            write_game_quote(
                GAME_QUOTES_PATH,
                "Sleeper",
                selection,
                cost=cost,
                payout=payout,
                quoted_at=datetime.now(UTC),
            )
        except (InvalidOperation, ValueError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else "Enter both amounts in dollars.")
        else:
            st.success("Team Pick saved. The next board run will include the selection.")
