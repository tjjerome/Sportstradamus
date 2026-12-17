"""Frozen replay checks for game markets and posted player sides."""

import numpy as np
import pandas as pd
import pytest

from sportstradamus.blend.game_app_replay import app_price_scorecard
from sportstradamus.blend.replay import prop_price_scorecard
from sportstradamus.history_schema import BOOK_FALLBACK_VERSION
from sportstradamus.realized import settled_offers


def test_nfl_moneyline_reproduces_the_frozen_weekly_results(fixtures_dir, tmp_path):
    # Dec 16 model_nfl_side_strength and simulation_nfl_residual_total_rolling.
    # Costs include modeled fees on matched asks per dollar returned. We supply
    # synthetic timestamps because the historical slates were already frozen.
    quotes = pd.read_csv(
        fixtures_dir / "nfl_moneyline.tsv", sep="\t", dtype={"Sleeper": str, "Underdog": str}
    )
    apps = ["Sleeper", "Underdog"]
    rows = quotes.melt(
        id_vars=quotes.columns.difference(apps),
        value_vars=apps,
        var_name="Platform",
        value_name="Game Cost",
    ).dropna(subset=["Game Cost"])
    rows = rows.assign(
        League="NFL", Market="Moneyline", Line=0.0, Commence=rows["Date"] + "T18:00Z"
    )
    rows["Game Published At"] = rows["Game Quote At"] = rows["Date"] + "T17:00Z"
    rows["Game Option ID"] = rows["Game ID"] + "|" + rows["Game Outcome"]
    rows["Game Window"] = "full"
    rows["Game Market"] = "moneyline"
    rows["Game Return"] = "1"
    rows["Game Tie"] = np.where(rows["Platform"].eq("Sleeper"), "loss", "half")
    for pillar, chance in (("Model", "Win Prob"), ("Sim", "Sim Prob")):
        push = rows[f"{pillar} Tie"].where(rows["Platform"].eq("Underdog"), 0.0)
        rows[f"Game {pillar} Push Prob"] = push
        rows[chance] /= 1 - push
    result = app_price_scorecard(
        tmp_path, {"NFL": object()}, pd.Timestamp("2026-12-16"), history=rows
    )
    scores = result.loc[result["Game Market"].eq("moneyline")].set_index(
        ["Pillar", "Price Source", "Horizon"]
    )
    long_model = scores.loc["Model", "Published forecast", "3mo"]
    assert (long_model["Brier Low"], long_model["Brier High"]) == pytest.approx(
        (0.179528533, 0.225630643)
    )
    for pillar, horizon, lines, brier, priced, bets, dates, roi, confidence in (
        ("Model", "14d", 58, 0.196510745, 114, 4, 3, 0.634143576, 0.788970817),
        ("Model", "3mo", 270, 0.200337810, 432, 22, 15, 0.474309849, 0.939164086),
        ("Simulation", "14d", 58, 0.202067813, 114, 2, 2, -0.468085106, 0.270290127),
        ("Simulation", "3mo", 282, 0.203543739, 444, 15, 11, -0.042871624, 0.440716092),
    ):
        accuracy = scores.loc[pillar, "Published forecast", horizon]
        assert accuracy["Lines"] == lines
        assert accuracy["Brier"] == pytest.approx(brier)
        pooled = scores.loc[pillar, "Pooled prices", horizon]
        assert (pooled["Priced Lines"], pooled["Wagers"], pooled["Wager Dates"]) == (
            priced,
            bets,
            dates,
        )
        assert pooled["ROI"] == pytest.approx(roi)
        assert pooled["ROI Confidence"] == pytest.approx(confidence)


def test_prop_replay_competes_across_apps_and_alternate_lines_once_per_player():
    def offer(player, line, win, sim, result, *, app="Sleeper", price=2.0, version="model"):
        return {
            "Date": "2026-12-04",
            "Scored At": pd.Timestamp("2026-12-04 14:00")
            + pd.Timedelta(minutes=int(app == "Sleeper")),
            "League": "NHL",
            "Player": player,
            "Market": "points" if app == "Sleeper" else "PTS",
            "Line": line,
            "Bet": "Over",
            "Boost": price,
            "Platform": app,
            "Result": result,
            "Win Prob": win,
            "Sim Prob": sim,
            "Fit Prob": 0.99,
            "Model Version": version,
            "Market Projection": np.nan,
        }

    history = pd.DataFrame(
        [
            offer("A", 0.5, 0.1, 0.1, "Over", price=2.5),
            offer("A", 0.5, 0.8, 0.5, "Over", app="Underdog", price=1.0),
            offer("A", 1.5, 0.7, 0.3, "Under"),
            offer("B", 0.5, 0.6, 0.95, "Under"),
            offer("C", 0.5, 1.0, 0.5, "Under", version=BOOK_FALLBACK_VERSION),
            *[offer(str(k), 0.5, 0.2, 0.2, "Under") for k in range(8)],
        ]
    )
    settled = settled_offers(history)
    cutoff = pd.Timestamp("2026-12-10")
    scores = prop_price_scorecard(settled, cutoff)
    assert set(scores["Pillar"]) == {"Model", "Simulation"}
    scores = scores.loc[scores["Market"].eq("points") & scores["Horizon"].eq("14d")].set_index(
        ["Pillar", "Price Source"]
    )
    model = scores.loc["Model", "Published forecast"]
    assert model["Lines"] == 11
    assert model["Brier"] == pytest.approx((0.2**2 + 0.7**2 + 0.6**2 + 8 * 0.2**2) / 11)
    prices = scores.loc["Model", "Pooled prices"]
    assert (prices["Priced Markets"], prices["Wagers"], prices["ROI"]) == (10, 1, 1.5)
    sim = scores.loc["Simulation", "Pooled prices"]
    assert (sim["Priced Markets"], sim["Wagers"], sim["ROI"]) == (11, 2, 0.25)
    simulation = prop_price_scorecard(settled.drop(columns="Win Prob"), cutoff)
    assert set(simulation["Pillar"]) == {"Simulation"}
    assert prop_price_scorecard(settled.drop(columns=["Win Prob", "Sim Prob"]), cutoff).empty
