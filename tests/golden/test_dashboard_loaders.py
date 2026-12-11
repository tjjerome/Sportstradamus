"""Snapshot loaders backfill the columns newer surfaces read unguarded.

A dashboard restarted on the pull that brought a new column serves the previous
``prophecize`` snapshot until the next run, so the loader, not the surface, owns
the default.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sportstradamus.dashboard.legs import record_line
from sportstradamus.helpers.io import SIM_GAME_KEYS, SIM_LEG_KEYS
from sportstradamus.prediction import persist
from sportstradamus.simulation import snapshot
from tests.golden.sim_game_rows import sim_games

# The fit distribution's columns the scoring job stamps: its mean and median, each offer's own
# fitted chance it is tilted to, the pillars' shares, the simulation's mean and the columns that
# rebuild the model's and the books' distributions.
_FIT_COLS = [
    "Fit Mean",
    "Fit Median",
    "Offer Fit Prob",
    "Model Share",
    "Book Share",
    "Sim Share",
    "Sim Mean",
    "Model Param",
    "Served Skew",
    "Book Base Mean",
    "Book Param",
    "Book Skew",
    "Book Gate",
]


def _loaders(monkeypatch, tmp_path, *, offers_rows, stories_rows):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    offers = tmp_path / "current_offers.parquet"
    stories = tmp_path / "current_game_stories.parquet"
    pd.DataFrame(offers_rows).to_parquet(offers)
    pd.DataFrame(stories_rows).to_parquet(stories)
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers)
    monkeypatch.setattr(data_module, "CURRENT_GAME_STORIES_PATH", stories)
    st.cache_data.clear()
    return data_module


def test_offers_loader_backfills_star_on_a_pre_star_snapshot(monkeypatch, tmp_path):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson", "Kelly": 0.03}],
        stories_rows=[{"story_id": "NYK/SAS#0"}],
    )
    offers = data_module.load_current_offers()
    assert offers["Star"].tolist() == [0.0]
    assert offers["Star"].dtype == "float64"


def test_offers_loader_reads_a_snapshot_from_before_the_ev_stamp_as_not_priced(
    monkeypatch, tmp_path
):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson", "Kelly": 0.03, "Star": 2.4}],
        stories_rows=[{"story_id": "NYK/SAS#0"}],
    )
    offers = data_module.load_current_offers()
    assert offers["Pick"].tolist() == [False]
    assert offers["Pick"].dtype == bool
    assert offers[["Fit Prob", "EV"]].isna().all().all()


def test_offers_loader_keeps_the_fitted_numbers_a_snapshot_already_has(monkeypatch, tmp_path):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[
            {"Player": "J. Brunson", "Fit Prob": 0.52, "Fit Prob Low": 0.47, "EV": 0.95},
            {"Player": "V. Wembanyama", "Fit Prob": None, "Fit Prob Low": None, "EV": None},
        ],
        stories_rows=[{"story_id": "NYK/SAS#0"}],
    )
    offers = data_module.load_current_offers()
    assert offers["EV"].tolist()[0] == 0.95
    assert offers["Fit Prob Low"].tolist()[0] == 0.47
    assert offers["Pick"].tolist() == [False, False]


def test_offers_loader_reads_a_snapshot_from_before_game_lines_as_all_player(monkeypatch, tmp_path):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson", "Kelly": 0.03, "Star": 2.4}],
        stories_rows=[{"story_id": "NYK/SAS#0"}],
    )
    offers = data_module.load_current_offers()
    assert offers["Market Level"].tolist() == ["player"]
    assert offers["Sim Prob"].isna().all()


def test_offers_loader_reads_a_snapshot_from_before_the_fit_distribution_as_none_drawn(
    monkeypatch, tmp_path
):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson", "Projection": 26.4, "Fit Prob": 0.52, "EV": 0.95}],
        stories_rows=[{"story_id": "NYK/SAS#0"}],
    )
    offers = data_module.load_current_offers()
    assert offers[_FIT_COLS].isna().all().all()
    assert offers["Projection"].tolist() == [26.4]


def test_sim_legs_loader_reads_each_legs_values_and_their_mass(monkeypatch, tmp_path):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    path = tmp_path / "current_sim_legs.parquet"
    leg = {"League": "NFL", "Date": "2026-12-06", "Player": "J. Allen", "Stat": "passing yards"}
    pd.DataFrame([leg | {"Values": [180.0, 240.0, 310.0], "Mass": [0.25, 0.5, 0.25]}]).to_parquet(
        path
    )
    monkeypatch.setattr(data_module, "CURRENT_SIM_LEGS_PATH", path)
    st.cache_data.clear()
    legs = data_module.load_current_sim_legs()
    assert legs[SIM_LEG_KEYS].to_dict("records") == [leg]
    assert list(legs.at[0, "Values"]) == [180.0, 240.0, 310.0]
    assert list(legs.at[0, "Mass"]) == [0.25, 0.5, 0.25]


def test_sim_legs_loader_reads_no_legs_before_a_run_writes_them(monkeypatch, tmp_path):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_SIM_LEGS_PATH", tmp_path / "current_sim_legs.parquet")
    st.cache_data.clear()
    assert data_module.load_current_sim_legs().empty


@pytest.fixture
def sim_games_file(monkeypatch, tmp_path):
    """The dashboard's loaders, reading the sidecar where the scoring run's writer puts it."""
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    path = tmp_path / "current_sim_games.parquet"
    monkeypatch.setattr(persist, "CURRENT_SIM_GAMES_PATH", path)
    monkeypatch.setattr(data_module, "CURRENT_SIM_GAMES_PATH", path)
    st.cache_data.clear()
    return data_module


def test_a_runs_simulated_games_reach_the_dashboard_with_each_lines_values_and_mass(
    sim_games_file,
):
    written = sim_games("NFL", book=(np.nan, np.nan))

    persist.write_current_sim_games(written)

    (game,) = written.to_dict("records")
    (read,) = sim_games_file.load_current_sim_games().to_dict("records")
    assert list(read) == snapshot.COLUMNS
    for column in snapshot.COLUMNS:
        np.testing.assert_array_equal(read[column], game[column])
    assert read["First Spread Values"].tolist() == [-3, 0, 6]


def test_a_run_that_simulated_no_game_writes_the_sidecars_columns_alone(sim_games_file, tmp_path):
    persist.write_current_sim_games(snapshot.game_rows({}))

    written = pd.read_parquet(tmp_path / "current_sim_games.parquet")
    assert written.empty and written.columns.tolist() == snapshot.COLUMNS
    assert sim_games_file.load_current_sim_games().empty


def test_sim_games_loader_reads_no_game_on_its_keys_before_a_run_writes_them(sim_games_file):
    games = sim_games_file.load_current_sim_games()

    assert games.empty and games.columns.tolist() == SIM_GAME_KEYS


def test_pillar_loaders_read_the_nightly_scores_and_calibration(monkeypatch, tmp_path):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    scores = tmp_path / "pillar_scores.parquet"
    calibration = tmp_path / "pillar_calibration.parquet"
    pd.DataFrame(
        [{"league": "NFL", "market": "all", "pillar": "Simulation", "metric": "brier"}]
    ).to_parquet(scores)
    pd.DataFrame(
        [{"league": "NFL", "pillar": "Fit", "bin_lo": 0.5, "bin_hi": 0.6, "said": 0.55}]
    ).to_parquet(calibration)
    monkeypatch.setattr(data_module, "PILLAR_SCORES_PATH", scores)
    monkeypatch.setattr(data_module, "PILLAR_CALIBRATION_PATH", calibration)
    st.cache_data.clear()
    assert data_module.load_pillar_scores()["pillar"].tolist() == ["Simulation"]
    assert data_module.load_pillar_calibration()["said"].tolist() == [0.55]


def test_before_the_nightly_job_runs_the_pillar_loaders_read_empty(monkeypatch, tmp_path):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "PILLAR_SCORES_PATH", tmp_path / "pillar_scores.parquet")
    monkeypatch.setattr(
        data_module, "PILLAR_CALIBRATION_PATH", tmp_path / "pillar_calibration.parquet"
    )
    st.cache_data.clear()
    assert data_module.load_pillar_scores().empty
    assert data_module.load_pillar_calibration().empty


def test_stories_loader_backfills_lead_columns(monkeypatch, tmp_path):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson", "Star": 2.4}],
        stories_rows=[{"story_id": "NYK/SAS#0", "headline": "x"}],
    )
    stories = data_module.load_current_game_stories()
    assert stories["lead"].tolist() == [False]
    assert stories["lead_side"].tolist() == [""]
    assert data_module.load_current_offers()["Star"].tolist() == [2.4]


def test_stories_loader_reads_a_snapshot_from_before_the_fit_priced_stories_as_not_priced(
    monkeypatch, tmp_path
):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson"}],
        stories_rows=[{"story_id": "NYK/SAS#0", "model_ev": 1.3, "lead": True}],
    )
    stories = data_module.load_current_game_stories()
    assert stories["ev"].isna().all()
    assert stories["model_ev"].tolist() == [1.3]
    assert stories["lead"].tolist() == [True]


def test_stories_loader_keeps_the_ev_a_snapshot_already_has(monkeypatch, tmp_path):
    data_module = _loaders(
        monkeypatch,
        tmp_path,
        offers_rows=[{"Player": "J. Brunson"}],
        stories_rows=[{"story_id": "NYK/SAS#0", "ev": 0.97, "model_ev": 1.3}],
    )
    assert data_module.load_current_game_stories()["ev"].tolist() == [0.97]


def test_parlays_loader_reads_a_snapshot_from_before_the_fit_priced_entries_as_not_priced(
    monkeypatch, tmp_path
):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    parlays = tmp_path / "current_parlays.parquet"
    pd.DataFrame(
        [
            {"Game": "NYK/SAS", "Model EV": 1.4, "Thesis": "old"},
            {"Game": "NYK/SAS", "Model EV": 1.1, "Thesis": "older"},
        ]
    ).to_parquet(parlays)
    monkeypatch.setattr(data_module, "CURRENT_PARLAYS_PATH", parlays)
    st.cache_data.clear()
    loaded = data_module.load_current_parlays()
    assert loaded["EV"].isna().all()
    assert loaded["Model EV"].tolist() == [1.4, 1.1]


def test_parlays_loader_keeps_the_ev_a_snapshot_already_has(monkeypatch, tmp_path):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    parlays = tmp_path / "current_parlays.parquet"
    pd.DataFrame([{"Game": "NYK/SAS", "EV": 0.93, "Model EV": 1.4}]).to_parquet(parlays)
    monkeypatch.setattr(data_module, "CURRENT_PARLAYS_PATH", parlays)
    st.cache_data.clear()
    assert data_module.load_current_parlays()["EV"].tolist() == [0.93]


def test_before_the_nightly_job_runs_every_league_and_kind_reads_no_picks_settled(
    monkeypatch, tmp_path
):
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "PLAY_RECORD_PATH", tmp_path / "play_record.parquet")
    st.cache_data.clear()
    assert record_line(data_module.load_play_record(), "NHL", "underdog_even") == (
        "NHL even picks: 0 legs yet",
        None,
    )
