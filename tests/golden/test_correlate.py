"""``training/correlate.py`` and the corr-summary the Lab heat map reads.

Residualization, sample-size shrinkage, the cache and ``--rebuild-correlations``, on
synthetic gamelogs and a stub Stats class; then the summary ``correlate`` writes from cached
team-game records: the league-wide pooling, the ``same_player`` scope pooled in Fisher z, and
``load_corr_market_summary``'s empty shape.
"""

from __future__ import annotations

import importlib
import importlib.resources as pkg_resources
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus import data
from sportstradamus.dashboard.data import load_corr_market_summary
from sportstradamus.training.cli import meditate
from sportstradamus.training.correlate import (
    _TRACKED_STATS,
    ROLLING_WINDOW_GAMES,
    correlate,
    residualize_gamelog,
)


def test_residualization_breaks_shared_trends() -> None:
    """A trend shared by two players is removed; only their independent noise remains."""
    rng = np.random.default_rng(0)
    n_games = 60
    dates = pd.date_range("2026-01-01", periods=n_games, freq="D").astype(str).tolist()
    trend = np.linspace(0.0, 50.0, n_games)
    a_noise = rng.standard_normal(n_games)
    b_noise = rng.standard_normal(n_games)
    a_values = trend + a_noise
    b_values = trend + b_noise

    raw_corr = float(np.corrcoef(a_values, b_values)[0, 1])
    assert raw_corr > 0.9, f"setup invalid: raw correlation should be near 1, got {raw_corr}"

    gamelog = pd.DataFrame(
        {
            "player": ["A"] * n_games + ["B"] * n_games,
            "date": dates + dates,
            "stat": np.concatenate([a_values, b_values]),
        }
    )

    out = residualize_gamelog(gamelog, "player", "date", ["stat"])
    a_resid = out.loc[out.player == "A", "stat"].to_numpy()
    b_resid = out.loc[out.player == "B", "stat"].to_numpy()
    valid = ~np.isnan(a_resid) & ~np.isnan(b_resid)
    assert valid.sum() >= n_games - ROLLING_WINDOW_GAMES, "too many residuals are NaN"

    resid_corr = float(np.corrcoef(a_resid[valid], b_resid[valid])[0, 1])
    assert abs(resid_corr) < 0.4, (
        f"residual correlation should be much smaller than raw ({raw_corr:.2f}), got {resid_corr:.2f}"
    )


class _StubStats:
    """Minimal Stats-shaped object that ``correlate`` can iterate over.

    The gamelog is empty — enough to walk every code path and emit the
    metadata sidecar without needing league-API access.
    """

    def __init__(self) -> None:
        self.season_start = date(2026, 1, 1)
        self.gamelog = pd.DataFrame(
            columns=[
                "GAME_ID",
                "GAME_DATE",
                "PLAYER_NAME",
                "TEAM_ABBREVIATION",
                "OPP",
                "HOME",
                "POS",
                "MIN",
                "USG_PCT",
            ]
        )
        self.log_strings = {
            "game": "GAME_ID",
            "date": "GAME_DATE",
            "player": "PLAYER_NAME",
            "team": "TEAM_ABBREVIATION",
            "opponent": "OPP",
            "home": "HOME",
            "position": "POS",
            "usage": "MIN",
            "usage_sec": "USG_PCT",
        }
        self.playerProfile = pd.DataFrame()

    def load(self) -> None:
        pass

    def update(self) -> None:
        pass

    def update_player_comps(self) -> None:
        pass

    def profile_market(self, *_args, **_kwargs) -> None:
        pass


def _models_snapshot() -> dict[str, float]:
    models_dir = pkg_resources.files(data) / "models"
    if not Path(str(models_dir)).is_dir():
        return {}
    return {f.name: f.stat().st_mtime for f in Path(str(models_dir)).iterdir() if f.is_file()}


@pytest.fixture
def _preserve_nba_correlate_outputs(monkeypatch, tmp_path):
    """Redirect correlate()'s package-data reads/writes to an isolated tmp_path.

    ``correlate`` resolves every output path through ``pkg_resources.files(data)``
    against the real installed package. Earlier versions of this fixture instead
    snapshotted + restored the real ``data/leagues/nba/`` files around each test,
    which (a) missed the raw warm-start cache at
    ``data/training_data/NBA_corr.parquet`` entirely — almost certainly why the
    real file was independently found empty — and (b) still raced against any
    other test doing the same thing concurrently under pytest-xdist, since a
    snapshot/restore around one test can't stop a *different* worker's test from
    writing to the same real path in between. Redirecting to a per-test tmp_path
    removes both problems at once: nothing ever touches real package data, and
    each test gets its own directory, so there's nothing left to race on.
    """
    # sportstradamus.training's __init__ re-exports the `correlate` *function*
    # at the package level, shadowing the `correlate` submodule on attribute
    # access -- so a string-path monkeypatch.setattr (which resolves dotted
    # names via getattr) lands on the function, not the module. Resolve the
    # real module through import machinery instead, and patch its
    # `pkg_resources` object directly.
    correlate_module = importlib.import_module("sportstradamus.training.correlate")
    real_files = correlate_module.pkg_resources.files

    def _fake_files(pkg):
        return tmp_path if pkg is data else real_files(pkg)

    monkeypatch.setattr(correlate_module.pkg_resources, "files", _fake_files)


def test_correlate_skips_when_cache_valid(_preserve_nba_correlate_outputs) -> None:
    """A second non-force call with unchanged inputs leaves the prior outputs untouched."""
    stub = _StubStats()
    metadata_path = Path(str(pkg_resources.files(data) / "leagues" / "nba" / "corr_metadata.json"))
    summary_path = metadata_path.with_name("corr_market_summary.parquet")

    correlate("NBA", stub, force=True)
    first_meta = json.loads(metadata_path.read_text())
    first_summary_mtime = summary_path.stat().st_mtime

    # Second call with the same stub (same empty gamelog) and force=False must
    # take the skip path — the metadata timestamp and parquet mtime stay put.
    correlate("NBA", stub, force=False)
    second_meta = json.loads(metadata_path.read_text())
    second_summary_mtime = summary_path.stat().st_mtime

    assert first_meta["generated_at"] == second_meta["generated_at"], (
        "skip path must not rewrite corr_metadata.json"
    )
    assert first_meta.get("cache_key") == second_meta.get("cache_key"), (
        "cache_key should round-trip unchanged"
    )
    assert first_summary_mtime == second_summary_mtime, "skip path must not rewrite the parquet"


class _GameStats(_StubStats):
    """One NHL game a day between two teams of a goalie and a centre each."""

    def __init__(self, days: list[str]) -> None:
        super().__init__()
        stats = sorted({stat for cols in _TRACKED_STATS["NHL"].values() for stat in cols})
        players = [("BOS", "G"), ("BOS", "C"), ("NYR", "G"), ("NYR", "C")]
        rows = [
            {
                "GAME_ID": f"game-{day}",
                "GAME_DATE": day,
                "PLAYER_NAME": f"{team} {position}",
                "TEAM_ABBREVIATION": team,
                "HOME": team == "BOS",
                "POS": position,
            }
            | dict.fromkeys(stats, 1.0)
            for day in days
            for team, position in players
        ]
        self.gamelog = pd.DataFrame(rows)
        names = pd.Index([f"{team} {position}" for team, position in players], name="PLAYER_NAME")
        self.playerProfile = pd.DataFrame({"MIN short": 1.0, "USG_PCT short": 1.0}, index=names)


def test_a_warm_start_counts_each_game_once(_preserve_nba_correlate_outputs) -> None:
    """A warm start rebuilt the latest cached date's games on top of the cached copies, and
    every later run kept both: the NFL's table counted one week in ten twice."""
    today = date.today()
    days = [(today - timedelta(days=back)).isoformat() for back in (3, 2, 1)]
    cache = Path(str(pkg_resources.files(data) / "training_data" / "NHL_corr.parquet"))

    correlate("NHL", _GameStats(days[:2]), force=True)
    assert len(pd.read_parquet(cache)) == 4

    correlate("NHL", _GameStats(days))
    warm = pd.read_parquet(cache)
    assert len(warm) == 6
    assert not warm.duplicated(["TEAM", "GAME"]).any()

    # A cache written before the fix names no game and may hold repeats: it is built again.
    pd.concat([warm, warm]).drop(columns="GAME").to_parquet(cache)
    correlate("NHL", _GameStats([*days, today.isoformat()]))
    assert len(pd.read_parquet(cache)) == 8


def test_rebuild_correlations_does_not_touch_models(monkeypatch) -> None:
    """``--rebuild-correlations`` runs the correlation step only — no model files written."""
    before = _models_snapshot()

    calls: list[tuple[str, bool]] = []

    def fake_correlate(league: str, stat_data, *, force: bool = False) -> None:
        calls.append((league, force))

    monkeypatch.setattr("sportstradamus.training.cli.StatsNBA", _StubStats)
    monkeypatch.setattr("sportstradamus.training.cli.StatsNFL", _StubStats)
    monkeypatch.setattr("sportstradamus.training.cli.StatsWNBA", _StubStats)
    # The play-by-play pull goes to the network, as the stub's gamelog update would.
    monkeypatch.setattr("sportstradamus.training.cli.pair_links.update", lambda _stats: 0)
    monkeypatch.setattr("sportstradamus.training.cli.correlate", fake_correlate)

    sentinel = "training pipeline must not run when --rebuild-correlations is set"

    def fail_train_market(*_args, **_kwargs):
        raise AssertionError(sentinel)

    monkeypatch.setattr("sportstradamus.training.cli.train_market", fail_train_market)
    # A league on the pair model has its pair table refit beside its correlations.
    refits: list[object] = []
    monkeypatch.setattr(
        "sportstradamus.training.cli.pair_correlation.tables",
        lambda: {"NBA": {"pairs": {}, "cells": {}}},
    )
    monkeypatch.setattr("sportstradamus.training.cli.pair_fit.refit", refits.append)

    runner = CliRunner()
    result = runner.invoke(meditate, ["--rebuild-correlations", "--league", "NBA"])

    assert result.exit_code == 0, f"meditate exited {result.exit_code}: {result.output}"
    assert calls == [("NBA", False)], f"expected single NBA correlate call, got {calls}"
    assert len(refits) == 1, f"expected one NBA pair refit, got {len(refits)}"
    assert _models_snapshot() == before, "model files were modified during --rebuild-correlations"


_SUMMARY_COLUMNS = ["market_a", "market_b", "rho_mean", "n_teams", "scope", "n_teams_distinct"]


# dashboard/data.py's empty-league fallback frame predates n_teams_distinct;
# only files correlate writes carry the full _SUMMARY_COLUMNS.
_LOADER_FALLBACK_COLUMNS = ["market_a", "market_b", "rho_mean", "n_teams", "scope"]


_UP = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


_DOWN = _UP[::-1]


def _league_matrix() -> pd.DataFrame:
    """Sixty team-games of two teams: six games ten times over, every column rising or falling.

    A pair of full columns correlates at +1 or -1 on sixty shared games. ``W2.AST`` is
    missing from the last two games of the six, so its pairs rest on forty. Every pair
    holds the thirty games a pooled value needs to count in full.
    """
    six_games = pd.DataFrame(
        {
            "TEAM": ["ATL"] * 3 + ["BOS"] * 3,
            "B1.PTS": _UP,
            "B1.AST": _DOWN,
            "W1.AST": _UP,
            "W2.AST": [6.0, 5.0, 4.0, 3.0, np.nan, np.nan],
            "C1.REB": _UP,
            "C2.REB": _DOWN,
            "_OPP_B1.PTS": _DOWN,
        }
    )
    return pd.concat([six_games] * 10, ignore_index=True)


@pytest.fixture
def _isolated_correlate_data_dir(monkeypatch, tmp_path):
    """Redirect ``correlate``'s ``pkg_resources.files(data)`` root to ``tmp_path``.

    Mirrors ``_preserve_nba_correlate_outputs`` above: ``sportstradamus.training``'s package
    ``__init__`` re-exports the ``correlate`` *function*, shadowing the submodule, so resolve the
    real module through import machinery and patch its ``pkg_resources`` object directly.
    """
    correlate_module = importlib.import_module("sportstradamus.training.correlate")
    real_files = correlate_module.pkg_resources.files

    def _fake_files(pkg):
        return tmp_path if pkg is data else real_files(pkg)

    monkeypatch.setattr(correlate_module.pkg_resources, "files", _fake_files)
    return tmp_path


def _summary_from_cached_games(data_dir: Path, matrix: pd.DataFrame) -> pd.DataFrame:
    """The summary ``correlate`` writes with ``matrix`` as its cached team-game records.

    The stub's gamelog is empty, so the cache holds every game the run correlates.
    """
    cache = data_dir / "training_data" / "NBA_corr.parquet"
    cache.parent.mkdir(parents=True)
    games = matrix.index.astype(str)
    matrix.assign(GAME=games, DATE=pd.Timestamp.today().normalize()).to_parquet(cache)
    correlate("NBA", _StubStats())
    return pd.read_parquet(data_dir / "leagues" / "nba" / "corr_market_summary.parquet")


def test_league_summary_pools_slot_pairs_weighted_by_shared_games(
    _isolated_correlate_data_dir,
) -> None:
    summary = _summary_from_cached_games(_isolated_correlate_data_dir, _league_matrix())

    assert list(summary.columns) == _SUMMARY_COLUMNS
    assert set(summary["scope"]) == {"same_team", "opposing", "same_player"}
    out = summary.loc[summary["scope"] != "same_player"]
    assert (out["n_teams_distinct"] == 2).all()
    keyed = out.set_index(["scope", "market_a", "market_b"])
    # A teammate pair pools over the slots that carry the two markets, each slot pair
    # weighted by its shared games: (PTS, AST) is B1-W1 at +1 on sixty games and B1-W2 at
    # -1 on forty, which an unweighted mean would cancel. B1's own PTS and AST are one
    # player's pair and stay out. A pair pooling under the floor is dropped: (PTS, REB),
    # (AST, REB) and opposing (REB, PTS) all cancel exactly.
    assert keyed["rho_mean"].to_dict() == pytest.approx(
        {
            ("same_team", "PTS", "AST"): 0.2,
            ("same_team", "AST", "PTS"): 0.2,
            ("same_team", "AST", "AST"): -3 / 7,
            ("same_team", "REB", "REB"): -1.0,
            # market_a is the team's own market, market_b the opponent's.
            ("opposing", "PTS", "PTS"): -1.0,
            ("opposing", "AST", "PTS"): 0.25,
        }
    )
    # n_teams counts the slot pairs pooled, each order of a same-market pair once.
    assert keyed["n_teams"].to_dict() == {
        ("same_team", "PTS", "AST"): 2,
        ("same_team", "AST", "PTS"): 2,
        ("same_team", "AST", "AST"): 6,
        ("same_team", "REB", "REB"): 2,
        ("opposing", "PTS", "PTS"): 1,
        ("opposing", "AST", "PTS"): 3,
    }


def _same_player(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.loc[summary["scope"] == "same_player"].set_index(["market_a", "market_b"])


def _remapped(spearman: float) -> float:
    """A Spearman rank correlation on the Pearson scale the summary pools."""
    return 2 * np.sin(np.pi * spearman / 6)


def test_same_player_pairs_are_one_slots_own_markets_shrunk_once(
    _isolated_correlate_data_dir,
) -> None:
    """Equal slot prefix, different market, own side only: no cross-slot (B1 x B2), no
    ``_OPP_``, no self-pairs. A team's pair is neither shrunk nor floored before the pool."""
    matrix = pd.DataFrame(
        {
            "TEAM": ["ATL"] * 4,
            "B1.hits": [1.0, 2.0, 3.0, 4.0],
            "B1.walks": [2.0, 1.0, 3.0, 4.0],
            "B2.hits": [4.0, 3.0, 2.0, 1.0],
            "_OPP_B1.hits": [1.0, 2.0, 3.0, 4.0],
            "_OPP_B1.walks": [1.5, 2.5, 3.5, 4.5],
        }
    )

    keyed = _same_player(_summary_from_cached_games(_isolated_correlate_data_dir, matrix))

    assert set(keyed.index) == {("hits", "walks"), ("walks", "hits")}
    # Ranks 1,2,3,4 vs 2,1,3,4 -> Spearman 0.8, on four shared games of the thirty a pooled
    # value needs to count in full. The opponent's own pair, at Spearman 1, is not pooled in.
    assert keyed.loc[("hits", "walks"), "rho_mean"] == pytest.approx(_remapped(0.8) * 4 / 30)
    assert keyed.loc[("hits", "walks"), "n_teams"] == 1
    assert keyed.loc[("hits", "walks"), "n_teams_distinct"] == 1


def _same_player_matrix() -> pd.DataFrame:
    """One batting slot on two teams: ATL's twenty games and BOS's forty.

    Each column repeats four values, so a pair's Spearman is that of its four-value patterns:
    singles against walks 0.8 on ATL and 0.6 on BOS, runs against walks exactly 0 on both.
    """
    atl = pd.DataFrame(
        {
            "TEAM": "ATL",
            "B1.walks": [1.0, 2.0, 3.0, 4.0],
            "B1.singles": [2.0, 1.0, 3.0, 4.0],
            "B1.runs": [2.0, 4.0, 1.0, 3.0],
        }
    )
    bos = atl.assign(TEAM="BOS", **{"B1.singles": [2.0, 1.0, 4.0, 3.0]})
    return pd.concat([atl] * 5 + [bos] * 10, ignore_index=True)


def test_same_player_scope_pools_fisher_z(_isolated_correlate_data_dir) -> None:
    summary = _summary_from_cached_games(_isolated_correlate_data_dir, _same_player_matrix())

    sp = _same_player(summary)
    # n-weighted Fisher-z pool of the unshrunk pair correlations; the pooled
    # n = 60 >= 30, so the single credibility shrink is 1.
    expected = np.tanh((20 * np.arctanh(_remapped(0.8)) + 40 * np.arctanh(_remapped(0.6))) / 60)
    assert sp.loc[("singles", "walks"), "rho_mean"] == pytest.approx(expected)
    assert sp.loc[("singles", "walks"), "n_teams"] == 2
    assert sp.loc[("singles", "walks"), "n_teams_distinct"] == 2
    # Unshrunk pooled |rho| = 0 <= CORR_MAGNITUDE_FLOOR: the pooled floor
    # still drops genuinely weak market pairs.
    assert ("runs", "walks") not in sp.index
    assert ("walks", "runs") not in sp.index


def test_load_corr_market_summary_absent_league_returns_empty_shaped_frame() -> None:
    """A league with no corr data on disk must not raise — empty shaped frame."""
    out = load_corr_market_summary("ABSENT")
    assert list(out.columns) == _LOADER_FALLBACK_COLUMNS
    assert out.empty
