"""Pins for the serve-time volume path every league's ``get_volume_stats`` shares.

``VOLUME_STATS`` is the one list of volume denominators: the Stats classes project from it and
``prune_model_pickle`` keeps its pickles. ``load_volume_model_params`` flattens offers ->
profile_market/get_depth/get_stats -> loads the ``models/{league}_{market}.mdl`` pickle (cached)
-> slices to ``expected_columns`` -> ``set_model_start_values`` -> ``model.predict`` -> decodes
-> writes ``proj {market} mean`` / ``proj {market} std`` into ``playerProfile``. Both the
seeding and the decode read the artifact's own ``distribution`` / ``normalized`` /
``target_normalization`` / ``offset_meta``: this path once hard-coded a SkewNormal
``loc``/``scale``/``alpha`` rename, so the DPO ``carries`` model produced no ``loc`` and served
nothing, and no normalization was ever undone. A stub ``filedict`` goes straight into
``_volume_model_cache``, so no pickle or network is needed.

``apply_volume_budget`` redistributes one team's projected volume onto a target total,
precision-weighted by variance, in mean/std space (which is what lets the DPO ``carries`` model
through it); ``scale_team_volume_to_budget`` is the NBA/NHL minute-budget derivation on top.
"""

import pickle
import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import io
from sportstradamus.helpers.distributions import dp_log_pmf_grid
from sportstradamus.helpers.io import VOLUME_STATS
from sportstradamus.model.model_prob import decode_skewnormal
from sportstradamus.stats import StatsMLB, StatsNBA, StatsNFL, StatsNHL, StatsWNBA, nfl, volume
from sportstradamus.stats.volume import (
    apply_volume_budget,
    load_volume_model_params,
    scale_team_volume_to_budget,
)
from sportstradamus.training.markets import ALL_MARKETS


def test_volume_stats_read_the_shared_constant_and_are_trainable_markets():
    for cls in (StatsNBA, StatsWNBA, StatsMLB, StatsNFL, StatsNHL):
        stats = cls()
        assert tuple(stats.volume_stats) == VOLUME_STATS[stats.league], stats.league
    assert set(VOLUME_STATS) == set(ALL_MARKETS)
    for league, markets in VOLUME_STATS.items():
        assert set(markets) <= set(ALL_MARKETS[league]), league


_DATE = "2024-01-01"
# Offers shaped like the real call: a per-team mapping plus a per-market bucket,
# both folded into one flat dict by the head's offer-flatten preamble.
_OFFERS = {"BOS": {"player a": {"Line": 1.5}}, "timeOnIce": {"player b": {"Line": 2.5}}}
_SEED_COLUMNS = ["MeanYr", "STDYr", "ZeroYr"]


@pytest.fixture
def _stub_start_values(monkeypatch):
    # The seeding is exercised for real by the seeding tests; elsewhere a no-op
    # removes the MeanYr/STDYr/ZeroYr coupling so only the head is under test.
    monkeypatch.setattr(volume, "set_model_start_values", lambda *a, **k: None)


class _StubModel:
    def __init__(self, params):
        self._params = params
        self.seen = None
        self.start_values = None

    def predict(self, player_stats, pred_type=None):
        self.seen = player_stats.copy()
        return self._params.loc[player_stats.index].copy()


class _Stub:
    """Minimal Stats stand-in: records the head's profile/depth/stats wiring and
    serves a fixed feature frame so output depends only on the scaffolding."""

    def __init__(self, league, player_stats, player_profile, cache):
        self.league = league
        self._player_stats = player_stats
        self.playerProfile = player_profile
        self._volume_model_cache = cache
        self.snapshot_only_rebuild = False
        self.model_dependency_root = None
        self.calls = []

    def profile_market(self, market, date):
        self.calls.append(("profile_market", market, date))

    def get_depth(self, flat_offers, date):
        self.calls.append(("get_depth", dict(flat_offers), date))

    def get_stats(self, market, flat_offers, date):
        self.calls.append(("get_stats", market, dict(flat_offers), date))
        return self._player_stats.copy()


def _run(league, market, player_stats, player_profile, filedict, **kwargs):
    filedict.setdefault("expected_columns", player_stats.columns.tolist())
    stub = _Stub(
        league,
        player_stats,
        player_profile,
        {f"{league}_{market}".replace(" ", "-"): filedict},
    )
    assert load_volume_model_params(stub, _OFFERS, market, _DATE, **kwargs) is True
    return stub


def _params(index, columns):
    # Distinct, deterministic values so a misrouted decode is visible.
    return pd.DataFrame(
        {
            c: [round(0.1 * (j + 1) + i, 3) for i in range(len(index))]
            for j, c in enumerate(columns)
        },
        index=index,
    )


def _seed_frame(index, mean_yr):
    return pd.DataFrame(
        {
            "Home": [1, 0, 1][: len(index)],
            "MeanYr": [float(m) for m in mean_yr],
            "STDYr": [2.0] * len(index),
            "ZeroYr": [0.0] * len(index),
        },
        index=index,
    )


def test_dpo_head_accepts_a_slate_with_no_player_in_its_positions(_stub_start_values):
    # A receiving-yards slate can hold no back at all; the carries head then
    # decodes an empty batch, which the DPO grid has to take like the
    # elementwise families do (it crashed the 2021+ matrix rebuild).
    idx = ["A", "B"]
    params = pd.DataFrame({"mu": [3.0, 8.0], "phi": [1.5, 0.8]}, index=idx)
    stub = _run(
        "NFL",
        "carries",
        pd.DataFrame({"Home": [1, 0], "Player position": [2, 4], "f1": [0.4, 0.5]}, index=idx),
        pd.DataFrame({"keep": [1, 2]}, index=idx),
        {"model": _StubModel(params), "distribution": "DPO", "target_normalization": "none"},
        position_filter=[1, 3],
    )

    assert stub.playerProfile["proj carries mean"].isna().all()
    assert stub.playerProfile["keep"].tolist() == [1, 2]


def test_dpo_model_emits_mean_and_std_with_no_loc_anywhere(_stub_start_values):
    # NFL_carries is DPO: it emits mu/phi and never a loc. The head must decode
    # by family rather than renaming SkewNormal columns that do not exist.
    idx = ["A", "B"]
    params = pd.DataFrame({"mu": [3.0, 8.0], "phi": [1.5, 0.8]}, index=idx)
    stub = _run(
        "NFL",
        "carries",
        pd.DataFrame({"Home": [1, 0], "f1": [0.4, 0.5]}, index=idx),
        pd.DataFrame({"keep": [1, 2]}, index=idx),
        {"model": _StubModel(params), "distribution": "DPO", "target_normalization": "none"},
    )

    grid, log_pmf = dp_log_pmf_grid(params["mu"].to_numpy(), params["phi"].to_numpy())
    expected_mean = grid @ np.exp(log_pmf)
    np.testing.assert_allclose(stub.playerProfile["proj carries mean"], expected_mean)
    np.testing.assert_allclose(
        stub.playerProfile["proj carries std"], np.sqrt(expected_mean / params["phi"])
    )


def test_ratio_normalization_is_decoded_back_onto_the_stat_scale(_stub_start_values):
    # loc ~= 1.0 is a ratio of MeanYr, not a projection of one carry.
    idx = ["A", "B", "C"]
    mean_yr = [10.0, 20.0, 30.0]
    params = pd.DataFrame(
        {"loc": [1.0, 1.0, 1.0], "scale": [0.2, 0.2, 0.2], "alpha": [0.0, 0.0, 0.0]}, index=idx
    )
    stub = _run(
        "NFL",
        "attempts",
        _seed_frame(idx, mean_yr),
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": _StubModel(params),
            "distribution": "SkewNormal",
            "normalized": True,
            "target_normalization": "ratio_meanyr",
            "offset_meta": {"method": "ratio", "denom_col": "MeanYr"},
        },
    )

    np.testing.assert_allclose(stub.playerProfile["proj attempts mean"], mean_yr)
    np.testing.assert_allclose(stub.playerProfile["proj attempts std"], np.array(mean_yr) * 0.2)


def test_centered_normalization_adds_the_mean10_baseline_back(_stub_start_values):
    # NHL/MLB volume cells learn y - Mean10; loc is a residual, not a projection.
    idx = ["A", "B", "C"]
    player_stats = _seed_frame(idx, [10.0, 20.0, 30.0])
    player_stats["Mean10"] = [12.0, 18.0, 33.0]
    params = pd.DataFrame(
        {"loc": [1.0, -2.0, 0.5], "scale": [3.0, 3.0, 3.0], "alpha": [0.0, 0.0, 0.0]}, index=idx
    )
    stub = _run(
        "NHL",
        "timeOnIce",
        player_stats,
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": _StubModel(params),
            "distribution": "SkewNormal",
            "target_normalization": "centered_additive_mean10",
            "offset_meta": {"method": "mean10_additive", "prior_fallback_col": "MeanYr"},
        },
    )

    np.testing.assert_allclose(stub.playerProfile["proj timeOnIce mean"], [13.0, 16.0, 33.5])
    # The centered decode leaves scale absolute -- no baseline multiplier.
    np.testing.assert_allclose(stub.playerProfile["proj timeOnIce std"], 3.0)


def test_seeding_uses_the_artifacts_normalization_not_the_raw_player_mean():
    # start_values is added at predict time, so seeding a normalized model at
    # MeanYr is a straight additive offset on every row's loc.
    idx = ["A", "B", "C"]
    mean_yr = [10.0, 20.0, 30.0]
    model = _StubModel(_params(idx, ["loc", "scale", "alpha"]))
    _run(
        "NFL",
        "attempts",
        _seed_frame(idx, mean_yr),
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": model,
            "distribution": "SkewNormal",
            "normalized": True,
            "target_normalization": "ratio_meanyr",
            "offset_meta": {"method": "ratio", "denom_col": "MeanYr"},
        },
    )

    np.testing.assert_allclose(model.start_values[:, 0], 1.0)


def test_centered_seeding_starts_the_residual_at_zero():
    idx = ["A", "B", "C"]
    player_stats = _seed_frame(idx, [10.0, 20.0, 30.0])
    player_stats["Mean10"] = [12.0, 18.0, 33.0]
    model = _StubModel(_params(idx, ["loc", "scale", "alpha"]))
    _run(
        "NHL",
        "timeOnIce",
        player_stats,
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": model,
            "distribution": "SkewNormal",
            "target_normalization": "centered_additive_mean10",
            "offset_meta": {"method": "mean10_additive", "prior_fallback_col": "MeanYr"},
        },
    )

    np.testing.assert_allclose(model.start_values[:, 0], 0.0)


def test_volume_decode_matches_the_market_path_decode(_stub_start_values):
    # The whole point of routing both through training.baselines: a volume
    # projection and a market projection off the same artifact must agree.
    idx = ["A", "B", "C"]
    player_stats = _seed_frame(idx, [10.0, 20.0, 30.0])
    params = _params(idx, ["loc", "scale", "alpha"])
    meta = {"method": "ratio", "denom_col": "MeanYr"}
    stub = _run(
        "NFL",
        "attempts",
        player_stats.copy(),
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": _StubModel(params),
            "distribution": "SkewNormal",
            "normalized": True,
            "target_normalization": "ratio_meanyr",
            "offset_meta": meta,
        },
    )

    market_path = decode_skewnormal(params.copy(), player_stats, 0.0, meta, "ratio_meanyr")
    np.testing.assert_array_equal(
        stub.playerProfile["proj attempts mean"].to_numpy(), market_path["Projection"].to_numpy()
    )
    # The volume path publishes the predictive SD, not the SkewNormal scale the
    # market path carries as "Model Sigma" -- they differ by the skew factor.
    delta = market_path["Model Skew"] / np.sqrt(1 + market_path["Model Skew"] ** 2)
    np.testing.assert_allclose(
        stub.playerProfile["proj attempts std"].to_numpy(),
        market_path["Model Sigma"] * np.sqrt(1 - 2 * delta**2 / np.pi),
    )


def test_position_filter_drops_out_of_position_players(_stub_start_values):
    # NFL restricts each market to its depth-chart positions (carries -> [1, 3]);
    # an out-of-position player gets no projection columns.
    idx = ["A", "B", "C"]
    stub = _run(
        "NFL",
        "carries",
        pd.DataFrame(
            {"Home": [1, 0, 1], "Player position": [1, 2, 3], "MeanYr": [5.0, 9.0, 7.0]},
            index=idx,
        ),
        pd.DataFrame({"keep": [1, 2, 3]}, index=idx),
        {
            "model": _StubModel(_params(idx, ["mu", "phi"])),
            "distribution": "DPO",
            "target_normalization": "none",
        },
        position_filter=[1, 3],
    )

    assert (
        stub.playerProfile.loc["B", "proj carries mean"]
        != stub.playerProfile.loc["B", "proj carries mean"]
    )  # NaN: B is position 2
    assert stub.playerProfile.loc[["A", "C"], "proj carries mean"].notna().all()


def test_an_uncached_volume_model_is_read_from_the_shared_models_folder(
    monkeypatch, tmp_path, _stub_start_values
):
    """Serving and the volume head find a cell's pickle through one path builder."""
    idx = ["A", "B"]
    params = pd.DataFrame({"mu": [3.0, 8.0], "phi": [1.5, 0.8]}, index=idx)
    player_stats = pd.DataFrame({"Home": [1, 0], "f1": [0.4, 0.5]}, index=idx)
    filedict = {
        "model": _StubModel(params),
        "distribution": "DPO",
        "target_normalization": "none",
        "expected_columns": player_stats.columns.tolist(),
    }
    monkeypatch.setattr(io, "MODELS_DIR", tmp_path)
    with open(io.model_pickle_path("NFL", "carries"), "wb") as outfile:
        pickle.dump(filedict, outfile)
    stub = _Stub("NFL", player_stats, pd.DataFrame({"keep": [1, 2]}, index=idx), {})

    assert load_volume_model_params(stub, _OFFERS, "carries", _DATE) is True
    assert stub.playerProfile["proj carries mean"].notna().all()


def test_missing_pickle_returns_false_and_leaves_profile_untouched():
    # No cache entry and no ZZZ_absent.mdl on disk -> head must abort, return
    # False, and leave playerProfile untouched (NHL relies on this to skip its
    # budget scaling).
    player_stats = pd.DataFrame({"Home": [1, 0], "f1": [0.1, 0.2]}, index=["A", "B"])
    player_profile = pd.DataFrame({"keep": [1, 2]}, index=["A", "B"])
    stub = _Stub("ZZZ", player_stats, player_profile.copy(), {})

    result = load_volume_model_params(stub, _OFFERS, "absent", _DATE)

    assert result is False
    pd.testing.assert_frame_equal(stub.playerProfile, player_profile)


def test_snapshot_only_dependency_inference_zero_aligns_absent_historical_features(
    _stub_start_values,
):
    idx = ["A", "B"]
    model = _StubModel(_params(idx, ["loc", "scale", "alpha"]))
    stub = _Stub(
        "NFL",
        pd.DataFrame({"Home": [1, 0], "MeanYr": [5.0, 9.0]}, index=idx),
        pd.DataFrame({"keep": [1, 2]}, index=idx),
        {
            "NFL_attempts": {
                "expected_columns": ["Home", "MeanYr", "Player age_asof", "Team proe"],
                "model": model,
                "distribution": "SkewNormal",
            }
        },
    )
    stub.snapshot_only_rebuild = True

    assert load_volume_model_params(stub, _OFFERS, "attempts", _DATE) is True
    assert model.seen.columns.tolist() == ["Home", "MeanYr", "Player age_asof", "Team proe"]
    assert model.seen[["Player age_asof", "Team proe"]].eq(0).all().all()


def test_live_dependency_inference_keeps_missing_feature_failure_strict(_stub_start_values):
    idx = ["A", "B"]
    stub = _Stub(
        "NFL",
        pd.DataFrame({"Home": [1, 0]}, index=idx),
        pd.DataFrame({"keep": [1, 2]}, index=idx),
        {
            "NFL_attempts": {
                "expected_columns": ["Home", "Player age_asof"],
                "model": _StubModel(_params(idx, ["loc", "scale", "alpha"])),
                "distribution": "SkewNormal",
            }
        },
    )

    with pytest.raises(KeyError, match="Player age_asof"):
        load_volume_model_params(stub, _OFFERS, "attempts", _DATE)


_BUDGET_PARAMS = {
    "budget_mean": 240.0,
    "typical_rotation": 9,
    "avg_unmodeled_min": 14.0,
    "per_player_floor": 12.0,
    "per_player_cap": 40.0,
}


def _profile(means, stds, market="PTS", teams=None):
    return pd.DataFrame(
        {
            "team": [1] * len(means) if teams is None else teams,
            f"proj {market} mean": [float(m) for m in means],
            f"proj {market} std": [float(s) for s in stds],
        }
    )


def test_deficit_is_split_by_variance_share():
    # vars = [1, 4, 9] -> shares [1/14, 4/14, 9/14] of a +10 deficit.
    df = _profile([10, 20, 30], [1, 2, 3])

    apply_volume_budget(df, "PTS", df.index, target=70.0, per_player_cap=1000.0)

    expected = np.array([10, 20, 30]) + np.array([1, 4, 9]) / 14 * 10
    np.testing.assert_allclose(df["proj PTS mean"], expected)
    assert df["proj PTS mean"].sum() == pytest.approx(70.0)
    # The std follows the mean's ratio, so the cv survives.
    np.testing.assert_allclose(df["proj PTS std"] / df["proj PTS mean"], [0.1, 0.1, 0.1])


def test_zero_variance_falls_back_to_proportional_shares():
    df = _profile([10, 20, 30], [0, 0, 0])

    apply_volume_budget(df, "PTS", df.index, target=70.0, per_player_cap=1000.0)

    np.testing.assert_allclose(df["proj PTS mean"], [70 / 6, 70 / 3, 35.0])
    np.testing.assert_allclose(df["proj PTS std"], 0.0)


def test_per_player_cap_clips_the_mean_and_shrinks_its_std():
    df = _profile([10, 20, 30], [1, 2, 3])

    apply_volume_budget(df, "PTS", df.index, target=70.0, per_player_cap=25.0)

    assert df.loc[2, "proj PTS mean"] == 25.0
    assert df.loc[2, "proj PTS std"] == pytest.approx(3 * 25 / 30)
    assert df["proj PTS mean"].sum() < 70.0  # the cap costs the team its target


def test_ratio_floor_bounds_a_collapsing_std():
    # A -91 deficit drives player B's mean to zero; without the floor its std
    # would collapse with it and the fused shape would go degenerate.
    df = _profile([100, 1], [1, 1])

    apply_volume_budget(df, "PTS", df.index, target=10.0, per_player_cap=1000.0)

    assert df.loc[1, "proj PTS mean"] == 0.0
    # A std of 1 shrinks to a tenth, never further.
    assert df.loc[1, "proj PTS std"] == pytest.approx(0.1)


def test_projection_columns_stay_float64_without_a_dtype_warning():
    # The decode emits float64 (the raw model heads are float32); a rescale must
    # not silently narrow it back and trip pandas' incompatible-dtype warning.
    df = _profile([10, 20, 30], [1, 2, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        apply_volume_budget(df, "PTS", df.index, target=70.0, per_player_cap=1000.0)

    assert df["proj PTS mean"].dtype == np.float64
    assert df["proj PTS std"].dtype == np.float64


def test_budget_reserves_minutes_for_unmodeled_players():
    # 5 modeled of a 9-man rotation -> 4 * 14 = 56 minutes held back from 240.
    df = _profile([30] * 5, [3] * 5, market="MIN")

    scale_team_volume_to_budget(df, "MIN", **_BUDGET_PARAMS)

    assert df["proj MIN mean"].sum() == pytest.approx(184.0)


def test_budget_floor_wins_when_it_exceeds_the_reserved_budget():
    # 15 modeled players * a 20-minute floor = 300 > the 240 budget.
    df = _profile([5] * 15, [1] * 15, market="MIN")

    scale_team_volume_to_budget(df, "MIN", **{**_BUDGET_PARAMS, "per_player_floor": 20.0})

    assert df["proj MIN mean"].sum() == pytest.approx(300.0)


def test_unassigned_team_sentinel_rows_are_skipped():
    df = _profile([30] * 7, [3] * 7, market="MIN", teams=[0, 0, 1, 1, 1, 1, 1])
    before = df.loc[df["team"] == 0].copy()

    scale_team_volume_to_budget(df, "MIN", **_BUDGET_PARAMS)

    pd.testing.assert_frame_equal(df.loc[df["team"] == 0], before)
    # The sentinel rows do not count toward the rotation: 5 modeled, not 7.
    assert df.loc[df["team"] == 1, "proj MIN mean"].sum() == pytest.approx(184.0)


def test_a_listed_teams_targets_stand_as_their_models_read_them(monkeypatch):
    """Eight listed receivers draw nearly every target of a game: no reserve comes off them."""
    targets = [9.0, 7.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0]
    carries = [15.0, 9.0, 4.0, 2.0, 1.0, 0.5, 0.5, 0.0]
    read = {"attempts": [33.5] + [0.0] * 7, "carries": carries, "targets": targets}
    players = [f"P{i}" for i in range(8)]
    stats = StatsNFL()
    stats.playerProfile = pd.DataFrame({"team": ["KC"] * 8}, index=players)
    stats.teamProfile = pd.DataFrame({"plays_per_game": [62.0], "pass_rate": [0.55]}, index=["KC"])

    def project(stat_data, offers, market, date, position_filter):
        stat_data.playerProfile[f"proj {market} mean"] = read[market]
        stat_data.playerProfile[f"proj {market} std"] = [0.4 * mean for mean in read[market]]
        return True

    monkeypatch.setattr(nfl, "load_volume_model_params", project)

    stats.get_volume_stats({}, date(2026, 12, 28))

    assert stats.playerProfile["proj targets mean"].tolist() == targets
    # The rushing budget still squeezes a team whose listed backs read more than it can run.
    assert stats.playerProfile["proj carries mean"].sum() == pytest.approx(62.0 - 33.5 - 6)


def test_a_teams_carries_budget_counts_one_passer_whoever_is_listed(monkeypatch):
    """A team lists no quarterback, or a starter and his backup: one of them throws its passes."""
    plays, pass_rate, reserve = 62.0, 0.55, 6
    attempts = {"NONE": [0.0, 0.0, 0.0], "ONE": [33.0, 0.0, 0.0], "TWO": [33.0, 21.0, 0.0]}
    teams = [team for team in attempts for _ in range(3)]
    read = {
        "attempts": [mean for means in attempts.values() for mean in means],
        "carries": [15.0, 12.0, 9.0] * 3,
        "targets": [1.0] * 9,
    }
    stats = StatsNFL()
    stats.playerProfile = pd.DataFrame({"team": teams}, index=[f"P{i}" for i in range(9)])
    stats.teamProfile = pd.DataFrame(
        {"plays_per_game": [plays] * 3, "pass_rate": [pass_rate] * 3}, index=list(attempts)
    )

    def project(stat_data, offers, market, date, position_filter):
        stat_data.playerProfile[f"proj {market} mean"] = read[market]
        stat_data.playerProfile[f"proj {market} std"] = [0.4 * mean for mean in read[market]]
        return True

    monkeypatch.setattr(nfl, "load_volume_model_params", project)

    stats.get_volume_stats({}, date(2026, 12, 28))

    carries = stats.playerProfile.groupby("team")["proj carries mean"].sum()
    assert carries["ONE"] == pytest.approx(plays - 33.0 - reserve)
    assert carries["TWO"] == pytest.approx(carries["ONE"])
    assert carries["NONE"] == pytest.approx(plays * (1 - pass_rate) - reserve)
