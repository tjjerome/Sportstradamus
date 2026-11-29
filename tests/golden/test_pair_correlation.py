"""The pair model: two legs' correlation by what each leg's player is."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal, norm

from sportstradamus.prediction import joint, pair_correlation
from sportstradamus.prediction.pair_correlation import Leg

QB_YARDS = Leg("QB", "passing yards", {})
QB_ATTEMPTS = Leg("QB", "attempts", {})
QB_COMPLETIONS = Leg("QB", "completions", {})
WR_YARDS = Leg("WR", "receiving yards", {})
WR_CATCHES = Leg("WR", "receptions", {})
WR_TARGETS = Leg("WR", "targets", {})


def _settled(rng, n: int, rho, a=QB_YARDS, b=WR_YARDS, *, scope="team", share_b=np.nan):
    """``n`` settled pairs of one cell, as ``fit`` takes them, drawn at correlation ``rho``.

    Each leg gets a chance of its own and goes over where its normal score falls below that
    chance's. ``rho`` and ``share_b`` are one value, or one a pair.
    """
    p_a, p_b = rng.uniform(0.2, 0.8, (2, n))
    score_a, apart = rng.standard_normal((2, n))
    score_b = rho * score_a + np.sqrt(1 - rho**2) * apart
    return pd.DataFrame(
        {
            "scope": scope,
            "position_a": a.position,
            "market_a": a.market,
            "position_b": b.position,
            "market_b": b.market,
            "p_a": p_a,
            "p_b": p_b,
            "over_a": score_a < norm.ppf(p_a),
            "over_b": score_b < norm.ppf(p_b),
            "share_b": share_b,
        }
    )


def _with_shares(rng, n: int, *, scope="team", spread=0.15) -> pd.DataFrame:
    """``n`` quarterback-by-receiver pairs whose correlation climbs with the receiver's share.

    The shares run ``spread`` either side of 0.2. A tenth are blank, and a blank one pairs
    as the middle of the range does.
    """
    share = rng.uniform(0.2 - spread, 0.2 + spread, n)
    share[rng.random(n) < 0.1] = np.nan
    eta = 0.3 + 4.0 * np.nan_to_num(share - 0.2)
    rho = pair_correlation.RHO_MAX * np.tanh(eta)
    return _settled(rng, n, rho, scope=scope, share_b=share)


def _exact_eta(pairs: pd.DataFrame) -> float:
    """The constant that fits ``pairs`` best, priced on SciPy's bivariate normal.

    A leg that went under flips its score and a pair whose legs split flips the correlation,
    so every outcome is the chance that both scores fall below.
    """
    side = np.where(pairs[["over_a", "over_b"]], 1.0, -1.0)
    scores = norm.ppf(pairs[["p_a", "p_b"]]) * side
    agree = side.prod(axis=1) > 0

    def loss(eta: float) -> float:
        rho = pair_correlation.RHO_MAX * np.tanh(eta)
        chance = np.r_[
            multivariate_normal.cdf(scores[agree], cov=[[1, rho], [rho, 1]]),
            multivariate_normal.cdf(scores[~agree], cov=[[1, -rho], [-rho, 1]]),
        ]
        return -np.log(chance).sum()

    return minimize_scalar(loss, bounds=(-2, 2), method="bounded", options={"xatol": 1e-8}).x


def _kept(n: int) -> float:
    """How much of itself a constant fitted on ``n`` pairs keeps."""
    return n / (n + pair_correlation.SHRINK_PAIRS)


def test_the_pair_excess_prices_each_pair_at_its_own_correlation():
    p_a = np.array([0.05, 0.30, 0.50, 0.70, 0.95])
    p_b = np.array([0.60, 0.20, 0.50, 0.85, 0.10])
    rho = np.array([-0.90, -0.30, 0.20, 0.60, 0.95])
    z_a, z_b = norm.ppf(p_a), norm.ppf(p_b)

    both = p_a * p_b + joint.pair_excess(z_a, z_b, rho)

    exact = [
        multivariate_normal.cdf([a, b], cov=[[1.0, r], [r, 1.0]])
        for a, b, r in zip(z_a, z_b, rho, strict=True)
    ]
    assert both == pytest.approx(exact, abs=1e-6)


def test_a_leagues_weekly_table_is_read_ahead_of_the_committed_one(tmp_path, monkeypatch):
    weekly = {
        "cells": {"team|QB|passing yards|WR|receiving yards": 0.5},
        "groups": {},
        "slopes": {},
    }
    for league in ("nfl", "xfl"):
        (tmp_path / league).mkdir()
        (tmp_path / league / "corr_pairs.json").write_text(
            json.dumps({"fitted": {"through": "2026-11-29"}, "table": weekly})
        )
    # Uncached, so neither read outlives the test.
    monkeypatch.setattr(pair_correlation, "tables", pair_correlation.tables.__wrapped__)
    committed = pair_correlation.tables()
    monkeypatch.setattr(pair_correlation, "LEAGUES_DIR", tmp_path)

    tables = pair_correlation.tables()

    assert committed["NFL"] != weekly
    assert tables["NFL"] == weekly
    # A league the committed file does not name is served from its weekly table alone.
    assert "XFL" not in committed
    assert tables["XFL"] == weekly


def test_the_committed_tables_key_every_cell_by_scope_position_and_market():
    for league, table in pair_correlation.tables().items():
        for cell in table["cells"]:
            scope, _, market_a, _, market_b = cell.split("|")
            assert scope in ("player", "team", "opp")
            assert {market_a, market_b} <= set(pair_correlation.MARKET_TYPES[league])


def test_trailing_shares_average_a_players_own_last_games_through_each_row():
    games = pd.date_range("2026-09-06", periods=12, freq="7D").strftime("%Y-%m-%d")
    steady = np.arange(1.0, 13.0)
    # His first game carries no value, so his third is still short of three.
    late = np.r_[np.nan, np.arange(100.0, 1200.0, 100.0)]
    log = pd.DataFrame(
        {
            "player": np.repeat(["steady", "late"], 12),
            "gameday": np.tile(games, 2),
            "target share": np.r_[steady, late],
            "carry share": np.r_[steady, late] * 2,
        }
    ).sample(frac=1.0, random_state=3)

    shares = pair_correlation.trailing_shares(
        log, "player", "gameday", ["target share", "carry share"]
    )

    expected = [np.nan, np.nan, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.5, 6.5, 7.5, 8.5]
    expected += [
        np.nan,
        np.nan,
        np.nan,
        200.0,
        250.0,
        300.0,
        350.0,
        400.0,
        450.0,
        550.0,
        650.0,
        750.0,
    ]
    assert shares.index.equals(log.index)
    in_game_order = shares.sort_index()
    assert in_game_order["target share"].to_numpy() == pytest.approx(expected, nan_ok=True)
    assert in_game_order["carry share"].to_numpy() == pytest.approx(
        np.multiply(expected, 2), nan_ok=True
    )


def test_fit_recovers_a_planted_correlation():
    table = pair_correlation.fit(_settled(np.random.default_rng(41), 20_000, 0.4), "NFL")

    found = pair_correlation.correlation(table, "NFL", "team", QB_YARDS, WR_YARDS)

    assert found == pytest.approx(0.4, abs=0.03)


def test_fit_shrinks_a_cell_toward_its_group_and_the_group_toward_zero():
    rng = np.random.default_rng(42)
    # Two cells of one group: passing yards and attempts are one kind of market, receiving
    # yards and receptions another.
    yards = _settled(rng, 400, 0.5)
    volume = _settled(rng, 200, -0.2, QB_ATTEMPTS, WR_CATCHES)
    both = pd.concat([yards, volume], ignore_index=True)

    table = pair_correlation.fit(both, "NFL")

    group = table["groups"]["team|QB|WR|pass|rec"]
    assert group == pytest.approx(_kept(600) * _exact_eta(both), abs=1e-4)
    cells = {
        "team|QB|passing yards|WR|receiving yards": yards,
        "team|QB|attempts|WR|receptions": volume,
    }
    assert set(table["cells"]) == set(cells)
    for cell, own in cells.items():
        expected = _kept(len(own)) * _exact_eta(own) + (1 - _kept(len(own))) * group
        assert table["cells"][cell] == pytest.approx(expected, abs=1e-4)


def test_a_cell_whose_legs_always_agree_stops_at_the_bound():
    rng = np.random.default_rng(49)
    # One player's two fantasy scores: both over or both under, every time.
    chance, over = rng.uniform(0.2, 0.8, 200), rng.random(200) < 0.5
    pairs = _settled(rng, 200, 0.0, scope="player").assign(
        p_a=chance, p_b=chance, over_a=over, over_b=over
    )

    table = pair_correlation.fit(pairs, "NFL")

    group = table["groups"]["player|QB|WR|pass|rec"]
    assert group == pytest.approx(_kept(200) * pair_correlation.MAX_ETA, abs=1e-6)
    cell = table["cells"]["player|QB|passing yards|WR|receiving yards"]
    expected = _kept(200) * pair_correlation.MAX_ETA + (1 - _kept(200)) * group
    assert cell == pytest.approx(expected, abs=1e-6)


def test_correlation_orders_its_two_legs_itself():
    rng = np.random.default_rng(43)
    pairs = [_settled(rng, 500, 0.5), _settled(rng, 500, -0.3, WR_YARDS, WR_CATCHES)]
    table = pair_correlation.fit(pd.concat(pairs, ignore_index=True), "NFL")

    # The second cell has one position on both sides: the market alone orders its legs.
    for first, second in ((QB_YARDS, WR_YARDS), (WR_YARDS, WR_CATCHES)):
        cell = f"team|{first.position}|{first.market}|{second.position}|{second.market}"
        swapped = pair_correlation.correlation(table, "NFL", "team", second, first)
        assert swapped == pair_correlation.correlation(table, "NFL", "team", first, second)
        assert swapped == pytest.approx(pair_correlation.RHO_MAX * np.tanh(table["cells"][cell]))


def test_a_cell_too_thin_for_a_constant_reads_its_groups():
    rng = np.random.default_rng(44)
    floor = pair_correlation.MIN_CELL_PAIRS
    # Three cells of one group; the two small ones run against the large one.
    pairs = [
        _settled(rng, 2_000, 0.4),
        _settled(rng, floor, -0.5, QB_ATTEMPTS, WR_CATCHES),
        _settled(rng, floor - 1, -0.5, QB_COMPLETIONS, WR_TARGETS),
    ]

    table = pair_correlation.fit(pd.concat(pairs, ignore_index=True), "NFL")

    assert set(table["cells"]) == {
        "team|QB|passing yards|WR|receiving yards",
        "team|QB|attempts|WR|receptions",
    }
    thin = pair_correlation.correlation(table, "NFL", "team", QB_COMPLETIONS, WR_TARGETS)
    group = table["groups"]["team|QB|WR|pass|rec"]
    assert thin == pytest.approx(pair_correlation.RHO_MAX * np.tanh(group))


def test_a_pair_with_no_cell_and_no_group_reads_zero():
    rng = np.random.default_rng(45)
    thin_group = _settled(rng, pair_correlation.MIN_CELL_PAIRS - 1, 0.6, scope="opp")
    pairs = pd.concat([_settled(rng, 2_000, 0.4), thin_group], ignore_index=True)

    table = pair_correlation.fit(pairs, "NFL")

    assert set(table["groups"]) == {"team|QB|WR|pass|rec"}
    assert pair_correlation.correlation(table, "NFL", "opp", QB_YARDS, WR_YARDS) == 0.0
    # A market the league gives no kind has neither, whatever group its positions make.
    unkind = Leg("WR", "longest reception", {})
    assert pair_correlation.correlation(table, "NFL", "team", QB_YARDS, unkind) == 0.0


def test_fit_gives_a_role_group_a_slope_on_the_receivers_share():
    pairs = _with_shares(np.random.default_rng(46), 20_000)

    table = pair_correlation.fit(pairs, "NFL")

    slope = table["slopes"]["team|QB|WR|pass|rec"]
    assert slope["share"] == "target share"
    assert slope["center"] == pytest.approx(pairs["share_b"].mean())
    assert slope["slope"] > 0

    def with_share(shares: dict[str, float]) -> float:
        receiver = Leg("WR", "receiving yards", shares)
        return pair_correlation.correlation(table, "NFL", "team", receiver, QB_YARDS)

    # What the pairs were drawn at, a tenth of a share either side of the middle.
    low, high = with_share({"target share": 0.10}), with_share({"target share": 0.30})
    assert low == pytest.approx(pair_correlation.RHO_MAX * np.tanh(-0.1), abs=0.08)
    assert high == pytest.approx(pair_correlation.RHO_MAX * np.tanh(0.7), abs=0.08)
    constant = table["cells"]["team|QB|passing yards|WR|receiving yards"]
    at_the_centre = pytest.approx(pair_correlation.RHO_MAX * np.tanh(constant))
    assert with_share({"target share": slope["center"]}) == at_the_centre
    assert with_share({}) == at_the_centre
    assert with_share({"target share": np.nan}) == at_the_centre


def test_a_role_slope_is_the_ridge_held_optimum_beside_the_cells_constant():
    pairs = _with_shares(np.random.default_rng(48), 600)

    table = pair_correlation.fit(pairs, "NFL")

    share = pairs["share_b"]
    spread = share.std(ddof=0)
    standardized = np.nan_to_num((share - share.mean()) / spread)
    constant = table["cells"]["team|QB|passing yards|WR|receiving yards"]
    # As in ``_exact_eta``: flip an under's score, and the correlation where the legs split.
    side = np.where(pairs[["over_a", "over_b"]], 1.0, -1.0)
    score_a, score_b = (norm.ppf(pairs[["p_a", "p_b"]]) * side).T
    agree = side.prod(axis=1)

    def loss(per_sd: float) -> float:
        rho = agree * pair_correlation.RHO_MAX * np.tanh(constant + standardized * per_sd)
        chance = norm.cdf(score_a) * norm.cdf(score_b) + joint.pair_excess(score_a, score_b, rho)
        return -np.log(chance).sum() + pair_correlation.SLOPE_RIDGE * per_sd**2

    best = minimize_scalar(loss, bounds=(-1, 1), method="bounded", options={"xatol": 1e-9}).x
    # Unheld, 600 pairs put the slope near the 4.0 a share they were drawn at.
    assert 0 < best / spread < 2.0
    assert table["slopes"]["team|QB|WR|pass|rec"]["slope"] == pytest.approx(best / spread, rel=1e-3)


@pytest.mark.parametrize(
    ("n", "drawn"),
    [
        pytest.param(20_000, {"scope": "opp"}, id="outside the role groups"),
        pytest.param(pair_correlation.MIN_SLOPE_PAIRS - 1, {}, id="too few pairs"),
        pytest.param(20_000, {"spread": 0.005}, id="a share that barely varies"),
    ],
)
def test_fit_gives_no_slope(n: int, drawn: dict):
    table = pair_correlation.fit(_with_shares(np.random.default_rng(47), n, **drawn), "NFL")

    assert len(table["cells"]) == 1
    assert table["slopes"] == {}
