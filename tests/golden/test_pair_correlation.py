"""The pair model: two legs' correlation by what each leg's player is."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal, norm

from sportstradamus.prediction import joint, pair_correlation
from sportstradamus.prediction.pair_correlation import Leg
from sportstradamus.stats import pair_links
from sportstradamus.training.markets import ALL_MARKETS

QB_YARDS = Leg("QB", "passing yards", {})
QB_ATTEMPTS = Leg("QB", "attempts", {})
QB_COMPLETIONS = Leg("QB", "completions", {})
WR_YARDS = Leg("WR", "receiving yards", {})
WR_CATCHES = Leg("WR", "receptions", {})
WR_TARGETS = Leg("WR", "targets", {})
FIRST_ASSISTS = Leg("F1", "assists", {})
FIRST_POINTS = Leg("F1", "points", {})
SECOND_ASSISTS = Leg("F2", "assists", {})
SECOND_POINTS = Leg("F2", "points", {})
BLUE_SHOTS = Leg("D1", "shots", {})
MATTHEWS_GOALS = Leg("F1", "goals", {}, "Auston Matthews")
NYLANDER_POINTS = Leg("F1", "points", {}, "William Nylander")
# Two linemates' link going into the game priced, the goals a game both earned a point on, read
# in both orders as the store gives it.
LINEMATES = {
    ("Auston Matthews", "William Nylander"): 0.3,
    ("William Nylander", "Auston Matthews"): 0.3,
}
# The prices a market's props take: a prop's chance is its tenth of the prices' over rate.
TENTHS = np.linspace(0.3, 0.7, 10)
SUPPORT = ["scope", "role_a", "market_a", "role_b", "market_b", "p_a", "p_b", "over_a", "over_b"]


def _settled(rng, n: int, rho, a=QB_YARDS, b=WR_YARDS, *, scope="team", share_b=np.nan):
    """``n`` settled pairs of one cell, one row a pair, drawn at correlation ``rho``.

    Each leg gets a chance of its own, one of ``TENTHS``, and goes over where its normal
    score falls below that chance's. Side a is the smaller (role, market), as ``fit`` takes
    pairs. ``rho`` and ``share_b`` are one value, or one a pair.
    """
    a, b = sorted((a, b), key=lambda leg: (leg.role, leg.market))
    p_a, p_b = rng.choice(TENTHS, (2, n))
    score_a, apart = rng.standard_normal((2, n))
    score_b = rho * score_a + np.sqrt(1 - rho**2) * apart
    return pd.DataFrame(
        {
            "scope": scope,
            "role_a": a.role,
            "market_a": a.market,
            "role_b": b.role,
            "market_b": b.market,
            "p_a": p_a,
            "p_b": p_b,
            "over_a": score_a < norm.ppf(p_a),
            "over_b": score_b < norm.ppf(p_b),
            "share_b": share_b,
        }
    )


def _counted(*parts: pd.DataFrame) -> pd.DataFrame:
    """Settled pairs as ``fit`` takes them: one row a support point, with its count ``n``."""
    pairs = pd.concat(parts, ignore_index=True)
    return pairs.groupby(SUPPORT, as_index=False).size().rename(columns={"size": "n"})


def _rho(eta: float) -> float:
    return pair_correlation.RHO_MAX * np.tanh(eta)


def _at_even_chances(
    landed: dict[tuple[str, str], tuple[int, int]], role: str, scope: str = "team"
) -> pd.DataFrame:
    """Pairs at even chances, counted: per market pair, how many landed on one side and how
    many split, half of each on either side."""
    outcomes = [(True, True, 0), (False, False, 0), (True, False, 1), (False, True, 1)]
    return pd.DataFrame(
        [
            {
                "scope": scope,
                "role_a": role,
                "market_a": low,
                "role_b": role,
                "market_b": high,
                "p_a": 0.5,
                "p_b": 0.5,
                "over_a": over_a,
                "over_b": over_b,
                "n": counts[split] / 2,
            }
            for (low, high), counts in landed.items()
            for over_a, over_b, split in outcomes
        ]
    )


def _exact_at_even_chances(agreed: int, split: int) -> tuple[float, float]:
    """The best constant of pairs at even chances, and its information.

    Two legs at even chances land on one side with chance 1/2 + arcsin(rho) / pi, so the best
    correlation is known in closed form; the information is the pairs' summed squared scores.
    """
    rho = np.sin(np.pi * (agreed / (agreed + split) - 0.5))
    eta = np.arctanh(rho / pair_correlation.RHO_MAX)
    density = 1 / (2 * np.pi * np.sqrt(1 - rho**2))
    per_eta = pair_correlation.RHO_MAX * (1 - np.tanh(eta) ** 2)
    each_side = 0.25 + np.arcsin(rho) / (2 * np.pi)
    information = agreed * (density / each_side * per_eta) ** 2
    information += split * (density / (0.5 - each_side) * per_eta) ** 2
    return eta, information


def _with_shares(rng, n: int, *, scope="team", spread=0.15) -> pd.DataFrame:
    """``n`` quarterback-by-receiver pairs whose correlation climbs with the receiver's share.

    The shares run ``spread`` either side of 0.2. A tenth are blank, and a blank one pairs
    as the middle of the range does.
    """
    share = rng.uniform(0.2 - spread, 0.2 + spread, n)
    share[rng.random(n) < 0.1] = np.nan
    eta = 0.3 + 4.0 * np.nan_to_num(share - 0.2)
    return _settled(rng, n, _rho(eta), scope=scope, share_b=share)


def _exact_eta(pairs: pd.DataFrame) -> float:
    """The constant that fits ``pairs`` best, priced on SciPy's bivariate normal.

    A leg that went under flips its score and a pair whose legs split flips the correlation,
    so every outcome is the chance that both scores fall below.
    """
    side = np.where(pairs[["over_a", "over_b"]], 1.0, -1.0)
    scores = norm.ppf(pairs[["p_a", "p_b"]]) * side
    agree = side.prod(axis=1) > 0

    def loss(eta: float) -> float:
        rho = _rho(eta)
        chance = np.r_[
            multivariate_normal.cdf(scores[agree], cov=[[1, rho], [rho, 1]]),
            multivariate_normal.cdf(scores[~agree], cov=[[1, -rho], [-rho, 1]]),
        ]
        return -np.log(chance).sum()

    return minimize_scalar(loss, bounds=(-2, 2), method="bounded", options={"xatol": 1e-8}).x


def _kept(n: int) -> float:
    """How much of itself a constant fitted on ``n`` pairs keeps in the kind-group form."""
    return n / (n + pair_correlation.SHRINK_PAIRS)


def _linked(
    rng, n: int, slope: float, *, base=0.2, spread=1.0, a=MATTHEWS_GOALS, b=NYLANDER_POINTS
) -> pd.DataFrame:
    """``n`` settled pairs of one cell, drawn at ``base`` plus ``slope`` a unit of their link,
    which runs ``spread`` either side of 1.5."""
    link = rng.uniform(1.5 - spread, 1.5 + spread, n)
    return _settled(rng, n, _rho(base + slope * (link - 1.5)), a, b).assign(link=link)


def _ridge_held(pairs: pd.DataFrame, offset, values: pd.Series) -> tuple[float, float]:
    """The slope a standard deviation of ``values`` that fits ``pairs`` best on top of
    ``offset`` less the ridge, priced on the copula's pair excess, and that deviation."""
    spread = values.std(ddof=0)
    standardized = np.nan_to_num((values - values.mean()) / spread)
    # As in ``_exact_eta``: flip an under's score, and the correlation where the legs split.
    side = np.where(pairs[["over_a", "over_b"]], 1.0, -1.0)
    score_a, score_b = (norm.ppf(pairs[["p_a", "p_b"]]) * side).T
    agree = side.prod(axis=1)

    def loss(per_sd: float) -> float:
        rho = agree * _rho(offset + standardized * per_sd)
        chance = norm.cdf(score_a) * norm.cdf(score_b) + joint.pair_excess(score_a, score_b, rho)
        return -np.log(chance).sum() + pair_correlation.SLOPE_RIDGE * per_sd**2

    best = minimize_scalar(loss, bounds=(-1, 1), method="bounded", options={"xatol": 1e-9}).x
    return best, spread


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
    weekly = {"pairs": {"team|passing yards|receiving yards": 0.5}, "cells": {}}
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


def test_the_committed_tables_key_every_constant_by_scope_and_the_leagues_markets():
    for league, table in pair_correlation.tables().items():
        markets = set(ALL_MARKETS[league])
        for cell in table["cells"]:
            scope, _, market_a, _, market_b = cell.split("|")
            assert scope in ("player", "team", "opp")
            assert {market_a, market_b} <= markets
        for pair in table.get("pairs", {}):
            scope, low, high = pair.split("|")
            assert scope in ("player", "team", "opp")
            assert low <= high
            assert {low, high} <= markets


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


@pytest.mark.parametrize(
    ("league", "position", "share", "role"),
    [
        # An NHL skater: forward or defenseman, by his power-play unit.
        ("NHL", "C1", pair_correlation.PP_FIRST, "F1"),
        ("NHL", "W3", pair_correlation.PP_FIRST - 1e-4, "F2"),
        ("NHL", "C", pair_correlation.PP_SECOND, "F2"),
        ("NHL", "W2", pair_correlation.PP_SECOND - 1e-4, "F0"),
        ("NHL", "D2", 0.6, "D1"),
        ("NHL", "D", np.nan, "D0"),
        ("NHL", "G1", 0.9, "G"),
        # The entry search's usage rank is not part of a role.
        ("NFL", "WR2", np.nan, "WR"),
        ("NFL", "QB", 0.3, "QB"),
        ("NBA", "P1", np.nan, ""),
        ("WNBA", "G2", np.nan, ""),
        # MLB's role is the lineup slot itself.
        ("MLB", "B3", np.nan, "B3"),
        ("MLB", "P", np.nan, "P"),
    ],
)
def test_a_legs_role_is_cut_from_its_listed_position_and_its_trailing_shares(
    league, position, share, role
):
    shares = pd.DataFrame({"powerPlayShare": [share]})

    assert pair_correlation.roles(league, pd.Series([position]), shares).tolist() == [role]


def test_every_league_reads_the_shares_its_role_and_its_slopes_are_cut_from():
    for league, by_group in pair_correlation.ROLE_SHARES.items():
        assert set(by_group.values()) <= set(pair_correlation.SHARE_COLUMNS[league])
    assert pair_correlation.SHARE_COLUMNS["NHL"] == ["powerPlayShare"]


def test_a_pair_reads_its_cell_else_its_market_pair_else_zero():
    table = {
        "pairs": {"team|assists|points": 0.2, "opp|points|shots": -0.4},
        "cells": {"team|D1|points|F1|assists": 0.5},
    }

    def served(scope: str, one: Leg, other: Leg) -> float:
        forward = pair_correlation.correlation(table, "NHL", scope, one, other, {})
        assert pair_correlation.correlation(table, "NHL", scope, other, one, {}) == forward
        return forward

    assert served("team", FIRST_ASSISTS, Leg("D1", "points", {})) == pytest.approx(_rho(0.5))
    assert served("team", SECOND_ASSISTS, Leg("D1", "points", {})) == pytest.approx(_rho(0.2))
    # A market pair is keyed by its markets in order, whatever roles carry them.
    assert served("opp", BLUE_SHOTS, FIRST_POINTS) == pytest.approx(_rho(-0.4))
    assert served("team", BLUE_SHOTS, FIRST_POINTS) == 0.0


def test_fit_recovers_each_market_pairs_planted_correlation():
    rng = np.random.default_rng(51)
    planted = [
        (FIRST_ASSISTS, FIRST_POINTS, 0.45),
        (FIRST_POINTS, BLUE_SHOTS, -0.15),
        (FIRST_ASSISTS, BLUE_SHOTS, 0.2),
    ]

    table = pair_correlation.fit(
        _counted(*(_settled(rng, 20_000, rho, a, b) for a, b, rho in planted))
    )

    for a, b, rho in planted:
        assert pair_correlation.correlation(table, "NHL", "team", a, b, {}) == pytest.approx(
            rho, abs=0.03
        )


def test_counted_pairs_fit_as_the_pairs_they_count():
    rng = np.random.default_rng(52)
    pairs = [
        _settled(rng, 6_000, 0.4, FIRST_ASSISTS, FIRST_POINTS),
        _settled(rng, 6_000, 0.0, SECOND_ASSISTS, SECOND_POINTS),
        _settled(rng, 3_000, -0.2, FIRST_POINTS, BLUE_SHOTS, scope="opp"),
    ]
    one_a_row = pd.concat(pairs, ignore_index=True)[SUPPORT].assign(n=1)
    counted = _counted(*pairs)
    assert len(counted) < len(one_a_row) / 10

    by_row, by_count = pair_correlation.fit(one_a_row), pair_correlation.fit(counted)

    assert by_count["pairs"] == pytest.approx(by_row["pairs"], abs=1e-9)
    assert by_count["cells"] == pytest.approx(by_row["cells"], abs=1e-9)


def test_a_market_pair_keeps_its_information_share_of_its_scopes_spread():
    # Teammates' market pairs spread wide; opponents' sit near zero, so they keep less.
    landed = {
        "team": {
            ("assists", "points"): (70, 30),
            ("goals", "shots"): (52, 48),
            ("hits", "points"): (45, 55),
        },
        "opp": {("assists", "points"): (530, 470), ("goals", "shots"): (495, 505)},
    }

    table = pair_correlation.fit(
        pd.concat([_at_even_chances(pairs, "F1", scope) for scope, pairs in landed.items()])
    )

    shares = []
    for scope, pairs in landed.items():
        eta, information = np.array([_exact_at_even_chances(*n) for n in pairs.values()]).T
        spread = (information @ eta**2 - len(eta)) / information.sum()
        kept = eta * information * spread / (information * spread + 1)
        found = [table["pairs"][f"{scope}|{low}|{high}"] for low, high in pairs]
        assert found == pytest.approx(kept, abs=1e-9)
        shares.append(kept / eta)
    assert shares[1].max() < 0.7 < shares[0].min()


def test_a_market_pair_seen_is_written_even_when_it_keeps_nothing():
    # As many pairs landing on one side as splitting: the constant fits at exactly zero.
    table = pair_correlation.fit(_at_even_chances({("assists", "points"): (500, 500)}, "F1"))

    assert table == {"pairs": {"team|assists|points": 0.0}, "cells": {}}


def test_a_role_cell_with_real_spread_keeps_most_of_its_own_constant():
    rng = np.random.default_rng(53)

    table = pair_correlation.fit(
        _counted(
            _settled(rng, 10_000, 0.5, FIRST_ASSISTS, FIRST_POINTS),
            _settled(rng, 10_000, 0.0, SECOND_ASSISTS, SECOND_POINTS),
        )
    )

    assert set(table["cells"]) == {"team|F1|assists|F1|points", "team|F2|assists|F2|points"}
    first = pair_correlation.correlation(table, "NHL", "team", FIRST_ASSISTS, FIRST_POINTS, {})
    second = pair_correlation.correlation(table, "NHL", "team", SECOND_ASSISTS, SECOND_POINTS, {})
    assert first == pytest.approx(0.5, abs=0.03)
    assert second == pytest.approx(0.0, abs=0.03)
    # A cell with no pairs of its own reads the market pair, between the two.
    unseen = pair_correlation.correlation(table, "NHL", "team", SECOND_ASSISTS, FIRST_POINTS, {})
    assert unseen == pytest.approx(_rho(table["pairs"]["team|assists|points"]))
    assert second < unseen < first


def test_cells_that_hold_the_same_pairs_add_nothing_to_their_market_pair():
    one = _settled(np.random.default_rng(54), 5_000, 0.3, FIRST_ASSISTS, FIRST_POINTS)
    copies = [one.assign(role_a=role, role_b=role) for role in ("F0", "F1", "F2")]

    table = pair_correlation.fit(_counted(*copies))

    assert table["cells"] == {}
    found = pair_correlation.correlation(table, "NHL", "team", FIRST_ASSISTS, FIRST_POINTS, {})
    assert found == pytest.approx(0.3, abs=0.03)


def test_a_cell_too_thin_for_a_constant_reads_its_market_pair():
    rng = np.random.default_rng(55)
    floor = pair_correlation.MIN_CELL_PAIRS
    third_assists, third_points = Leg("F0", "assists", {}), Leg("F0", "points", {})

    table = pair_correlation.fit(
        _counted(
            _settled(rng, 5_000, 0.5, FIRST_ASSISTS, FIRST_POINTS),
            _settled(rng, 5_000, -0.1, SECOND_ASSISTS, SECOND_POINTS),
            _settled(rng, floor - 1, -0.6, third_assists, third_points),
        )
    )

    assert set(table["cells"]) == {"team|F1|assists|F1|points", "team|F2|assists|F2|points"}
    thin = pair_correlation.correlation(table, "NHL", "team", third_assists, third_points, {})
    assert thin == pytest.approx(_rho(table["pairs"]["team|assists|points"]))


def test_a_cell_alone_in_its_market_pair_is_that_pair():
    # A league of one role, every cell its market pair: twenty well-sampled market pairs near
    # zero hold the spread down, so three thin strong ones keep little of themselves. A cell
    # level would re-fit what their shrinkage took and call it a role.
    landed = {(f"a{i:02d}", f"b{i:02d}"): (1005, 995)[:: (-1) ** i] for i in range(20)}
    landed |= {(f"c{i}", f"d{i}"): (agreed, 80 - agreed) for i, agreed in enumerate((64, 62, 60))}

    table = pair_correlation.fit(_at_even_chances(landed, ""))

    assert table["cells"] == {}
    assert len(table["pairs"]) == len(landed)
    scoring, dishes = Leg("", "c0", {}), Leg("", "d0", {})
    found = pair_correlation.correlation(table, "NBA", "team", dishes, scoring, {})
    assert found == pytest.approx(_rho(table["pairs"]["team|c0|d0"]))


def test_a_market_pair_whose_legs_always_agree_stays_within_the_bound():
    rng = np.random.default_rng(57)
    # One player's two fantasy scores: both over or both under, every time.
    chance, over = rng.choice(TENTHS, 400), rng.random(400) < 0.5
    agreeing = _settled(rng, 400, 0.0, FIRST_ASSISTS, FIRST_POINTS, scope="player").assign(
        p_a=chance, p_b=chance, over_a=over, over_b=over
    )

    table = pair_correlation.fit(
        _counted(agreeing, _settled(rng, 5_000, 0.6, FIRST_POINTS, BLUE_SHOTS, scope="player"))
    )

    value = table["pairs"]["player|assists|points"]
    assert 0 < value <= pair_correlation.MAX_ETA


def test_fit_kind_groups_recovers_a_planted_correlation():
    table = pair_correlation.fit_kind_groups(
        _settled(np.random.default_rng(41), 20_000, 0.4), "NFL"
    )

    found = pair_correlation.correlation(table, "NFL", "team", QB_YARDS, WR_YARDS, {})

    assert found == pytest.approx(0.4, abs=0.03)


def test_fit_kind_groups_shrinks_a_cell_toward_its_group_and_the_group_toward_zero():
    rng = np.random.default_rng(42)
    # Two cells of one group: passing yards and attempts are one kind of market, receiving
    # yards and receptions another.
    yards = _settled(rng, 400, 0.5)
    volume = _settled(rng, 200, -0.2, QB_ATTEMPTS, WR_CATCHES)
    both = pd.concat([yards, volume], ignore_index=True)

    table = pair_correlation.fit_kind_groups(both, "NFL")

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


def test_fit_kind_groups_stops_a_cell_whose_legs_always_agree_at_the_bound():
    rng = np.random.default_rng(49)
    # One player's two fantasy scores: both over or both under, every time.
    chance, over = rng.uniform(0.2, 0.8, 200), rng.random(200) < 0.5
    pairs = _settled(rng, 200, 0.0, scope="player").assign(
        p_a=chance, p_b=chance, over_a=over, over_b=over
    )

    table = pair_correlation.fit_kind_groups(pairs, "NFL")

    group = table["groups"]["player|QB|WR|pass|rec"]
    assert group == pytest.approx(_kept(200) * pair_correlation.MAX_ETA, abs=1e-6)
    cell = table["cells"]["player|QB|passing yards|WR|receiving yards"]
    expected = _kept(200) * pair_correlation.MAX_ETA + (1 - _kept(200)) * group
    assert cell == pytest.approx(expected, abs=1e-6)


def test_correlation_orders_its_two_legs_itself():
    rng = np.random.default_rng(43)
    pairs = [_settled(rng, 500, 0.5), _settled(rng, 500, -0.3, WR_YARDS, WR_CATCHES)]
    table = pair_correlation.fit_kind_groups(pd.concat(pairs, ignore_index=True), "NFL")

    # The second cell has one role on both sides: the market alone orders its legs.
    for first, second in ((QB_YARDS, WR_YARDS), (WR_YARDS, WR_CATCHES)):
        cell = f"team|{first.role}|{first.market}|{second.role}|{second.market}"
        swapped = pair_correlation.correlation(table, "NFL", "team", second, first, {})
        assert swapped == pair_correlation.correlation(table, "NFL", "team", first, second, {})
        assert swapped == pytest.approx(_rho(table["cells"][cell]))


def test_a_cell_too_thin_for_a_constant_reads_its_kind_group():
    rng = np.random.default_rng(44)
    floor = pair_correlation.MIN_CELL_PAIRS
    # Three cells of one group; the two small ones run against the large one.
    pairs = [
        _settled(rng, 2_000, 0.4),
        _settled(rng, floor, -0.5, QB_ATTEMPTS, WR_CATCHES),
        _settled(rng, floor - 1, -0.5, QB_COMPLETIONS, WR_TARGETS),
    ]

    table = pair_correlation.fit_kind_groups(pd.concat(pairs, ignore_index=True), "NFL")

    assert set(table["cells"]) == {
        "team|QB|passing yards|WR|receiving yards",
        "team|QB|attempts|WR|receptions",
    }
    thin = pair_correlation.correlation(table, "NFL", "team", QB_COMPLETIONS, WR_TARGETS, {})
    group = table["groups"]["team|QB|WR|pass|rec"]
    assert thin == pytest.approx(_rho(group))


def test_a_pair_with_no_cell_and_no_kind_group_reads_zero():
    rng = np.random.default_rng(45)
    thin_group = _settled(rng, pair_correlation.MIN_CELL_PAIRS - 1, 0.6, scope="opp")
    pairs = pd.concat([_settled(rng, 2_000, 0.4), thin_group], ignore_index=True)

    table = pair_correlation.fit_kind_groups(pairs, "NFL")

    assert set(table["groups"]) == {"team|QB|WR|pass|rec"}
    assert pair_correlation.correlation(table, "NFL", "opp", QB_YARDS, WR_YARDS, {}) == 0.0
    # A market the league gives no kind has neither, whatever group its roles make.
    unkind = Leg("WR", "longest reception", {})
    assert pair_correlation.correlation(table, "NFL", "team", QB_YARDS, unkind, {}) == 0.0


def test_fit_kind_groups_gives_a_role_group_a_slope_on_the_receivers_share():
    pairs = _with_shares(np.random.default_rng(46), 20_000)

    table = pair_correlation.fit_kind_groups(pairs, "NFL")

    slope = table["slopes"]["team|QB|WR|pass|rec"]
    assert slope["share"] == "target share"
    assert slope["center"] == pytest.approx(pairs["share_b"].mean())
    assert slope["slope"] > 0

    def with_share(shares: dict[str, float]) -> float:
        receiver = Leg("WR", "receiving yards", shares)
        return pair_correlation.correlation(table, "NFL", "team", receiver, QB_YARDS, {})

    # What the pairs were drawn at, a tenth of a share either side of the middle.
    low, high = with_share({"target share": 0.10}), with_share({"target share": 0.30})
    assert low == pytest.approx(_rho(-0.1), abs=0.08)
    assert high == pytest.approx(_rho(0.7), abs=0.08)
    constant = table["cells"]["team|QB|passing yards|WR|receiving yards"]
    at_the_centre = pytest.approx(_rho(constant))
    assert with_share({"target share": slope["center"]}) == at_the_centre
    assert with_share({}) == at_the_centre
    assert with_share({"target share": np.nan}) == at_the_centre


def test_a_role_slope_is_the_ridge_held_optimum_beside_the_cells_constant():
    pairs = _with_shares(np.random.default_rng(48), 600)

    table = pair_correlation.fit_kind_groups(pairs, "NFL")

    constant = table["cells"]["team|QB|passing yards|WR|receiving yards"]
    best, spread = _ridge_held(pairs, constant, pairs["share_b"])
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
def test_fit_kind_groups_gives_no_slope(n: int, drawn: dict):
    table = pair_correlation.fit_kind_groups(
        _with_shares(np.random.default_rng(47), n, **drawn), "NFL"
    )

    assert len(table["cells"]) == 1
    assert table["slopes"] == {}


def test_a_role_cells_share_slope_moves_its_constant_by_side_bs_share():
    """Whichever order the legs come in. A cell whose constant is its market pair's still reads
    its slope; a leg with no share on record reads the constant alone."""
    table = {
        "pairs": {"team|passing yards|receiving yards": 0.2},
        "cells": {"team|QB|passing yards|WR|receiving yards": 0.4},
        "slopes": {
            "team|QB|passing yards|WR|receiving yards": {
                "share": "target share",
                "center": 0.2,
                "slope": 2.0,
            },
            "team|QB|passing yards|TE|receiving yards": {
                "share": "target share",
                "center": 0.15,
                "slope": 1.0,
            },
        },
    }
    receiver = Leg("WR", "receiving yards", {"target share": 0.3})
    tight_end = Leg("TE", "receiving yards", {"target share": 0.25})

    for one, other in ((QB_YARDS, receiver), (receiver, QB_YARDS)):
        found = pair_correlation.correlation(table, "NFL", "team", one, other, {})
        assert found == pytest.approx(_rho(0.4 + 2.0 * (0.3 - 0.2)))
    with_tight_end = pair_correlation.correlation(table, "NFL", "team", QB_YARDS, tight_end, {})
    assert with_tight_end == pytest.approx(_rho(0.2 + 1.0 * (0.25 - 0.15)))
    unknown = pair_correlation.correlation(table, "NFL", "team", QB_YARDS, WR_YARDS, {})
    assert unknown == pytest.approx(_rho(0.4))


def test_a_share_slope_recovers_the_slope_its_pairs_were_drawn_at():
    """One slope a role cell the league's role shares name, read from side b's share."""
    pairs = _with_shares(np.random.default_rng(56), 20_000)
    table = pair_correlation.fit(_counted(pairs))

    slopes = pair_correlation.fit_share_slopes(table, pairs, "NFL")

    cell = "team|QB|passing yards|WR|receiving yards"
    assert slopes.keys() == {cell}
    assert slopes[cell]["share"] == "target share"
    assert slopes[cell]["center"] == pytest.approx(pairs["share_b"].mean())
    table["slopes"] = slopes

    def with_share(share: float) -> float:
        receiver = Leg("WR", "receiving yards", {"target share": share})
        return pair_correlation.correlation(table, "NFL", "team", receiver, QB_YARDS, {})

    # What the pairs were drawn at, a tenth of a share either side of the middle.
    assert with_share(0.10) == pytest.approx(_rho(-0.1), abs=0.08)
    assert with_share(0.30) == pytest.approx(_rho(0.7), abs=0.08)


def test_a_share_slope_is_the_ridge_held_optimum_on_top_of_each_pairs_table_constant():
    pairs = _with_shares(np.random.default_rng(57), 600)
    table = {"pairs": {"team|passing yards|receiving yards": 0.25}, "cells": {}}

    slope = pair_correlation.fit_share_slopes(table, pairs, "NFL")[
        "team|QB|passing yards|WR|receiving yards"
    ]

    best, spread = _ridge_held(pairs, 0.25, pairs["share_b"])
    assert slope["slope"] == pytest.approx(best / spread, rel=1e-3)


@pytest.mark.parametrize(
    ("n", "drawn"),
    [
        pytest.param(20_000, {"scope": "opp"}, id="outside the role shares"),
        pytest.param(pair_correlation.MIN_SLOPE_PAIRS - 1, {}, id="too few pairs"),
        pytest.param(20_000, {"spread": 0.005}, id="a share that barely varies"),
    ],
)
def test_fit_share_slopes_gives_no_slope(n: int, drawn: dict):
    pairs = _with_shares(np.random.default_rng(58), n, **drawn)

    assert (
        pair_correlation.fit_share_slopes(pair_correlation.fit(_counted(pairs)), pairs, "NFL") == {}
    )


def test_every_linked_market_is_its_leagues_and_its_links_are_collected():
    assert pair_correlation.LINK_MARKETS.keys() <= set(pair_links.LEAGUES)
    for league, (leads, follows) in pair_correlation.LINK_MARKETS.items():
        assert leads | follows <= set(ALL_MARKETS[league])


def test_a_link_runs_from_its_leading_markets_leg_whichever_order_the_legs_come_in():
    """The NBA's link is the passes from the assists leg's player to the scorer, not back."""
    passer, scorer = Leg("", "AST", {}, "Tyrese Haliburton"), Leg("", "PTS", {}, "Pascal Siakam")
    feeds = {
        ("Tyrese Haliburton", "Pascal Siakam"): 1.2,
        ("Pascal Siakam", "Tyrese Haliburton"): 0.3,
    }
    table = {
        "pairs": {"team|AST|PTS": 0.02},
        "cells": {},
        "slopes": {"team|AST|PTS": {"center": 0.45, "slope": 0.07}},
    }

    for one, other in ((passer, scorer), (scorer, passer)):
        found = pair_correlation.correlation(table, "NBA", "team", one, other, feeds)
        assert found == pytest.approx(_rho(0.02 + 0.07 * (1.2 - 0.45)))


def test_a_linked_pair_moves_off_its_table_constant_by_its_slope_on_the_link():
    """Whichever order the legs come in; a pair with no link going into the game reads the
    table alone."""
    table = {
        "pairs": {"team|goals|points": 0.1},
        "cells": {},
        "slopes": {"team|goals|points": {"center": 0.1, "slope": 0.5}},
    }

    for one, other in ((MATTHEWS_GOALS, NYLANDER_POINTS), (NYLANDER_POINTS, MATTHEWS_GOALS)):
        found = pair_correlation.correlation(table, "NHL", "team", one, other, LINEMATES)
        assert found == pytest.approx(_rho(0.1 + 0.5 * (0.3 - 0.1)))
    alone = pair_correlation.correlation(table, "NHL", "team", MATTHEWS_GOALS, NYLANDER_POINTS, {})
    assert alone == pytest.approx(_rho(0.1))


def test_a_link_slope_recovers_the_slope_its_pairs_were_drawn_at():
    pairs = _linked(np.random.default_rng(53), 40_000, 0.3)

    slopes = pair_correlation.fit_link_slopes(pair_correlation.fit(_counted(pairs)), pairs)

    assert slopes.keys() == {"team|goals|points"}
    assert slopes["team|goals|points"]["center"] == pytest.approx(pairs["link"].mean())
    assert slopes["team|goals|points"]["slope"] == pytest.approx(0.3, abs=0.05)


def test_a_link_slope_is_the_ridge_held_optimum_on_top_of_each_pairs_table_constant():
    """The first unit's pairs read their cell's constant, the second unit's their market
    pair's."""
    rng = np.random.default_rng(54)
    pairs = pd.concat(
        [
            _linked(rng, 300, 0.3, base=0.6, a=FIRST_ASSISTS, b=FIRST_POINTS),
            _linked(rng, 300, 0.3, base=0.25, a=SECOND_ASSISTS, b=SECOND_POINTS),
        ],
        ignore_index=True,
    )
    table = {"pairs": {"team|assists|points": 0.25}, "cells": {"team|F1|assists|F1|points": 0.6}}

    slope = pair_correlation.fit_link_slopes(table, pairs)["team|assists|points"]

    offset = np.where(pairs["role_a"] == "F1", 0.6, 0.25)
    best, spread = _ridge_held(pairs, offset, pairs["link"])
    assert slope["center"] == pytest.approx(pairs["link"].mean())
    assert slope["slope"] == pytest.approx(best / spread, rel=1e-3)


@pytest.mark.parametrize(
    ("n", "spread"),
    [
        pytest.param(pair_correlation.MIN_SLOPE_PAIRS - 1, 1.0, id="too few linked pairs"),
        pytest.param(20_000, 0.005, id="a link that barely varies"),
    ],
)
def test_fit_link_slopes_gives_no_slope(n: int, spread: float):
    pairs = _linked(np.random.default_rng(55), n, 0.3, spread=spread)

    assert pair_correlation.fit_link_slopes(pair_correlation.fit(_counted(pairs)), pairs) == {}
