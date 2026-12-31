"""The strategies package: ``bet pickem``'s entries, Kelly staking and the profit sim.

``construct_entries`` builds, ranks and dedupes each variant's entries off the board and
``bet pickem`` writes them as the recommendations ``bet kelly`` re-sizes. ``strategies.kelly``
sizes a stake on fractional Kelly under its caps. ``strategies.profit_sim`` is the Monte-Carlo
sim the ship gate and Receipts read, with ``precompute_profit_sim_summary``'s nightly grid and
``helpers.platform_payout``'s Boost-to-payout conversion beside it.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from sportstradamus.analysis import (
    PROFIT_SIM_STRATEGIES,
    precompute_profit_sim_summary,
)
from sportstradamus.helpers import (
    UNDERDOG_BOOST_BASELINE,
    io,
    platform_payout,
)
from sportstradamus.strategies.kelly import (
    DEFAULT_KELLY_FRACTION,
    MAX_FRACTION_OF_BANKROLL,
    NO_EVIDENCE_SHRINKAGE,
    KellyCandidate,
    fractional_kelly_stake,
    joint_kelly_portfolio,
    kelly,
    kelly_edge,
)
from sportstradamus.strategies.profit_sim import (
    compute_payout,
    simulate_strategy,
    summarize_runs,
)
from sportstradamus.strategies.underdog_pickem import (
    PickemConfig,
    construct_entries,
    pickem_build,
)
from tests.golden.test_ledger import _pool_load


def _canonical_leg(player, *, market, league, game, platform="Underdog"):
    return {
        "player": player,
        "team": "",
        "market": market,
        "stat": "PTS",
        "bet": "Over",
        "line": 4.5,
        "league": league,
        "game": game,
        "date": "2026-05-08",
        "platform": platform,
        "win_prob": 0.6,
        "boost": 1.0,
        "push_prob": 0.0,
        "kelly": 0.0,
    }


def _parlay(
    legs,
    *,
    bet_size=None,
    ev=0.9,
    model_ev=2.5,
    payout=3.0,
    league="WNBA",
    game="A/B",
    platform="Underdog",
    pair_modifiers=None,
):
    """Parlay row shaped like ``prediction.parlay._parlay_row``.

    ``legs``: player names, or ``(player, raw platform market)`` pairs; bare
    names get the platform's raw Points market. ``ev`` is the fitted value of a
    unit staked, ``model_ev`` the model's claim beside it. ``pair_modifiers``: one
    per leg pair, every pair unmodified when omitted.
    """
    default_market = "Points" if platform == "Underdog" else "points"
    pairs = [(leg, default_market) if isinstance(leg, str) else leg for leg in legs]
    return {
        "Game": game,
        "Date": "2026-05-08",
        "League": league,
        "Platform": platform,
        "EV": ev,
        "Model EV": model_ev,
        "Market EV": model_ev * 0.95,
        "Boost": payout,
        "Boost Pairs": pair_modifiers or (1.0,) * (len(legs) * (len(legs) - 1) // 2),
        "Rec Bet": 0.0,
        "Bet Size": bet_size or len(legs),
        "legs": [
            _canonical_leg(p, market=m, league=league, game=game, platform=platform)
            for p, m in pairs
        ],
    }


def test_every_scored_record_reaches_each_variants_search(monkeypatch, tmp_path):
    """No leg gate: a leg the old gate dropped for its read, its book or their gap still
    seeds entries, as on the board, and the rank chooses among them."""
    legs = pd.DataFrame(
        {
            "League": "NBA",
            "Player": ["Edge", "Weak Read", "No Book", "Far From Book"],
            "Win Prob": [0.56, 0.51, 0.58, 0.70],
            "Market Prob": [0.54, 0.505, float("nan"), 0.55],
            "Boost": 1.0,
        }
    ).to_dict("records")
    log: dict[str, list] = {}

    _pool_load(monkeypatch, tmp_path, dict.fromkeys(("Underdog", "Sleeper"), legs), log)

    everyone = ["Edge", "Weak Read", "No Book", "Far From Book"]
    searched = {(platform, variant): records for platform, variant, records, _ in log["searched"]}
    assert {key: [leg["Player"] for leg in records] for key, records in searched.items()} == {
        (platform, variant): everyone
        for platform in ("Underdog", "Sleeper")
        for variant in ("power", "flex")
    }


def _only_underdog_loaded(monkeypatch, parlay_dfs: dict[str, pd.DataFrame]) -> None:
    """Fake ``pool_load``: Underdog's board holds ``parlay_dfs``, and Sleeper's search failed."""
    monkeypatch.setattr(
        "sportstradamus.strategies.underdog_pickem.pool_load",
        lambda config: ({"Underdog": (parlay_dfs, pd.DataFrame())}, ["Sleeper"]),
    )


def test_construct_entries_raises_naming_the_platform_whose_board_failed(monkeypatch):
    """``bet pickem`` builds one platform's entries: with that platform's board gone there is
    nothing to build, and the error says whose board it was."""
    _only_underdog_loaded(monkeypatch, {"power": pd.DataFrame([_parlay(["L1", "L2", "L3"])])})

    with pytest.raises(RuntimeError, match="Sleeper"):
        construct_entries(PickemConfig(entry_sizes=(3,)), platform="Sleeper")


def test_bet_pickem_says_in_one_line_what_it_lacks(monkeypatch, tmp_path: Path):
    """No pool on a box with no board run yet, or no board for the platform asked for."""
    out = ["--out", str(tmp_path / "rec.yaml")]
    monkeypatch.setattr(io, "LEDGER_POOL_PATH", tmp_path / "ledger_pool.parquet")
    no_pool = CliRunner().invoke(pickem_build, out)
    _only_underdog_loaded(monkeypatch, {"power": pd.DataFrame([_parlay(["L1", "L2", "L3"])])})
    no_board = CliRunner().invoke(pickem_build, ["--platform", "sleeper", *out])

    for result, lacking in (
        (no_pool, "ledger_pool.parquet is missing"),
        (no_board, "Sleeper has no board"),
    ):
        assert isinstance(result.exception, SystemExit) and result.exit_code == 1, result
        assert result.output.startswith("Error: ") and lacking in result.output


def test_entry_hit_chance_and_value_come_from_the_rows_fitted_ev():
    """``EV`` is the fitted value of a unit staked; ``Model EV``, the model's claim beside
    it, prices nothing."""
    cfg = PickemConfig(entry_sizes=(3,), contest_variants=("power",))
    parlay_dfs = {
        "power": pd.DataFrame([_parlay(["L1", "L2", "L3"], ev=0.90, model_ev=1.50, payout=6.0)])
    }

    (entry,) = construct_entries(cfg, parlay_dfs=parlay_dfs)

    assert entry.payout_multiplier == 6.0
    assert entry.joint_prob == pytest.approx(0.15)
    assert entry.ev == pytest.approx(-0.10)


def _bet_pickem(out_path: Path) -> None:
    """``bet pickem`` for the 2026-05-08 slate, its recommendations written to ``out_path``."""
    result = CliRunner().invoke(pickem_build, ["--date", "2026-05-08", "--out", str(out_path)])
    assert result.exit_code == 0, result.output


def test_bet_pickem_writes_its_boards_entries_as_yaml(monkeypatch, tmp_path: Path):
    _only_underdog_loaded(
        monkeypatch, {"power": pd.DataFrame([_parlay(["L1", "L2", "L3"], model_ev=1.5)])}
    )
    yaml = pytest.importorskip("yaml")
    out_path = tmp_path / "rec.yaml"

    _bet_pickem(out_path)

    payload = yaml.safe_load(out_path.read_text())
    assert len(payload["entries"]) == 1
    assert payload["date"] == "2026-05-08"
    assert payload["entries"][0]["contest_variant"] == "power"
    assert payload["entries"][0]["entry_size"] == 3
    # Display legs are rendered from the canonical ``legs`` records via
    # leg_label — non-empty, one per leg record.
    assert payload["entries"][0]["legs"] == [
        "L1 Over 4.5 Points",
        "L2 Over 4.5 Points",
        "L3 Over 4.5 Points",
    ]
    assert "joint_prob" in payload["entries"][0]
    assert "payout_multiplier" in payload["entries"][0]


def test_dedupe_max_overlap():
    cfg = PickemConfig(
        entry_sizes=(3,),
        contest_variants=("power",),
        top_k=10,
        max_overlap=2,
    )
    parlay_dfs = {
        "power": pd.DataFrame(
            [
                _parlay(["L1", "L2", "L3"], model_ev=1.5),
                _parlay(["L1", "L2", "L3"], model_ev=1.5),  # exact dup
            ]
        )
    }
    out = construct_entries(
        cfg,
        parlay_dfs=parlay_dfs,
    )
    assert len(out) == 1


def test_entry_carries_the_product_of_its_pair_modifiers():
    """The search prices an entry on its legs' multipliers times the product of its
    same-game pair modifiers; the ledger settles a winner on that same product."""
    cfg = PickemConfig(entry_sizes=(3,), contest_variants=("power",))
    parlay_dfs = {
        "power": pd.DataFrame(
            [_parlay(["L1", "L2", "L3"], model_ev=1.5, pair_modifiers=(1.0, 0.9, 0.8))]
        )
    }

    (entry,) = construct_entries(cfg, parlay_dfs=parlay_dfs)

    assert entry.pair_modifier == pytest.approx(0.72)


def test_bet_kelly_sizes_the_yaml_bet_pickem_emits_on_each_entrys_fitted_chance(
    monkeypatch, tmp_path: Path
):
    """An entry valued above 1 gets a Kelly stake (here the 0.5 % cap of a 1,000 bankroll);
    one valued under 1 gets none, though the model claims 2.5 for both."""
    parlays = pd.DataFrame(
        [_parlay(["W1", "W2", "W3"], ev=1.2), _parlay(["L1", "L2", "L3"], ev=0.9)]
    )
    _only_underdog_loaded(monkeypatch, {"power": parlays})
    out_path = tmp_path / "rec.yaml"
    _bet_pickem(out_path)

    result = CliRunner().invoke(kelly, ["--bankroll", "1000", "--from", str(out_path)])

    assert result.exit_code == 0, result.output
    rows = [line.split("|") for line in result.output.splitlines()[2:]]
    stake_by_ev = {float(cells[6]): float(cells[7]) for cells in rows}
    assert stake_by_ev == {0.2: 5.0, -0.1: 0.0}


def test_bet_commands_say_what_to_pass_for_a_malformed_bankroll_or_date(tmp_path: Path):
    rec = tmp_path / "rec.yaml"
    rec.write_text("entries: []\n")
    cases = [
        (kelly, ["--bankroll", "1k", "--from", str(rec)], "pass a dollar amount"),
        (kelly, ["--bankroll", "nan", "--from", str(rec)], "pass a dollar amount"),
        (kelly, ["--bankroll", "inf", "--from", str(rec)], "pass a dollar amount"),
        (pickem_build, ["--date", "tomorrow"], "pass YYYY-MM-DD or 'today'"),
    ]
    for command, args, hint in cases:
        result = CliRunner().invoke(command, args)

        assert result.exit_code == 2, result.output
        assert hint in result.output


def test_positive_ev_matches_closed_form():
    # b=2, p=0.5, fraction=0.25, bankroll=$1000 → f* = (2*0.5 - 0.5)/2 = 0.25
    # quarter-Kelly = 0.0625; cap at 0.005 → expected stake $5.00.
    stake = fractional_kelly_stake(
        bankroll=Decimal("1000"),
        win_prob=0.5,
        payout_multiplier=Decimal("3"),
        fraction=DEFAULT_KELLY_FRACTION,
    )
    assert stake == Decimal("5.00")


def test_hard_cap_active():
    # Big edge → uncapped stake exceeds 0.5 % of bankroll → cap should pin it.
    stake = fractional_kelly_stake(
        bankroll=Decimal("1000"),
        win_prob=0.9,
        payout_multiplier=Decimal("3"),
    )
    cap = Decimal("1000") * Decimal(repr(MAX_FRACTION_OF_BANKROLL))
    assert stake == cap.quantize(Decimal("0.01"))


def test_portfolio_respects_total_budget():
    bankroll = Decimal("1000")
    out = joint_kelly_portfolio(
        bankroll=bankroll,
        candidates=[
            KellyCandidate("a", win_prob=0.6, payout_multiplier=Decimal("3")),
            KellyCandidate("b", win_prob=0.65, payout_multiplier=Decimal("3")),
        ],
        fraction=DEFAULT_KELLY_FRACTION,
    )
    total = sum(out.values(), Decimal("0"))
    assert total <= bankroll * Decimal(repr(DEFAULT_KELLY_FRACTION))


def test_no_evidence_prior_stakes_a_long_entry_nothing():
    # The manufactured-edge scenario NO_EVIDENCE_SHRINKAGE exists for: a 5-leg
    # entry's tiny joint probability against a 20x payout. The no-evidence prior
    # must stake zero through the SHRINKAGE_FLOOR check...
    stake = fractional_kelly_stake(
        bankroll=Decimal("1000"),
        win_prob=0.03,
        payout_multiplier=Decimal("20"),
        model_shrinkage=NO_EVIDENCE_SHRINKAGE,
    )
    assert stake == Decimal("0")

    # ...and no shrinkage value manufactures one, because the anchor is the book's
    # implied 1/20 = 0.05 and the model's 0.03 is below it. Under the old coin-flip
    # anchor every one of these staked, which is the bug the reject was hiding.
    for s_any in (0.01, 0.05, 0.25, 1.0):
        assert fractional_kelly_stake(
            bankroll=Decimal("1000"),
            win_prob=0.03,
            payout_multiplier=Decimal("20"),
            model_shrinkage=s_any,
        ) == Decimal("0")

    # A model that genuinely beats the book's line still stakes, scaled by trust,
    # and nothing at zero trust.
    assert fractional_kelly_stake(
        bankroll=Decimal("1000"),
        win_prob=0.10,
        payout_multiplier=Decimal("20"),
        model_shrinkage=1.0,
    ) > Decimal("0")
    assert fractional_kelly_stake(
        bankroll=Decimal("1000"),
        win_prob=0.10,
        payout_multiplier=Decimal("20"),
        model_shrinkage=0.0,
    ) == Decimal("0")


def test_zero_shrinkage_is_exactly_zero_edge_at_every_payout():
    # The property the book anchor exists for. Under the old coin-flip anchor
    # zero trust scored +0.25 at 3x and +0.46 at 15x, so a no-evidence leg looked
    # recommendable at any payout above 2x and had to be special-cased away.
    for payout in (1.5, 2.0, 3.0, 6.0, 15.0, 100.0):
        assert kelly_edge(
            win_prob=0.9, payout_multiplier=payout, model_shrinkage=0.0
        ) == pytest.approx(0.0, abs=1e-12)

    # Trust scales the edge away from the book's line rather than toward 0.5.
    assert kelly_edge(win_prob=0.9, payout_multiplier=3.0, model_shrinkage=1.0) > 0
    assert kelly_edge(win_prob=0.1, payout_multiplier=3.0, model_shrinkage=1.0) < 0


# Net win per $1 on an unboosted Underdog pick (raw Boost 1.0): the per-pick baseline less
# the stake.
_UNDERDOG_NET = UNDERDOG_BOOST_BASELINE - 1


def _make_offers(n_days: int = 3, hit_pattern: list[bool] | None = None) -> pd.DataFrame:
    """Build a tiny exploded-offer frame with deterministic structure.

    One player per day, Model P=0.7, Books=0.55, Boost=1.0, Platform=Underdog.
    ``hit_pattern`` (if given) defines the per-day Hit outcome — defaults to
    alternating True/False.
    """
    if hit_pattern is None:
        hit_pattern = [(i % 2) == 0 for i in range(n_days)]
    rows = []
    for i in range(n_days):
        rows.append(
            {
                "Player": f"P{i}",
                "Market": "points",
                "Platform": "Underdog",
                "Boost": 1.0,
                "Win Prob": 0.7,
                "Model EV": 0.7,
                "Kelly": 0.05,
                "Market EV": 0.55,
                "Hit": hit_pattern[i],
                "_date": pd.Timestamp(f"2026-01-{i + 1:02d}").date(),
            }
        )
    return pd.DataFrame(rows)


def test_payout_underdog_scales_raw_boost_by_baseline():
    # Underdog persists its raw multiplier; the gross payout is boost x the per-pick baseline.
    assert compute_payout(pd.Series({"Platform": "Underdog", "Boost": 1.0})) == pytest.approx(
        _UNDERDOG_NET
    )
    assert compute_payout(pd.Series({"Platform": "Underdog", "Boost": 2.0})) == pytest.approx(
        2.0 * UNDERDOG_BOOST_BASELINE - 1
    )


def test_payout_takes_a_game_line_at_its_posted_price():
    # A game line's Boost is the full posted payout on either app, no pick'em baseline in it.
    line = {"Platform": "Underdog", "Boost": 2.06, "Game Market": "moneyline"}
    assert compute_payout(pd.Series(line)) == pytest.approx(1.06)


def test_kelly_sizing_caps_at_five_percent():
    # Sleeper with Boost=2 → payout=2, b=1; p=0.99 → kelly_f = (1*0.99 - 0.01)/1
    # = 0.98 raw, capped at 0.05. Lost bet → bankroll = 1000 - 50 = 950.
    df = _make_offers(n_days=1, hit_pattern=[False])
    df.loc[0, "Platform"] = "Sleeper"
    df.loc[0, "Boost"] = 2.0
    df.loc[0, "Win Prob"] = 0.99
    result = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.5,
        min_books_p=0.0,
        max_bets_day=10,
        sizing_pct=0.0,
        use_kelly=True,
        initial_bankroll=1000.0,
        n_mc=1,
    )
    assert result.iloc[0]["bankroll"] == pytest.approx(950.0)
    assert result.iloc[0]["daily_pnl"] == pytest.approx(-50.0)


def test_sleeper_win_settles_net_not_gross():
    # Bug 1: a winning Sleeper bet adds net (boost - 1), not gross boost. Boost=2,
    # flat 10% of 1000 = 100 stake, win → +100 * (2 - 1) = +100 → 1100 (the old
    # gross-as-net bug added 100 * 2 = +200 → 1200).
    df = _make_offers(n_days=1, hit_pattern=[True])
    df.loc[0, "Platform"] = "Sleeper"
    df.loc[0, "Boost"] = 2.0
    result = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.5,
        min_books_p=0.0,
        max_bets_day=10,
        sizing_pct=10.0,
        use_kelly=False,
        initial_bankroll=1000.0,
        n_mc=1,
    )
    assert result.iloc[0]["bankroll"] == pytest.approx(1100.0)


def test_non_finite_boost_row_excluded():
    # Bug 3: an inf boost is unpriceable; the eligibility filter drops it before
    # the sim. The sole row has inf boost → no eligible bets → empty result.
    df = _make_offers(n_days=1, hit_pattern=[True])
    df.loc[0, "Boost"] = np.inf
    result = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.5,
        min_books_p=0.0,
        max_bets_day=10,
        sizing_pct=10.0,
        use_kelly=False,
        initial_bankroll=1000.0,
        n_mc=1,
    )
    assert result.empty


def _flat_common() -> dict:
    return {
        "prob_col": "Win Prob",
        "ranking": "Kelly",
        "min_model_p": 0.5,
        "min_books_p": 0.0,
        "max_bets_day": 10,
        "sizing_pct": 10.0,
        "use_kelly": False,
        "initial_bankroll": 1000.0,
        "n_mc": 1,
    }


def test_daily_exposure_cap_bounds_total_stake():
    # Two finite UD bets same day, flat 10% each = 200 total; a 5%-of-1000 cap
    # (= 50) bounds the day's wagered to 50 (first funded, rest clipped/broken).
    same_day = pd.Timestamp("2026-01-01").date()
    df = pd.DataFrame(
        [
            {
                "Player": p,
                "Market": "points",
                "Platform": "Underdog",
                "Boost": 1.0,
                "Win Prob": 0.7,
                "Model EV": 0.7,
                "Kelly": 0.05,
                "Market EV": 0.55,
                "Hit": False,
                "_date": same_day,
            }
            for p in ("A", "B")
        ]
    )
    uncapped = simulate_strategy(df, **_flat_common())
    capped = simulate_strategy(df, **_flat_common(), daily_exposure_cap=0.05)
    assert uncapped.iloc[0]["daily_pnl"] == pytest.approx(-200.0)
    assert capped.iloc[0]["daily_pnl"] == pytest.approx(-50.0)


def test_summarize_winning_run_positive_roi():
    df = _make_offers(n_days=3, hit_pattern=[True, True, True])
    result = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.5,
        min_books_p=0.0,
        max_bets_day=10,
        sizing_pct=10.0,
        use_kelly=False,
        initial_bankroll=1000.0,
        n_mc=1,
    )
    summary = summarize_runs(result, initial_bankroll=1000.0)
    # 3 winning bets at 10% flat sizing at the Underdog payout → mean_final > 1000
    assert summary["roi"] > 0
    assert summary["win_rate"] == pytest.approx(1.0)
    # No drawdown on a monotonically increasing bankroll
    assert summary["max_drawdown"] == pytest.approx(0.0)


def test_caller_rng_overrides_default_seed():
    # Supplying an rng explicitly is honored — the same rng over two calls
    # yields identical results, and the path that consumes rng (
    # ``len(day_bets) > max_bets_day``) does in fact get invoked.
    rows = []
    for i in range(20):
        rows.append(
            {
                "Player": f"P{i}",
                "Market": "points",
                "Platform": "Underdog",
                "Boost": 1.0,
                "Win Prob": 0.6 + 0.01 * i,
                "Model EV": 0.6 + 0.01 * i,
                "Kelly": 0.05 + 0.01 * i,
                "Market EV": 0.55,
                "Hit": (i % 3) == 0,
                "_date": pd.Timestamp("2026-01-01").date(),
            }
        )
    df = pd.DataFrame(rows)
    r1 = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.0,
        min_books_p=0.0,
        max_bets_day=3,
        sizing_pct=1.0,
        use_kelly=False,
        initial_bankroll=1000.0,
        n_mc=1,
        rng=np.random.default_rng(123),
    )
    r2 = simulate_strategy(
        df,
        prob_col="Win Prob",
        ranking="Kelly",
        min_model_p=0.0,
        min_books_p=0.0,
        max_bets_day=3,
        sizing_pct=1.0,
        use_kelly=False,
        initial_bankroll=1000.0,
        n_mc=1,
        rng=np.random.default_rng(123),
    )
    pd.testing.assert_frame_equal(r1, r2)


def _exploded(n_days: int = 40, today: date = date(2026, 6, 1)) -> pd.DataFrame:
    # One resolved offer per day, alternating hit/miss, all inside the universe
    # (Model EV > 1 and Market EV > 1). Win Prob drives Kelly sizing.
    rows = []
    for i in range(n_days):
        d = today - timedelta(days=i)
        rows.append(
            {
                "Date": d.isoformat(),
                "Player": f"P{i % 7}",
                "Market": "PTS",
                "League": "NBA",
                "Platform": "Underdog",
                "Boost": 1.9,
                "Win Prob": 0.60,
                "Market Prob": 0.55,
                "Model EV": 1.14,  # 0.60 * 1.9
                "Market EV": 1.045,  # 0.55 * 1.9
                "Kelly": 0.15,
                "Bet": "Over",
                "Result": "Over" if i % 2 == 0 else "Under",
                "Hit": 1 if i % 2 == 0 else 0,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.slow
def test_precompute_grid_one_row_per_strategy_and_horizon():
    grid = precompute_profit_sim_summary(_exploded(), today=date(2026, 6, 1), n_mc=2)
    # Every strategy appears; rows are (strategy, horizon) with the metric columns.
    assert set(grid["Strategy"]) == set(PROFIT_SIM_STRATEGIES)
    for col in ("Strategy", "Horizon", "ROI", "Sharpe", "Max Drawdown", "Win%"):
        assert col in grid.columns
    # 40 days of data → the 7d and 30d horizons populate; one row per strategy each.
    per_strategy = grid.groupby("Strategy").size()
    assert (per_strategy >= 2).all()
    assert np.isfinite(grid["ROI"]).all()


def test_strategies_carry_the_owner_risk_knobs():
    # Conservative caps daily exposure at 5%, Moderate at 10%; Kelly variants are
    # fractional (< full Kelly). These are the knobs the owner specified.
    assert PROFIT_SIM_STRATEGIES["Flat · Conservative"]["daily_exposure_cap"] == 0.05
    assert PROFIT_SIM_STRATEGIES["Flat · Moderate"]["daily_exposure_cap"] == 0.10
    assert PROFIT_SIM_STRATEGIES["Flat · Conservative"]["flat_off_initial"] is True
    assert PROFIT_SIM_STRATEGIES["Kelly · Conservative"]["kelly_fraction"] < 1.0
    assert PROFIT_SIM_STRATEGIES["Kelly · Moderate"]["use_kelly"] is True


def test_underdog_scales_by_the_baseline_and_sleeper_is_as_posted():
    assert platform_payout(1.0, "Underdog") == pytest.approx(UNDERDOG_BOOST_BASELINE)
    assert platform_payout(1.5, "Sleeper") == pytest.approx(1.5)
    assert platform_payout(0.0, "Underdog") == 0.0
