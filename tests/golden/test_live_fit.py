"""The EV fit: the weights it recovers, what its prior holds, and the price it gives."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from sportstradamus.blend import live_fit
from sportstradamus.blend.game_validation import pregame_game_forecasts, validated_game_prices


def test_game_release_measures_returns_on_the_three_largest_quoted_edges_each_date():
    days = pd.date_range("2026-09-01", periods=91)
    rows = pd.DataFrame(
        {
            "Date": day,
            "Result": "Under" if losing else "Over",
            "Game Result": "loss" if losing else "win",
            "Win Prob": 0.35 if losing else 0.97,
            "Sim Prob": 0.35 if losing else 0.97,
            "Fit Prob": 0.35 if losing else 0.97,
            "Game Fair Prob": 0.57,
            "Book Prob": 0.60,
            "Game ID": str(option),
            "Game Window": "full",
            "Game Market": "moneyline",
            "Game Outcome": "home",
            "Game Tie": "loss",
            "Line": 0,
            "Game Published At": day,
            "Commence": day + pd.Timedelta(hours=1),
            "Game Option ID": str(option),
            "Push Prob": 0.0,
            "Game Cost": "0.5" if losing else "0.8",
            "Game Return": "1",
        }
        for day in days
        for option in range(10)
        for losing in [option == 0]
    )
    kwargs = {
        "min_legs": 100,
        "min_dates": 14,
        "as_of": days[-1] + pd.Timedelta(days=1),
        "first_start": rows.groupby("Date")["Commence"].min().dt.tz_localize("UTC"),
        "simulate": True,
        "full_game": True,
    }
    assert validated_game_prices(rows, **kwargs)
    assert not validated_game_prices(rows.drop(columns="Game Cost"), **kwargs)

    single_winner = (
        rows.loc[rows["Game Option ID"].eq("1")].tail(1).assign(League="NBA", Platform="Underdog")
    )
    official = pd.Series(
        [days[-1].tz_localize("UTC") - pd.Timedelta(minutes=1)],
        index=pd.MultiIndex.from_product([["NBA"], [days[-1]]], names=["League", "Date"]),
    )
    assert pregame_game_forecasts(single_winner, official).empty
    assert not validated_game_prices(
        single_winner,
        **(kwargs | {"min_legs": 1, "min_dates": 1, "first_start": official.loc["NBA"]}),
    )

    # The base errors stay the same. The larger payout moves each loser to the head of its date.
    high_price = rows.copy()
    high_price.loc[high_price["Result"].eq("Under"), "Game Cost"] = "0.1"
    assert not validated_game_prices(high_price, **kwargs)
    revised = rows.loc[rows["Result"].eq("Under")].assign(**{"Game Option ID": "revised"})
    newer = revised.assign(
        **{"Game Published At": revised["Game Published At"] + pd.Timedelta(minutes=5)}
    )
    assert validated_game_prices(pd.concat([newer, high_price], ignore_index=True), **kwargs)
    missing_book = high_price.copy()
    missing_book.loc[missing_book["Result"].eq("Under"), ["Book Prob", "Fit Prob"]] = np.nan
    assert not validated_game_prices(missing_book, **kwargs)

    early = rows.drop(columns=["Win Prob", "Book Prob"]).assign(**{"Game Window": "1h"})
    early_args = kwargs | {"full_game": False}
    assert validated_game_prices(early, **early_args)
    assert not validated_game_prices(early, **kwargs)
    assert not validated_game_prices(early.assign(**{"Sim Prob": 0.5}), **early_args)
    assert not validated_game_prices(early.drop(columns="Game Fair Prob"), **early_args)
    early_book = early.assign(**{"Book Prob": np.where(early["Result"].eq("Over"), 0.99, 0.05)})
    assert not validated_game_prices(early_book, **early_args)
    sparse_book = early_book.assign(
        **{"Book Prob": early_book["Book Prob"].where(early["Date"].eq(days[-1]))}
    )
    assert validated_game_prices(sparse_book, **(early_args | {"min_legs": 5}))
    early_recent_losses = early.copy()
    early_recent_losses.loc[
        early["Date"].ge(days[-14]) & early["Result"].eq("Under"), "Game Cost"
    ] = "0.1"
    assert not validated_game_prices(early_recent_losses, **early_args)

    loss = rows["Result"].eq("Under")
    ranking = rows.copy()
    probabilities = ["Win Prob", "Sim Prob", "Fit Prob"]
    ranking.loc[loss, "Game Cost"] = "0.2"
    ranking.loc[~loss & ~rows["Game Option ID"].isin(("1", "2")), probabilities] = 0.90
    assert not validated_game_prices(ranking, **kwargs)
    ranking.loc[rows["Game Option ID"].eq("3"), probabilities] = 0.97
    assert validated_game_prices(ranking, **kwargs)

    even_edge = rows.copy()
    even_edge.loc[~loss & ~rows["Game Option ID"].isin(("1", "2")), probabilities] = 0.75
    even_edge.loc[loss, probabilities] = 0.44
    even_edge.loc[loss, "Game Cost"] = "0.44"
    even_edge["Payout"] = 1 / even_edge["Game Cost"].astype(float)
    even_edge["Unit"] = np.where(loss, -1, even_edge["Payout"] - 1)
    assert validated_game_prices(even_edge, **kwargs)
    for field in ("Game Cost", "Game Return"):
        assert not validated_game_prices(even_edge.drop(columns=field), **kwargs)
    even_edge.loc[loss, "Game Cost"] = "0.4399"
    assert not validated_game_prices(even_edge, **kwargs)

    earlier_schedule = pd.Series(
        days[-14:].tz_localize("UTC") - pd.Timedelta(minutes=1),
        index=pd.MultiIndex.from_product([["NFL"], days[-14:]], names=["League", "Date"]),
    )
    for game_rows, slate_starts, qualifies in [
        (rows, None, True),
        (missing_book, None, False),
        (rows, earlier_schedule, False),
    ]:
        losing = game_rows["Result"].eq("Under")
        offers = game_rows.assign(
            League="NFL",
            Platform="Underdog",
            Bet="Over",
            **{
                "Model Version": "v1",
                "Market Level": np.where(losing, "matchup", "game"),
                "Game Window": "full",
                "Book Class": np.where(losing, "C", "A"),
                "Payout Over": game_rows["Game Return"].astype(float)
                / game_rows["Game Cost"].astype(float),
                "Payout Under": 0,
            },
        )
        fit = live_fit.fit(offers, game_as_of=kwargs["as_of"], game_slate_starts=slate_starts)
        assert fit.loc[fit["level"].eq("game_full"), "game_validated"].tolist() == [qualifies]

    recent = rows["Date"].ge(days[-14])
    recent_losses = rows.copy()
    recent_losses.loc[recent & loss, "Game Cost"] = "0.1"
    assert not validated_game_prices(recent_losses, **kwargs)

    pending_top = rows.loc[recent & rows["Game Option ID"].eq("1")].assign(
        Result=None,
        **{
            "Game ID": "pending",
            "Game Option ID": "pending",
            "Game Result": None,
            "Game Cost": "0.82",
        },
    )
    assert validated_game_prices(pd.concat([rows, pending_top], ignore_index=True), **kwargs)
    shuffled = rows.copy()
    shuffled.loc[~loss & ~rows["Game Option ID"].isin(("1", "2")), probabilities] = 0.90
    assert not validated_game_prices(
        pd.concat([shuffled, pending_top], ignore_index=True), **kwargs
    )

    earlier_losses = rows.copy()
    earlier_losses.loc[~recent & loss, "Game Cost"] = "0.1"
    assert not validated_game_prices(earlier_losses, **kwargs)

    recent_even = rows.copy()
    recent_even.loc[recent, "Sim Prob"] = 0.5
    assert not validated_game_prices(recent_even, **kwargs)
    assert not validated_game_prices(rows.loc[~recent], **kwargs)

    expired = high_price.assign(Date=days[0] - pd.Timedelta(days=1))
    assert validated_game_prices(pd.concat([expired, rows], ignore_index=True), **kwargs)

    evening = high_price.copy()
    loser = evening["Result"].eq("Under")
    evening.loc[loser, "Game Published At"] += pd.Timedelta(hours=2)
    evening.loc[loser, "Commence"] += pd.Timedelta(hours=3)
    assert validated_game_prices(evening, **kwargs)

    early_errors = rows.copy()
    early_misses = recent & rows["Result"].eq("Over") & rows["Game Option ID"].ne("1")
    early_errors.loc[early_misses, "Sim Prob"] = 0.25
    assert not validated_game_prices(early_errors, **kwargs)
    late_accurate = rows.loc[recent].copy()
    late_accurate["Game Published At"] += pd.Timedelta(hours=2)
    late_accurate["Commence"] += pd.Timedelta(hours=3)
    late_accurate["Game Option ID"] = "later-" + late_accurate["Game Option ID"]
    assert not validated_game_prices(
        pd.concat([early_errors, late_accurate], ignore_index=True), **kwargs
    )

    stale = high_price.copy()
    stale.loc[loser, "Game Published At"] -= pd.Timedelta(hours=1)
    assert validated_game_prices(stale, **kwargs)
    assert not validated_game_prices(rows.assign(**{"Sim Prob": 0.5}), **kwargs)
    weak_model = rows.copy()
    weak_model.loc[weak_model["Result"].eq("Under"), "Win Prob"] = 0.70
    assert not validated_game_prices(weak_model, **kwargs)

    # The standalone model sees no chance of a half payout on a loss the blend almost voids.
    half_ties = weak_model.assign(
        **{"Game Tie": "half", "Game Model Push Prob": 0.0, "Game Sim Push Prob": 0.0}
    )
    half_ties.loc[half_ties["Result"].eq("Under"), "Push Prob"] = 0.99
    assert not validated_game_prices(half_ties, **kwargs)


def _settled(
    rng,
    n,
    *,
    league="NHL",
    platform="Underdog",
    even=True,
    book_class="A",
    level="player",
    fallback_share=0.0,
    c=0.0,
    a1=0.0,
    w_book=0.0,
    w_model=0.0,
    w_fb=0.0,
    w_sim=None,
    dates=40,
    overround=0.08,
):
    """Settled offers whose Over hits with the chance the given coefficients imply.

    An offer that is not ``even`` books ``overround`` over its two sides. With ``w_sim`` None
    the simulation priced none of them.
    """
    if even:
        payout_over = payout_under = np.full(n, 1.83)
    else:
        payout_over = rng.uniform(1.35, 2.6, n)
        payout_under = 1 / (1 + overround - 1 / payout_over)
    fair = (1 / payout_over) / (1 / payout_over + 1 / payout_under)
    x0 = logit(fair)
    model_over = expit(x0 + rng.normal(0, 0.35, n))
    book_over = expit(x0 + rng.normal(0, 0.15, n)) if book_class == "A" else np.full(n, np.nan)
    sim_over = np.full(n, np.nan) if w_sim is None else expit(x0 + rng.normal(0, 0.35, n))
    fallback = rng.random(n) < fallback_share
    d_model = logit(model_over) - x0
    eta = x0 + c + a1 * x0 + np.where(fallback, w_fb, w_model) * d_model
    if book_class == "A":
        eta = eta + w_book * (logit(book_over) - x0)
    if w_sim is not None:
        eta = eta + w_sim * (logit(sim_over) - x0)
    over_hit = rng.random(n) < expit(eta)
    over = model_over >= 0.5
    return pd.DataFrame(
        {
            "League": league,
            "Platform": platform,
            "Market Level": level,
            "Date": (
                pd.Timestamp("2026-10-09") + pd.to_timedelta(rng.integers(0, dates, n), unit="D")
            ).strftime("%Y-%m-%d"),
            "Payout Over": payout_over,
            "Payout Under": payout_under,
            "Bet": np.where(over, "Over", "Under"),
            "Win Prob": np.where(over, model_over, 1 - model_over),
            "Model Version": np.where(fallback, "book_fallback", "v1"),
            "Book Prob": np.where(over, book_over, 1 - book_over),
            "Sim Prob": np.where(over, sim_over, 1 - sim_over),
            "Book Class": book_class,
            "Result": np.where(over_hit, "Over", "Under"),
        }
    )


def _stratum(table, league="NHL", kind="underdog_even", book_class="A", level="player"):
    row = table[
        (table["league"] == league)
        & (table["kind"] == kind)
        & (table["book_class"] == book_class)
        & (table["level"] == level)
    ]
    assert len(row) == 1
    return row.iloc[0]


def _as_game_totals(rows, rng):
    """Each of ``rows`` as its own full-game total, posted before its game starts."""
    days = pd.to_datetime(rows["Date"])
    return rows.assign(
        **{
            "Game Window": "full",
            "Game ID": rows.index.astype(str),
            "Game Market": "total",
            "Game Outcome": "over",
            "Game Tie": "push",
            "Game Option ID": "posted-" + rows.index.astype(str),
            "Game Fair Prob": rng.uniform(0.35, 0.65, len(rows)),
            "Game Published At": days + pd.Timedelta(hours=2),
            "Commence": days + pd.Timedelta(hours=4),
            "Line": 207.5,
            "Payout Over": 0.0,
            "Payout Under": 0.0,
        }
    )


def _slate_starts(games):
    date_keys = games["Date"].unique()
    return pd.Series(
        pd.to_datetime(date_keys, utc=True) + pd.Timedelta(hours=3),
        index=pd.MultiIndex.from_product([["NBA"], date_keys], names=["League", "Date"]),
    )


def test_game_fit_uses_one_pregame_forecast_per_app_and_window():
    rng = np.random.default_rng(62)
    games = _as_game_totals(_settled(rng, 440, league="NBA", level="game", w_sim=0.5), rng)
    days = pd.to_datetime(games["Date"])
    scheduled = _slate_starts(games)
    baseline = pd.concat(
        [
            games,
            games.assign(**{"Game Window": "1h"}),
            games.assign(Platform="Sleeper"),
            _settled(rng, len(games), league="NBA", w_sim=0.5),
        ],
        ignore_index=True,
    )
    revisions = []
    for option, publication in [("older", 1), ("late-board", 3)]:
        revisions.append(
            games.assign(
                **{
                    "Game Option ID": option + "-" + games["Game ID"],
                    "Game Fair Prob": 0.77,
                    "Game Published At": days + pd.Timedelta(hours=publication),
                    "Payout Over": 1.3,
                }
            )
        )
    revisions[1]["Game ID"] = "late-only-" + revisions[1]["Game ID"]

    expected = live_fit.fit(baseline, game_slate_starts=scheduled)
    assert expected["n_legs"].tolist() == [len(games)] * 4
    assert set(expected["kind"]) == {"underdog_even", "underdog_game", "sleeper_game"}
    assert set(expected["level"]) == {"player", "game_full", "game_1h"}
    with_revisions = pd.concat([*revisions, baseline], ignore_index=True)
    pd.testing.assert_frame_equal(
        live_fit.fit(with_revisions, game_slate_starts=scheduled), expected
    )


def test_a_game_line_at_the_books_number_fits_with_its_markets_alternates():
    rng = np.random.default_rng(63)
    quoted, alternates = (
        _settled(rng, 300, league="NBA", level="game", book_class=book_class, w_sim=0.5)
        for book_class in ("A", "B")
    )
    games = _as_game_totals(pd.concat([quoted, alternates], ignore_index=True), rng)
    players = pd.concat(
        [_settled(rng, 440, league="NBA", book_class=book_class) for book_class in ("A", "B")],
        ignore_index=True,
    )

    table = live_fit.fit(
        pd.concat([games, players], ignore_index=True), game_slate_starts=_slate_starts(games)
    )

    merged = _stratum(table, league="NBA", kind="underdog_game", book_class="B", level="game_full")
    assert merged["n_legs"] == len(games)
    assert np.isfinite(merged["w_book"])
    # A player prop keeps its classes apart.
    assert set(table.loc[table["level"].eq("player"), "book_class"]) == {"A", "B"}
    scored = live_fit.score(games, table)
    assert (
        scored["Fit Prob"]
        .ne(games["Game Fair Prob"].where(games["Bet"].eq("Over"), 1 - games["Game Fair Prob"]))
        .all()
    )


def test_fit_recovers_the_weights_that_made_the_outcomes():
    rng = np.random.default_rng(0)
    offers = _settled(rng, 60_000, even=False, a1=0.25, w_book=0.8, w_model=0.3)

    row = _stratum(live_fit.fit(offers, prior_legs=1), kind="underdog_modified")

    for term, truth in (("a1", 0.25), ("w_book", 0.8), ("w_model", 0.3)):
        assert abs(row[term] - truth) < 4 * row[f"se_{term}"], term
        assert row[f"se_{term}"] < 0.08, term
    assert row["n_legs"] == 60_000
    assert row["n_dates"] == 40
    assert row["first_date"] == "2026-10-09"
    assert row["last_date"] == "2026-11-17"


def test_a_simulation_that_knows_something_earns_its_own_weight():
    rng = np.random.default_rng(50)
    truths = {"a1": 0.25, "w_book": 0.8, "w_model": 0.3, "w_sim": 0.5}
    offers = _settled(rng, 60_000, even=False, **truths)

    loose = _stratum(live_fit.fit(offers, prior_legs=1), kind="underdog_modified")
    held = _stratum(live_fit.fit(offers.iloc[:3_000]), kind="underdog_modified")

    for term, truth in truths.items():
        assert abs(loose[term] - truth) < 4 * loose[f"se_{term}"], term
    assert loose["w_sim"] > 0
    # The prior pulls each pillar's weight toward the app's price, the simulation's like the rest:
    # on fewer legs every one keeps less of what it earned.
    for term in ("w_book", "w_model", "w_sim"):
        assert 0 < held[term] < loose[term], term


def test_a_lean_in_the_outcomes_moves_no_price_its_sources_do_not():
    rng = np.random.default_rng(30)
    # Every Over hits less often than the app, the books and the model say, by one margin.
    offers = _settled(rng, 60_000, c=-0.3, w_book=0.8, w_model=0.3)
    table = live_fit.fit(offers, prior_legs=1)
    agreed = offers.iloc[[0, 1]].assign(
        Bet=["Over", "Under"], **{"Win Prob": 0.5, "Book Prob": 0.5}
    )

    scored = live_fit.score(agreed, table)

    # The fit has no level of its own: where the books and the model agree with the app, the
    # price is the app's, on either side.
    assert "c" not in table.columns
    np.testing.assert_allclose(scored["Fit Prob"], 0.5)


def test_fit_gives_withheld_cells_their_own_model_weight():
    rng = np.random.default_rng(1)
    offers = _settled(rng, 60_000, book_class="C", fallback_share=0.4, w_model=0.6, w_fb=0.15)

    row = _stratum(live_fit.fit(offers, prior_legs=1), book_class="C")

    assert row["w_model"] == pytest.approx(0.6, abs=0.1)
    assert row["w_fb"] == pytest.approx(0.15, abs=0.1)


def test_a_pillar_whose_reads_point_the_wrong_way_gets_no_weight():
    rng = np.random.default_rng(7)
    # The Over hits less often the further the books put it over the app's price.
    offers = _settled(rng, 60_000, w_book=-0.5, w_model=0.3)
    table = live_fit.fit(offers, prior_legs=1)
    books_alone = offers.iloc[[0]].assign(
        Bet="Over",
        **{"Win Prob": 0.5, "Book Prob": 0.62, "Payout Over": 1.83, "Payout Under": 1.83},
    )

    row = _stratum(table)

    # A pillar moves a price toward its own read or not at all: the fit never bets against one.
    assert row["w_book"] == 0
    assert row["se_w_book"] == 0
    assert row["w_model"] == pytest.approx(0.3, abs=0.08)
    np.testing.assert_allclose(live_fit.score(books_alone, table)["Fit Prob"], 0.5)


def test_a_kinds_slope_is_held_to_its_apps_other_strata_not_to_zero():
    rng = np.random.default_rng(11)
    uneven = {"even": False, "w_model": 0.3}
    agree = pd.concat(
        [
            _settled(rng, 40_000, league="NHL", a1=0.25, **uneven),
            _settled(rng, 40_000, league="NBA", a1=0.25, **uneven),
            _settled(rng, 1_500, league="NFL", a1=0.25, **uneven),
        ],
        ignore_index=True,
    )
    differ = pd.concat(
        [
            _settled(rng, 40_000, league="NHL", a1=0.30, **uneven),
            _settled(rng, 40_000, league="NBA", a1=0.0, **uneven),
        ],
        ignore_index=True,
    )

    one_night = _settled(rng, 2_000, league="MLB", a1=0.25, dates=1, **uneven)
    table = live_fit.fit(agree)
    thin = _stratum(table, league="NFL", kind="underdog_modified")
    # A favourite every source prices as the app does: only the slope moves its price.
    favourite = (
        agree[agree["League"].eq("NFL")]
        .iloc[[0]]
        .assign(
            Bet="Over",
            **{"Win Prob": 0.7, "Book Prob": 0.7, "Payout Over": 1.4, "Payout Under": 3.267},
        )
    )
    priced = live_fit.score(favourite, table).iloc[0]
    beside_one_night = _stratum(
        live_fit.fit(pd.concat([agree, one_night], ignore_index=True)),
        league="NFL",
        kind="underdog_modified",
    )
    alone = _stratum(
        live_fit.fit(agree[agree["League"].eq("NFL")]), kind="underdog_modified", league="NFL"
    )
    apart = live_fit.fit(differ)

    # The app prices every league the same way, so a league of few legs reads the slope the
    # app's other strata show; fitted alone it is pulled toward the app's price.
    assert thin["a1"] == pytest.approx(0.25, abs=0.05)
    assert alone["a1"] < 0.15
    # Where the strata agree within their errors the slope is still known no better than their
    # mean is, and the price's lower bound carries that.
    assert priced["Fit Prob"] - priced["Fit Prob Low"] > 0.003
    # One night's legs have no date-to-date error to show: they count for what their own fit
    # says of them, and move the app's slope no further.
    assert beside_one_night["a1"] == pytest.approx(thin["a1"], abs=0.03)
    # Strata that differ beyond their errors each keep their own.
    assert _stratum(apart, league="NHL", kind="underdog_modified")["a1"] == pytest.approx(
        0.30, abs=0.06
    )
    assert _stratum(apart, league="NBA", kind="underdog_modified")["a1"] == pytest.approx(
        0.0, abs=0.06
    )


# The cut the lone-side tests' app takes off an offer it posts both sides of.
_OVERROUND = 0.126


def _beside_a_pair(offers, overround=_OVERROUND):
    """``offers`` and one offer of the first one's app and league posted both ways."""
    payout = 2 / (1 + overround)
    pair = offers.iloc[[0]].assign(**{"Payout Over": payout, "Payout Under": payout})
    return pd.concat([offers, pair], ignore_index=True)


def _lone(rng, n, *, w_model=0.0, a1=0.0, payouts=(1.1, 1.9)):
    """Settled lone Sleeper Overs that hit at the chance their price less ``_OVERROUND`` implies,
    moved by ``a1`` more of its logit."""
    payout = rng.uniform(*payouts, n)
    x0 = logit(1 / payout / (1 + _OVERROUND))
    model_over = expit(x0 + rng.normal(0, 0.35, n))
    over_hit = rng.random(n) < expit(x0 + a1 * x0 + w_model * (logit(model_over) - x0))
    return pd.DataFrame(
        {
            "League": "NHL",
            "Platform": "Sleeper",
            "Market Level": "player",
            "Date": (
                pd.Timestamp("2026-10-09") + pd.to_timedelta(rng.integers(0, 40, n), unit="D")
            ).strftime("%Y-%m-%d"),
            "Payout Over": payout,
            "Payout Under": 0.0,
            "Bet": "Over",
            "Win Prob": model_over,
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
            "Result": np.where(over_hit, "Over", "Under"),
        }
    )


def test_fit_reads_a_lone_side_at_its_price_less_the_apps_overround():
    rng = np.random.default_rng(40)
    offers = _beside_a_pair(_lone(rng, 60_000, w_model=0.5))

    row = _stratum(live_fit.fit(offers, prior_legs=1), kind="sleeper_lone", book_class="C")

    assert row["n_legs"] == 60_000
    assert abs(row["w_model"] - 0.5) < 4 * row["se_w_model"]
    # The legs hit at the price less the app's overround, so no slope is left to find.
    assert abs(row["a1"]) < 4 * row["se_a1"]
    assert row["se_a1"] < 0.05


def test_a_lone_side_priced_under_even_is_fitted_apart_from_one_priced_over():
    rng = np.random.default_rng(42)
    short = _lone(rng, 30_000, w_model=0.5)
    # Long shots that hit less often than their price says, as an app's alternate rungs do.
    long = _lone(rng, 60_000, w_model=0.2, a1=0.3, payouts=(3.0, 9.0))

    table = live_fit.fit(_beside_a_pair(pd.concat([short, long])), prior_legs=1)

    over_even = _stratum(table, kind="sleeper_lone", book_class="C")
    under_even = _stratum(table, kind="sleeper_lone_long", book_class="C")
    assert (over_even["n_legs"], under_even["n_legs"]) == (30_000, 60_000)
    assert abs(over_even["a1"]) < 4 * over_even["se_a1"]
    assert abs(over_even["w_model"] - 0.5) < 4 * over_even["se_w_model"]
    assert abs(under_even["a1"] - 0.3) < 4 * under_even["se_a1"]
    assert abs(under_even["w_model"] - 0.2) < 4 * under_even["se_w_model"]


def _later(offers: pd.DataFrame, days: int) -> pd.DataFrame:
    moved = pd.to_datetime(offers["Date"]) + pd.Timedelta(days=days)
    return offers.assign(Date=moved.dt.strftime("%Y-%m-%d"))


def _improved_two_weeks_in(rng, *, per_day: int) -> tuple[pd.DataFrame, dict]:
    """Class C legs whose model weight steps from 0 to 1 two weeks before the last date."""
    before = _settled(rng, 40 * per_day, book_class="C", w_model=0.0, dates=40)
    after = _later(_settled(rng, 14 * per_day, book_class="C", w_model=1.0, dates=14), 40)
    change = {"league": "NHL", "date": after["Date"].min(), "note": "a better model"}
    return pd.concat([before, after], ignore_index=True), change


@pytest.mark.slow
def test_a_registered_change_earns_the_model_weight_from_its_date():
    offers, change = _improved_two_weeks_in(np.random.default_rng(13), per_day=4_000)

    plain = _stratum(live_fit.fit(offers), book_class="C")
    earned = _stratum(live_fit.fit(offers, changes=[change]), book_class="C")

    # Collapsing the dates into one week removes the extra weight on recent performance.
    flat = _stratum(live_fit.fit(offers.assign(Date=change["date"])), book_class="C")
    assert flat["w_model"] < 0.35
    assert flat["w_model"] < plain["w_model"] < earned["w_model"]
    assert np.isnan(plain["w_model_change"])
    assert np.isnan(plain["se_w_model_change"])
    # Registered, the legs before the date keep the old weight near where it was and the legs
    # from it earn the new one: two weeks in, the weight a leg is priced with shows four fifths
    # of the step.
    assert earned["w_model"] == pytest.approx(0.8, abs=0.08)
    assert earned["w_model_change"] > 0.6
    assert earned["w_model"] - earned["w_model_change"] < 0.15
    assert earned["se_w_model_change"] > 0


def test_a_registered_change_that_turns_the_model_against_itself_leaves_it_no_weight():
    rng = np.random.default_rng(17)
    before = _settled(rng, 40_000, book_class="C", w_model=0.5, dates=40)
    after = _later(_settled(rng, 40_000, book_class="C", w_model=-1.0, dates=14), 40)
    change = {"league": "NHL", "date": after["Date"].min(), "note": "a worse model"}

    row = _stratum(
        live_fit.fit(pd.concat([before, after], ignore_index=True), changes=[change]),
        book_class="C",
    )

    # The weight a leg is priced with is the model's with its change: never below zero.
    assert row["w_model"] == 0
    assert row["se_w_model"] == 0


def test_score_with_no_fit_is_the_apps_fair_price():
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Platform": ["Underdog", "Underdog", "Sleeper"],
            "Market Level": "player",
            "Payout Over": [1.83, 1.50, 2.00],
            "Payout Under": [1.83, 2.40, 1.60],
            "Bet": ["Over", "Under", "Over"],
            "Win Prob": [0.62, 0.55, 0.58],
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
        }
    )

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS))

    fair_over = np.array([0.5, (1 / 1.5) / (1 / 1.5 + 1 / 2.4), (1 / 2.0) / (1 / 2.0 + 1 / 1.6)])
    fair = np.array([fair_over[0], 1 - fair_over[1], fair_over[2]])
    np.testing.assert_allclose(scored["Fit Prob"], fair)
    np.testing.assert_allclose(scored["Fit Prob Low"], fair)
    np.testing.assert_allclose(scored["EV"], fair * np.array([1.83, 2.40, 2.00]))
    assert (scored["EV"] < 1).all()
    assert scored.index.equals(offers.index)


def test_score_prices_the_side_the_model_took():
    rng = np.random.default_rng(6)
    offers = _settled(rng, 30_000, w_book=0.9, w_model=0.2)
    table = live_fit.fit(offers, prior_legs=1)
    row = _stratum(table)
    leg = offers.iloc[[0, 1]].assign(
        Bet=["Over", "Under"], **{"Win Prob": [0.60, 0.60], "Book Prob": [0.56, 0.56]}
    )

    scored = live_fit.score(leg, table)

    eta_over = row["w_book"] * logit(0.56) + row["w_model"] * logit(0.60)
    eta_under = row["w_book"] * logit(0.44) + row["w_model"] * logit(0.40)
    np.testing.assert_allclose(scored["Fit Prob"], [expit(eta_over), expit(-eta_under)])
    np.testing.assert_allclose(scored["EV"], scored["Fit Prob"] * 1.83)
    assert (scored["Fit Prob Low"] < scored["Fit Prob"]).all()
    # The bound is the same distance below the point on the logit scale for either side.
    drop = logit(scored["Fit Prob"]) - logit(scored["Fit Prob Low"])
    assert drop.iat[0] > 0
    cov = np.array(row["cov"]).reshape(2, 2)
    x = np.array([logit(0.56), logit(0.60)])
    assert drop.iat[0] == pytest.approx(live_fit.LOWER_BOUND_Z * np.sqrt(x @ cov @ x))


def _lone_offers(**fields) -> pd.DataFrame:
    """Three offers with one side posted: an Underdog Over, a Sleeper Over and a Sleeper Under."""
    return pd.DataFrame(
        {
            "League": "NHL",
            "Platform": ["Underdog", "Sleeper", "Sleeper"],
            "Market Level": "player",
            "Payout Over": [1.25, 1.40, 0.0],
            "Payout Under": [0.0, 0.0, 1.60],
            "Bet": ["Over", "Over", "Under"],
            "Win Prob": [0.70, 0.66, 0.60],
            "Model Version": "v1",
            "Book Prob": np.nan,
            "Sim Prob": np.nan,
            "Book Class": "C",
        }
        | fields
    )


def test_score_prices_a_lone_side_with_its_own_fit():
    rng = np.random.default_rng(41)
    settled = pd.concat(
        [
            _settled(rng, 2_000, platform="Sleeper", even=False, book_class="C"),
            _lone(rng, 30_000, w_model=0.5),
        ]
    )
    table = live_fit.fit(settled, prior_legs=1)
    row = _stratum(table, kind="sleeper_lone", book_class="C")

    scored = live_fit.score(_beside_a_pair(_lone_offers().iloc[[1]]), table).iloc[0]

    x0 = logit(1 / 1.40 / (1 + _OVERROUND))
    eta = x0 + row["a1"] * x0 + row["w_model"] * (logit(0.66) - x0)
    assert scored["Fit Prob"] == pytest.approx(expit(eta))
    assert scored["EV"] == pytest.approx(expit(eta) * 1.40)
    assert scored["Fit Prob Low"] < scored["Fit Prob"]


def test_a_lone_side_with_no_pair_beside_it_reads_the_cut_the_nightly_fit_measured():
    rng = np.random.default_rng(43)
    table = live_fit.fit(_beside_a_pair(_lone(rng, 1_000)))
    lone = _lone_offers().iloc[[1]]

    alone = live_fit.score(lone, table).iloc[0]
    beside = live_fit.score(_beside_a_pair(lone, overround=0.25), table).iloc[0]

    # The app's cut is its window's in the table and the board's own where a pair shows it.
    assert table["overround"].to_numpy() == pytest.approx(_OVERROUND)
    a1, w_model = _stratum(table, kind="sleeper_lone", book_class="C")[["a1", "w_model"]]
    for scored, overround in ((alone, _OVERROUND), (beside, 0.25)):
        x0 = logit(1 / 1.40 / (1 + overround))
        eta = x0 + a1 * x0 + w_model * (logit(0.66) - x0)
        assert scored["Fit Prob"] == pytest.approx(expit(eta))


def test_score_gives_no_price_to_a_side_that_is_not_posted():
    # The model took the side the app does not post, then an offer with neither side posted.
    offers = _lone_offers(Bet=["Under", "Under", "Over"]).assign(
        **{"Payout Under": [0.0, 0.0, 0.0], "Payout Over": [1.25, 1.40, 0.0]}
    )

    scored = live_fit.score(offers, pd.DataFrame(columns=live_fit.FIT_COLS))

    assert scored[["Fit Prob", "Fit Prob Low", "EV"]].isna().all(axis=None)


def test_score_reads_the_table_as_parquet_stores_it(tmp_path):
    rng = np.random.default_rng(9)
    offers = _settled(rng, 3_000, w_book=0.8, w_model=0.3)
    table = live_fit.fit(offers)
    table.to_parquet(tmp_path / "live_fit.parquet")

    stored = pd.read_parquet(tmp_path / "live_fit.parquet")

    assert _stratum(table)["w_book"] != 0
    pd.testing.assert_frame_equal(live_fit.score(offers, stored), live_fit.score(offers, table))


def test_walk_forward_scores_a_date_from_earlier_dates_only():
    rng = np.random.default_rng(8)
    offers = _settled(rng, 8_000, book_class="C", w_model=0.8, dates=20).sort_values("Date")
    dates = np.sort(offers["Date"].unique())
    flipped = offers.copy()
    last = flipped["Date"] == dates[-1]
    flipped.loc[last, "Result"] = np.where(flipped.loc[last, "Result"] == "Over", "Under", "Over")

    walked = live_fit.walk_forward(offers)
    walked_flipped = live_fit.walk_forward(flipped)

    assert sorted(walked["Date"].unique()) == list(dates[live_fit.MIN_TRAIN_DATES :])
    pd.testing.assert_frame_equal(
        walked[["Fit Prob", "Fit Prob Low", "EV"]],
        walked_flipped[["Fit Prob", "Fit Prob Low", "EV"]],
    )
    # A fit that had read the date it scores would lean every leg toward its own outcome.
    first = walked[walked["Date"] == dates[live_fit.MIN_TRAIN_DATES]]
    alone = live_fit.score(
        first, live_fit.fit(offers[offers["Date"] < dates[live_fit.MIN_TRAIN_DATES]])
    )
    np.testing.assert_allclose(first["Fit Prob"], alone["Fit Prob"])


def _priced(**fields) -> dict:
    """One settled offer the fit priced: an Underdog even pick the model took Over, and won."""
    return {
        "League": "NHL",
        "Platform": "Underdog",
        "Market Level": "player",
        "Date": "2026-11-01",
        "Payout Over": 1.83,
        "Payout Under": 1.83,
        "Bet": "Over",
        "Win Prob": 0.6,
        "Model Version": "v1",
        "Book Prob": np.nan,
        "Sim Prob": np.nan,
        "Book Class": "C",
        "Result": "Over",
        "Fit Prob": 0.56,
        "Fit Prob Low": 0.53,
        "EV": 0.56 * 1.83,
    } | fields


def test_fit_gain_is_the_apps_log_loss_less_the_fits_on_the_overs_outcome():
    modified = {"Payout Over": 1.5, "Payout Under": 2.4}
    fair_over = (1 / 1.5) / (1 / 1.5 + 1 / 2.4)
    offers = pd.DataFrame(
        [
            _priced(),  # the Over hit: the fit said .56, the app one half
            _priced(Bet="Under", Date="2026-11-02"),  # the fit said .56 Under, so .44 Over
            _priced(Result="Under", Date="2026-11-02"),
            _priced(**modified, **{"Fit Prob": 0.65}),
            # An Under that hit at a modified price: the fit said .56, the app its fair Under.
            _priced(League="NBA", Platform="Sleeper", Bet="Under", Result="Under", **modified),
        ]
    )

    table = live_fit.fit_gain(offers, np.random.default_rng(0))

    assert table.columns.tolist() == live_fit.GAIN_COLS
    gain = table.set_index(["league", "kind"])
    even = [np.log(0.56 / 0.5), np.log(0.44 / 0.5), np.log(0.44 / 0.5)]
    modified_gain = np.log(0.65 / fair_over)
    sleeper_gain = np.log(0.56 / (1 - fair_over))
    assert gain.at[("NHL", "underdog_even"), "gain"] == pytest.approx(np.mean(even))
    assert gain.at[("NHL", "underdog_modified"), "gain"] == pytest.approx(modified_gain)
    assert gain.at[("NBA", "sleeper"), "gain"] == pytest.approx(sleeper_gain)
    assert gain.at[("all", "all"), "gain"] == pytest.approx(
        np.mean([*even, modified_gain, sleeper_gain])
    )
    assert gain["n_legs"].to_dict() == {
        ("NBA", "sleeper"): 1,
        ("NHL", "underdog_even"): 3,
        ("NHL", "underdog_modified"): 1,
        ("all", "all"): 5,
    }
    assert gain.at[("NHL", "underdog_even"), "n_dates"] == 2
    assert gain.at[("all", "all"), "n_dates"] == 2


def test_fit_gain_bounds_resample_whole_game_dates():
    rng = np.random.default_rng(11)
    chances = rng.uniform(0.4, 0.6, 60)
    one_date = pd.DataFrame([_priced(**{"Fit Prob": chance}) for chance in chances])
    spread = one_date.assign(Date=[f"2026-11-{1 + leg % 20:02d}" for leg in range(60)])

    alone = live_fit.fit_gain(one_date, np.random.default_rng(0)).iloc[-1]
    across = live_fit.fit_gain(spread, np.random.default_rng(0)).iloc[-1]

    # One date is one cluster, so every resample is the sample; legs drawn one by one would vary.
    assert alone["gain_lo"] == alone["gain_hi"] == pytest.approx(alone["gain"])
    assert across["gain"] == pytest.approx(alone["gain"])
    assert across["gain_lo"] < across["gain"] < across["gain_hi"]


def test_ev_bands_set_what_the_fit_said_beside_what_the_models_side_paid():
    under_at_2_4 = {"Bet": "Under", "Payout Over": 1.5, "Payout Under": 2.4}
    offers = pd.DataFrame(
        [
            _priced(EV=0.85),
            _priced(EV=0.90, Result="Under"),  # a band holds its lower edge
            _priced(EV=0.92, Result="Under", **under_at_2_4),  # the Under hit, at its own payout
            _priced(EV=0.97),
            _priced(EV=1.00),
            _priced(EV=1.30, Result="Under"),
            _priced(EV=np.nan),  # the fit gave it no price
        ]
    )

    table = live_fit.ev_bands(offers, np.random.default_rng(0))

    assert table.columns.tolist() == live_fit.BAND_COLS
    assert table["band"].tolist() == [
        "[0.0, 0.9)",
        "[0.9, 0.94)",
        "[0.94, 0.97)",
        "[0.97, 1.0)",
        "[1.0, inf)",
    ]
    assert table["n_legs"].tolist() == [1, 2, 0, 1, 2]
    np.testing.assert_allclose(table["says"], [0.85, 0.91, np.nan, 0.97, 1.15])
    np.testing.assert_allclose(table["paid"], [1.83, 1.2, np.nan, 1.83, 0.915])
    assert table.loc[2, ["paid_lo", "paid_hi"]].isna().all()


def test_picks_give_each_platforms_slate_its_own_places():
    # One league's game date. Underdog posts three teams, so its lowest EV still holds a place;
    # Sleeper posts one, so its second-highest does not.
    offers = pd.DataFrame(
        {
            "League": "NHL",
            "Date": "2026-11-20",
            "Platform": ["Underdog"] * 3 + ["Sleeper"] * 2,
            "Team": ["BOS", "NYR", "TOR", "BOS", "BOS"],
            "Player": list("ABCDE"),
            "Payout Over": 1.83,
            "Payout Under": 1.83,
            "EV": [0.90, 0.91, 0.92, 0.95, 0.94],
        }
    )

    assert live_fit.picks(offers).tolist() == [True, True, True, True, False]


def test_two_active_weeks_are_weighted_per_league_across_a_season_break():
    offers = pd.DataFrame(
        {
            "League": ["NFL", "NFL", "NFL", "NFL", "NBA", "NBA"],
            "Date": [
                "2026-01-04",
                "2026-01-12",
                "2026-01-18",
                "2026-09-09",
                "2026-10-21",
                "2026-11-18",
            ],
        }
    )
    np.testing.assert_equal(live_fit.activity_weights(offers), [1, 2, 2, 2, 2, 2])


def test_an_early_prediction_cannot_earn_credit_for_a_later_model_change():
    offers, change = _improved_two_weeks_in(np.random.default_rng(42), per_day=20)
    offers["Scored At"] = pd.Timestamp(change["date"]) - pd.Timedelta(days=1)
    table = live_fit.fit(offers, changes=[change])
    assert np.isnan(_stratum(table, book_class="C")["w_model_change"])
