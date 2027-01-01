"""The EV stamp on the scored records: the books' price, the fit's EV and picks, and the curves.

``stamp_records`` lays ``book_stamp`` (what the books said at each offer's own line, as this
run saw the archive), ``simulation`` (the game simulation's chance of each offer's side, and its
mean) and ``live_fit`` (the win chance fitted on settled posted picks) onto one platform's
records, then flags each slate's picks by that EV. Once every platform is stamped,
``price_curves`` draws each player-market's one fit distribution over every line both apps post
of it (``fit_curve``): the model's, the books' and the simulation's distributions pooled by the
shares of the weight they earned in the fit, and tilted to its offers' fitted chances. Each
offer's price is then read off its curve, a two-sided offer named at the side that price
values higher, and the picks drawn again; the curve's median, ``Fit Median``, is the board's
Projection. The records carry all of it to the board snapshot
and to history (docs/handoffs/profit-engine.md 5.1, 5.3).
"""

from collections.abc import Mapping
from itertools import chain

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sportstradamus import simulation
from sportstradamus.blend import fit_curve, game_lines, live_fit
from sportstradamus.consensus import book_stamp
from sportstradamus.helpers.distributions import leg_kelly
from sportstradamus.helpers.io import LIVE_FIT_PATH, read_parquet_safe
from sportstradamus.model.model_prob import normalize_market
from sportstradamus.stats.base import Stats

# What a scoring run stamps on each record: ``book_stamp.stamp``'s columns,
# ``simulation.stamp``'s, the offer's own fitted chance, ``live_fit.score``'s (read off the
# offer's curve once ``price_curves`` draws it), ``fit_curve.COLS``, then the pick flag.
# ``history_schema.DECISION_COLS`` spells the same columns out; importing them from here would
# be a cycle, as ``live_fit`` imports ``history_schema``.
EV_STAMP_COLS: list[str] = [
    *book_stamp.COLS,
    *simulation.COLS,
    "Offer Fit Prob",
    *live_fit.SCORE_COLS,
    *fit_curve.COLS,
    "Pick",
]


# Each source's chance of the side a record's ``Bet`` names.
_SIDE_CHANCES = ["Win Prob", "Standalone Prob", "Market Prob", "Book Prob", "Book Mean", "Sim Prob"]


def _offers(records: list[dict], platform: str) -> pd.DataFrame:
    """One platform's records as the fit reads them, with ``Stat``, the archive's market name.

    The archive files a ladder, and the simulation a leg, under the league's own market key,
    not the platform's label.
    """
    offers = pd.DataFrame(records).rename(
        columns={"Boost_Over": "Payout Over", "Boost_Under": "Payout Under"}
    )
    stat = [
        normalize_market(league, label, platform)
        for league, label in zip(offers["League"], offers["Market"], strict=True)
    ]
    return offers.assign(Platform=platform, Stat=stat)


def _name_higher_ev(offers: pd.DataFrame) -> pd.DataFrame:
    """Turn each two-sided player offer to its other side where that side's EV is the higher.

    ``finalize_records`` names the model's side where an app sells both. The fit's chance of
    the other side is the complement, at that side's own payout, so the row names whichever
    the fit values higher (docs/handoffs/profit-engine.md 5.1). ``offers`` is changed in
    place: a turned row's side, payout, every source's chance of it, the model's EVs and
    Kelly, and the fit's price and bound.

    Returns:
        The turned rows' new values of those columns, on their index.
    """
    other_payout = offers["Payout Under"].where(offers["Bet"].eq("Over"), offers["Payout Over"])
    prob, ev = offers["Fit Prob"].astype(float), offers["EV"].astype(float)
    other_ev = (1 - prob) * other_payout
    # Where nothing moves the price off the app's the two sides are worth the same, one over
    # the offer's overround: rounding alone turns no row.
    turn = offers["Market Level"].eq("player") & other_ev.gt(ev) & ~np.isclose(other_ev, ev)
    if not turn.any():
        return pd.DataFrame()
    rows, payout = offers.loc[turn], other_payout[turn]
    # A record built without a value holds None, which a frame of records types as object.
    chances = 1 - rows[[*_SIDE_CHANCES, "Offer Fit Prob", "Fit Prob"]].astype(float)
    model_ev = chances["Win Prob"] * payout
    # The bound stays as far under the price in log odds: the fit's error is the offer's.
    low = expit(logit(rows["Fit Prob Low"].astype(float)) - 2 * logit(prob[turn]))
    sides = chances.assign(
        Bet=np.where(rows["Bet"].eq("Over"), "Under", "Over"),
        Boost=payout,
        EV=chances["Fit Prob"] * payout,
        **{
            "Fit Prob Low": low,
            "Model EV": model_ev,
            "Market EV": chances["Market Prob"] * payout,
            "Kelly": leg_kelly(model_ev, payout),
        },
    )
    offers.loc[turn, sides.columns] = sides
    return sides


def stamp_records(
    records: list[dict],
    platform: str,
    scored_at: pd.Timestamp,
    archive,
    stats: Mapping[str, Stats],
) -> None:
    """Add ``EV_STAMP_COLS`` to each of one platform's scored records, in place.

    The book columns are ``book_stamp.stamp``'s: the sportsbooks' weighted consensus at the
    record's own line, for the side its ``Bet`` names. ``Sim Prob`` and ``Sim Mean`` are
    ``simulation.stamp``'s: the simulation's chance of that side at the same line and its mean
    of the market, NaN in a league it does not simulate. ``Fit Prob``, ``Fit Prob Low`` and
    ``EV`` are ``live_fit.score``'s, read off the nightly fit table: before the first table
    exists every offer prices at the app's own fair price, and a record whose side the app does
    not post gets NaN. ``Offer Fit Prob`` keeps that price of the offer alone once
    ``price_curves`` moves the three to its player-market's curve. ``Model Share``,
    ``Book Share`` and ``Sim Share`` are ``fit_curve.shares``', off the same table: each
    pillar's part of the weight the fit earned where it priced the offer, NaN on a team,
    matchup or game line, which has no distribution to pool. ``Fit Mean`` and ``Fit Median``
    stay NaN until ``price_curves`` draws the curve. ``Pick`` is ``live_fit.picks``' flag: the
    players with the highest ``EV`` on each league's game date, per pick kind, as many as the
    slate has places.

    Args:
        records: The platform's scored records (``offer_records.SCORED_RECORD_COLS``), at
            least one.
        platform: The platform that posted them; its ``stat_map`` names their markets.
        scored_at: The run's stamp, which a quote's age is measured from.
        archive: A loaded ``Archive``.
        stats: The run's loaded ``Stats`` by league, which the simulation builds its games
            from.
    """
    offers = _offers(records, platform)
    games = offers.reindex(columns=["Game Window"])["Game Window"].notna()
    model_columns = []
    if games.any():
        model = game_lines.model_prices(offers.loc[games], stats, scored_at)
        model_columns = list(model)
        offers["Model Version"] = offers["Model Version"].astype(object)
        for column in model:
            offers.loc[games, column] = model[column]
    named = offers.assign(Market=offers["Stat"])
    simulated = offers.join(book_stamp.stamp(named, archive, scored_at)).join(
        simulation.stamp(named, scored_at, stats, archive)
    )
    table = read_parquet_safe(LIVE_FIT_PATH)
    priced = simulated.join(live_fit.score(simulated, table))
    players = priced.loc[priced["Market Level"].eq("player")]
    stamped = priced.join(fit_curve.shares(players, table)).assign(
        **{"Offer Fit Prob": priced["Fit Prob"], "Fit Mean": np.nan, "Fit Median": np.nan},
        Pick=live_fit.picks(priced),
    )
    fields = [*EV_STAMP_COLS, *model_columns]
    for record, stamp in zip(records, stamped[fields].to_dict("records"), strict=True):
        record.update(stamp)


def price_curves(
    records_by_platform: Mapping[str, list[dict]],
    scored_at: pd.Timestamp,
    *,
    stats: Mapping[str, Stats] | None = None,
) -> None:
    """Reprice every platform's player offers off their player-market's one curve, in place.

    Run once every platform's records are stamped (``stamp_records``), so a player-market's
    curve is drawn over every line either app posts of it (``fit_curve.stamp``). Where it
    draws one, an offer's ``Fit Prob`` is the curve's chance of its side, a push voided; its
    ``Fit Prob Low`` keeps its distance below it in log odds, and its ``EV`` its payout. Every
    row of the player-market takes the curve's ``Fit Mean`` and ``Fit Median``. Where no
    curve fits, only ``Offer Fit Prob`` keeps the preliminary price. A posted side that
    steers no curve (``fit_curve.steers``) keeps its preliminary price whole. A two-sided
    player offer is then named at the side the new price values higher
    (``_name_higher_ev``), and ``Pick`` is drawn again off the new ``EV``. A scoring
    exception leaves the records unchanged.

    Args:
        records_by_platform: Each platform's stamped records, by the platform that posted
            them.
        scored_at: The run's stamp, under which the simulation kept its legs.
    """
    if not any(records_by_platform.values()):
        game_lines.reprice(pd.DataFrame(), pd.DataFrame(), scored_at, stats=stats)
        return
    offers = pd.concat(
        [
            _offers(records, platform)
            for platform, records in records_by_platform.items()
            if records
        ],
        ignore_index=True,
    )
    players = offers.loc[offers["Market Level"].eq("player")]
    curves = fit_curve.stamp(players, simulation.legs(scored_at))
    # A posted side that steers no curve keeps its own offer's price.
    read = curves.loc[fit_curve.steers(players) | players["Offer Fit Prob"].isna(), "Curve Prob"]
    alone = offers.loc[read.index]
    offers.loc[read.index, "Fit Prob Low"] = expit(
        logit(alone["Fit Prob Low"]) + logit(read) - logit(alone["Fit Prob"])
    )
    offers.loc[read.index, "EV"] = read * alone["EV"] / alone["Fit Prob"]
    offers.loc[read.index, "Fit Prob"] = read
    offers.loc[read.index, "Push Prob"] = curves["Push Prob"]
    offers.loc[curves.index, ["Fit Mean", "Fit Median"]] = curves[["Fit Mean", "Fit Median"]]
    games = offers.reindex(columns=["Game Window"])["Game Window"].notna()
    fields = [*live_fit.SCORE_COLS, "Fit Mean", "Fit Median", "Push Prob", "Pick"]
    game_prices = game_lines.reprice(
        offers[games], read_parquet_safe(LIVE_FIT_PATH), scored_at, stats=stats
    )
    if games.any():
        offers["Game Validated"] = False
        offers.loc[games, game_prices.columns] = game_prices
    sides = _name_higher_ev(offers).to_dict("index")
    offers["Pick"] = live_fit.picks(offers)
    if games.any():
        offers.loc[games & ~(offers["Game Validated"] & offers["EV"].gt(1)), "Pick"] = False
    records = chain.from_iterable(records_by_platform.values())
    for index, (record, stamp) in enumerate(
        zip(records, offers[fields].to_dict("records"), strict=True)
    ):
        record.update(stamp | sides.get(index, {}))
        if games.iat[index]:
            record.update(
                {
                    game_lines.SIM_PUSH_COL: game_prices.at[index, game_lines.SIM_PUSH_COL],
                    "Game Validated": bool(game_prices.at[index, "Game Validated"]),
                }
            )
