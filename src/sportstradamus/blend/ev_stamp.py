"""The EV stamp on a platform's scored records: the books' price, the fit's EV, picks and curve.

``stamp_records`` lays ``book_stamp`` (what the books said at each offer's own line, as this
run saw the archive), ``simulation`` (the game simulation's chance of each offer's side, and its
mean) and ``live_fit`` (the win chance fitted on settled posted picks) onto the records, then
flags each slate's picks by that EV. Last it draws each player offer's fit distribution
(``fit_curve``): the model's, the books' and the simulation's distributions pooled by the
shares of the weight they earned in the fit, and tilted to its win chance. Its mean,
``Fit Mean``, is the board's Projection. The records carry all of it to the board snapshot and
to history (docs/handoffs/profit-engine.md 5.1, 5.3).
"""

from collections.abc import Mapping

import pandas as pd

from sportstradamus import simulation
from sportstradamus.blend import fit_curve, live_fit
from sportstradamus.consensus import book_stamp
from sportstradamus.helpers.io import LIVE_FIT_PATH, read_parquet_safe
from sportstradamus.model.model_prob import normalize_market
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats

# What a scoring run stamps on each record: ``book_stamp.stamp``'s columns,
# ``simulation.stamp``'s, ``live_fit.score``'s, ``fit_curve.stamp``'s, then the pick flag.
# ``history_schema.DECISION_COLS`` spells the same columns out; importing them from here would
# be a cycle, as ``live_fit`` imports ``history_schema``.
EV_STAMP_COLS: list[str] = [
    *book_stamp.COLS,
    *simulation.COLS,
    *live_fit.SCORE_COLS,
    *fit_curve.COLS,
    "Pick",
]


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
    of the market, NaN in a league it does not simulate. The next three are
    ``live_fit.score``'s, read off the nightly fit table: before the first table exists every
    offer prices at the app's own fair price, and a record whose side the app does not post
    gets NaN. ``Model Share``, ``Book Share``, ``Sim Share`` and ``Fit Mean`` are
    ``fit_curve.stamp``'s, off the same table: each pillar's share of the offer's fit
    distribution, its part of the weight the fit earned where it priced the offer, and that
    distribution's mean once tilted to ``Fit Prob``, the board's Projection. A team, matchup
    or game line has no distribution to pool and gets NaN; ``Fit Mean`` is NaN too where
    ``fit_curve.curve`` draws none. A failure to draw is logged and leaves all four NaN, the
    prices and picks as they were. ``Pick`` is ``live_fit.picks``' flag: the players with the
    highest ``EV`` on each league's game date, per pick kind, as many as the slate has places.

    Args:
        records: The platform's scored records (``offer_records.SCORED_RECORD_COLS``), at
            least one.
        platform: The platform that posted them; its ``stat_map`` names their markets.
        scored_at: The run's stamp, which a quote's age is measured from.
        archive: A loaded ``Archive``.
        stats: The run's loaded ``Stats`` by league, which the simulation builds its games
            from.
    """
    offers = pd.DataFrame(records)
    # The archive files a ladder under the league's own market key, not the platform's label.
    archive_names = [
        normalize_market(league, label, platform)
        for league, label in zip(offers["League"], offers["Market"], strict=True)
    ]
    named = offers.assign(Market=archive_names)
    books = book_stamp.stamp(named, archive, scored_at)
    posted = (
        offers.join(books)
        .rename(columns={"Boost_Over": "Payout Over", "Boost_Under": "Payout Under"})
        .assign(Platform=platform)
    )
    simulated = posted.join(simulation.stamp(named, scored_at, stats, archive))
    table = read_parquet_safe(LIVE_FIT_PATH)
    priced = simulated.join(live_fit.score(simulated, table))
    picked = priced.assign(Pick=live_fit.picks(priced))
    # Only a player's line has distributions to pool: no model prices a team, matchup or game
    # line yet, and the simulation keeps legs of a player's markets alone.
    players = priced.assign(Stat=named["Market"]).loc[priced["Market Level"].eq("player")]
    try:
        curves = fit_curve.stamp(players, table, simulation.legs(scored_at))
    except Exception:
        # The curve draws only the board's Projection: like the simulation's own failures, its
        # failure costs the board none of the prices and picks above.
        logger.exception(f"[{platform}] fit curve failed: Fit Mean and the shares go out blank")
        curves = pd.DataFrame(columns=fit_curve.COLS, dtype=float)
    stamps = picked.join(curves)[EV_STAMP_COLS].to_dict("records")
    for record, stamp in zip(records, stamps, strict=True):
        record.update(stamp)
