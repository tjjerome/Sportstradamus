"""Offer scoring: every platform's scraped offers scored, stamped and repriced off the curves.

:func:`process_offers` archives every league/market pair in one platform's scraped offer dict,
scores each league's player markets one game date at a time
(:func:`~sportstradamus.model.serve.score_league`) and hands its other levels to
:func:`score_team_offers`, then stamps the scored offers with the books' price and the fit's EV
(:func:`stamp_records`). :func:`score_platforms` runs it for each platform, then reprices every
platform's stamped offers off their player-markets' curves (``blend.ev_stamp.price_curves``),
before ``find_correlation`` builds a platform's entries from them. A platform or the curves that
fail cost the run only their own part; the caller fails the job at its end.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import line_profiler
import pandas as pd
from tqdm import tqdm

from sportstradamus.blend.ev_stamp import price_curves, stamp_records
from sportstradamus.helpers import LazyArchive
from sportstradamus.model.serve import archive_markets, score_league
from sportstradamus.spiderLogger import logger
from sportstradamus.stats.base import Stats

# LazyArchive defers DuckDB lock acquisition until the first attribute
# access. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()


def score_team_offers(league: str, markets: dict[str, list[dict]], platform: str) -> list[dict]:
    """The seam the team-market pricer fills: price one league's team, matchup and game lines.

    ``markets`` is ``{market: [offer, ...]}`` of the offers whose ``Market Level`` is not
    ``player``. Their lines reach the archive here, as a player's do in ``score_league``. No
    pricer exists yet, so no record comes back. A pricer returns records in the shape of
    ``offer_records.SCORED_RECORD_COLS``, boosts scaled as ``finalize_records`` leaves them,
    and ``process_offers`` stamps them with the player's. It lives in this pipeline module and
    not under ``model/`` because the pricer may draw on any pillar.
    """
    archive_markets(markets, platform)
    waiting = sum(map(len, markets.values()))
    logger.info(f"{league}: {waiting} team-level offers wait for their pricer")
    return []


def _split_by_level(markets: dict[str, list[dict]]) -> tuple[dict, dict]:
    """One league's ``{market: [offer, ...]}`` as ``(player, other)``, split by offer level."""
    player, other = {}, {}
    for market, offers in markets.items():
        for offer in offers:
            side = player if offer["Market Level"] == "player" else other
            side.setdefault(market, []).append(offer)
    return player, other


@line_profiler.profile
def process_offers(offer_dict, book, stats, *, scored_at: pd.Timestamp) -> list[dict]:
    """Score all offers from one platform and stamp them; return the stamped records.

    A league's offers split by ``Market Level``: the player's go to ``score_league``, which
    archives their lines and scores them with the models; the rest go first to
    :func:`score_team_offers`, so their lines reach the archive before the player scoring can
    raise. The scored records are stamped with the books' price and the fit's EV
    (:func:`stamp_records`), each offer priced alone until ``blend.ev_stamp.price_curves``
    reprices it off its player-market's curve.

    Args:
        offer_dict: ``{league: {market: [offer, ...]}}`` from the scraper.
        book: DFS platform name (e.g. ``"Underdog"``).
        stats: ``{league: Stats}`` dict for currently active leagues.
        scored_at: The run's stamp, which a sportsbook quote's age is measured from.

    Returns:
        The platform's scored records, ``offer_records.SCORED_RECORD_COLS`` then
        ``EV_STAMP_COLS``; empty when no offer was scored.
    """
    new_offers = []
    logger.info(f"Processing {book} offers")
    if len(offer_dict) > 0:
        total = sum(sum(len(i) for i in v.values()) for v in offer_dict.values())
        with tqdm(total=total, desc=f"Matching {book} Offers", unit="offer") as pbar:
            for league, markets in offer_dict.items():
                player, other = _split_by_level(markets)
                if other:
                    new_offers.extend(score_team_offers(league, other, book))
                    pbar.update(sum(map(len, other.values())))
                if player:
                    new_offers.extend(score_league(league, player, stats, book, pbar))

    if new_offers:
        stamp_records(new_offers, book, scored_at, archive, stats)

    logger.info(f"{len(new_offers)} offers processed")
    return new_offers


def score_platforms(
    loaders: Mapping[str, Callable[[], dict[str, dict[str, list[dict]]]]],
    stats: Mapping[str, Stats],
    *,
    scored_at: pd.Timestamp,
) -> tuple[dict[str, list[dict]], list[str]]:
    """Scrape and score each platform's offers, then reprice them all off their curves.

    Each platform's offers go through :func:`process_offers`; then ``price_curves`` draws each
    player-market's curve over every line the platforms that scored post of it. A failure is
    logged and the rest goes on: a platform whose scrape or scoring raises is left out, and a
    curve that fails leaves every offer the price its own stamp gave it, with no Projection.
    The caller publishes what survived and fails the job at its end.

    Args:
        loaders: Each platform's scrape, by platform name, returning
            ``{league: {market: [offer, ...]}}``.
        stats: The run's loaded ``Stats`` by league.
        scored_at: The run's stamp, which every platform is scored and the curves drawn under.

    Returns:
        ``(records, failed)``: the records of each platform that scored, by platform, and the
        names of what failed, in order: a platform's name or ``"fit curves"``.
    """
    records, failed = {}, []
    for platform, load in loaders.items():
        try:
            records[platform] = process_offers(load(), platform, stats, scored_at=scored_at)
        except Exception:
            logger.exception(f"Failed to get {platform}")
            failed.append(platform)
    try:
        price_curves(records, scored_at)
    except Exception:
        # price_curves raises before it changes a record, so each offer still holds its stamp.
        logger.exception(
            "Fit curves failed: the offers keep their own prices and get no Projection"
        )
        failed.append("fit curves")
    return records, failed
