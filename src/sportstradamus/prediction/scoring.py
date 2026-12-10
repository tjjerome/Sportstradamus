"""Offer scoring: a platform's scraped offers scored and stamped.

:func:`process_offers` archives every league/market pair in one platform's scraped offer dict,
scores each league's player markets one game date at a time
(:func:`~sportstradamus.model.serve.score_league`) and hands its other levels to
:func:`score_team_offers`, then stamps the scored offers with the books' price and the fit's EV
(:func:`stamp_records`). :func:`score_platform` scrapes one platform and runs it, as one stage of
``prophecize``; the run then reprices every platform's stamped offers off their player-markets'
curves (``blend.ev_stamp.price_curves``) before ``find_correlation`` builds a platform's entries
from them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import line_profiler
import pandas as pd
from tqdm import tqdm

from sportstradamus.blend.ev_stamp import stamp_records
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


def score_platform(
    scrape: Callable[[], dict[str, dict[str, list[dict]]]],
    platform: str,
    stats: Mapping[str, Stats],
    *,
    scored_at: pd.Timestamp,
) -> list[dict]:
    """Scrape ``platform`` and score what it posts (:func:`process_offers`).

    ``scrape`` is called here, inside the platform's stage of the run, so a feed that raises
    or stalls costs its platform as a scoring raise does. Underdog's ``scrape`` waits on the
    fetch ``prophecize`` starts beside its first stages, and raises that fetch's error here.
    """
    return process_offers(scrape(), platform, stats, scored_at=scored_at)
