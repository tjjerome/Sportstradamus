"""Offer scoring: the outer loop over one platform's scraped offers.

:func:`process_offers` archives every league/market pair in the scraped offer dict, scores
each league's player markets one game date at a time
(:func:`~sportstradamus.model.serve.score_league`) and hands its other levels to
:func:`score_team_offers`, stamps the scored offers with the books' price and the fit's EV
(:func:`stamp_records`), and finally passes them through :func:`find_correlation` to annotate
correlations and build parlays.
"""

from __future__ import annotations

import line_profiler
import pandas as pd
from tqdm import tqdm

from sportstradamus.blend.ev_stamp import stamp_records
from sportstradamus.helpers import LazyArchive
from sportstradamus.model.serve import archive_markets, score_league
from sportstradamus.prediction.correlation import find_correlation
from sportstradamus.spiderLogger import logger

# LazyArchive defers DuckDB lock acquisition until the first attribute
# access. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()


def score_team_offers(league: str, markets: dict[str, list[dict]], platform: str) -> list[dict]:
    """The seam the team-market pricer fills: price one league's team, matchup and game lines.

    ``markets`` is ``{market: [offer, ...]}`` of the offers whose ``Market Level`` is not
    ``player``. Their lines reach the archive here, as a player's do in ``score_league``. No
    pricer exists yet, so no record comes back. A pricer returns records in the shape of
    ``offer_records.SCORED_RECORD_COLS``, boosts scaled as ``finalize_records`` leaves them,
    and ``process_offers`` stamps and correlates them with the player's. It lives in this
    pipeline module and not under ``model/`` because the pricer may draw on any pillar.
    """
    archive_markets(markets, platform)
    waiting = sum(map(len, markets.values()))
    logger.info(f"{league}: {waiting} team-level offers wait for their pricer")
    return []


def _split_by_level(markets: dict[str, list[dict]]) -> tuple[dict, dict]:
    """One league's ``{market: [offer, ...]}`` as ``(player, other)``, split by each offer's level."""
    player, other = {}, {}
    for market, offers in markets.items():
        for offer in offers:
            side = player if offer["Market Level"] == "player" else other
            side.setdefault(market, []).append(offer)
    return player, other


@line_profiler.profile
def process_offers(
    offer_dict,
    book,
    stats,
    *,
    scored_at: pd.Timestamp,
    contest_variant="pooled",
    corr_sink=None,
    story_sink=None,
):
    """Score all offers from one platform and return annotated DataFrames.

    Iterates every league/market pair in ``offer_dict``, adds DFS lines to
    the archive, builds feature matrices via ``Stats.get_stats``, scores
    each matrix with :func:`model_prob`, stamps each scored record with the
    books' price and the fit's EV (:func:`stamp_records`), then calls
    :func:`find_correlation` to annotate correlations and enumerate parlays.
    A league's offers split by ``Market Level``: the player's go to ``score_league``, the
    rest to :func:`score_team_offers`, which runs first so the archive holds every line
    before the player scoring can raise.

    Args:
        offer_dict: ``{league: {market: [offer, ...]}}`` from the scraper.
        book: DFS platform name (e.g. ``"Underdog"``).
        stats: ``{league: Stats}`` dict for currently active leagues.
        scored_at: The run's stamp, which a sportsbook quote's age is measured from.
        contest_variant: Underdog contest variant; passed to find_correlation.
        corr_sink: Optional list the per-game correlation slices accumulate into;
            forwarded to find_correlation. See its docstring.
        story_sink: Optional list the per-game scoring bundles accumulate into;
            forwarded to find_correlation for the story-menu generator.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(offer_df, parlay_df)``.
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
        stamp_records(new_offers, book, scored_at, archive)

    offer_df, parlays = find_correlation(
        new_offers,
        stats,
        book,
        contest_variant=contest_variant,
        corr_sink=corr_sink,
        story_sink=story_sink,
    )

    logger.info(str(len(offer_df)) + " offers processed")
    return offer_df, parlays
