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
from decimal import Decimal
from functools import partial
from itertools import chain

import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.blend.ev_stamp import stamp_records
from sportstradamus.collectors import capture
from sportstradamus.game_lines import EARLY_WINDOWS
from sportstradamus.helpers import LazyArchive, team_code
from sportstradamus.helpers.io import SLEEPER_CAPTURE_DIR
from sportstradamus.helpers.plain_log import logger
from sportstradamus.model.offer_records import SCORED_RECORD_COLS
from sportstradamus.model.serve import archive_markets, score_league
from sportstradamus.simulation import LEAGUES as SIMULATION_LEAGUES
from sportstradamus.stats.base import Stats
from sportstradamus.stats.game_scores import lineup_games, match_game

# LazyArchive defers DuckDB lock acquisition until the first attribute
# access. See LazyArchive docstring in helpers/archive.py.
archive = LazyArchive()


def score_team_offers(
    league: str, markets: dict[str, list[dict]], platform: str, *, stat_data: Stats | None = None
) -> list[dict]:
    """Build one scored record per supported posted selection before pillar stamping."""
    unpublished = {
        key: [line for line in rows if "Game Market" not in line] for key, rows in markets.items()
    }
    archive_markets({key: rows for key, rows in unpublished.items() if rows}, platform)
    if stat_data is None:
        return []
    windows = {"full"} | (EARLY_WINDOWS[league] if league in SIMULATION_LEAGUES else set())
    schedule = lineup_games(stat_data)
    defaults = dict.fromkeys(SCORED_RECORD_COLS, np.nan)
    return [
        defaults | _game_record(offer, league, schedule)
        for offer in chain.from_iterable(markets.values())
        if offer.get("Game Window") in windows
    ]


def _game_record(offer, league, schedule):
    home, away = (team_code(league, offer[key]) for key in ("Team", "Opponent"))
    day, commence = str(offer["Date"])[:10], offer.get("Commence") or ""
    listed = schedule.get((day, home, away), [])
    official = match_game(listed, commence)
    game_id = official[0] if official else f"{day}/{away}@{home}"
    if len(listed) > 1 and official is None:
        game_id += f"/{offer['Platform Game ID']}"
    if official and not commence:
        commence = official[1]
    cost, proceeds = _app_price(offer)
    priced = pd.notna(cost)
    payout = float(Decimal(str(proceeds)) / Decimal(str(cost))) if priced else 0.0
    return offer | {
        "Game ID": game_id,
        "Date": day,
        "Commence": commence,
        "Team": home,
        "Opponent": away,
        "Player": home,
        "Home": True,
        "Bet": "Over",
        "Boost": payout,
        "Boost_Over": payout,
        "Boost_Under": 0.0,
        "Game Cost": str(cost) if priced else None,
        "Game Return": str(proceeds) if priced else None,
    }


def _app_price(offer: dict) -> tuple:
    """The cost and return the app posts on a dollar.

    Sleeper posts its ask plus its fee for a dollar of settlement; Underdog displays a payout
    with its fee inside.
    """
    if pd.notna(offer.get("Game Public Cost")):
        return offer["Game Public Cost"], "1"
    if pd.notna(offer.get("Game Display Payout")):
        return "1", offer["Game Display Payout"]
    return None, None


def _attach_player_games(players: list[dict], lines: list[dict]) -> None:
    games = {}
    for line in lines:
        teams = frozenset((line["Team"], line["Opponent"]))
        grouped = games.setdefault((line["Date"], teams), {})
        grouped[line["Game ID"]] = line["Commence"]
    for player in players:
        teams = frozenset((player["Team"], player["Opponent"]))
        listed = games.get((str(player["Date"])[:10], teams), {})
        game = match_game(list(listed.items()), player.get("Commence") or "")
        if game:
            player["Game ID"] = game[0]


def _split_by_level(markets: dict[str, list[dict]]) -> tuple[dict, dict]:
    """One league's ``{market: [offer, ...]}`` as ``(player, other)``, split by offer level."""
    player, other = {}, {}
    for market, offers in markets.items():
        for offer in offers:
            side = player if offer["Market Level"] == "player" else other
            side.setdefault(market, []).append(offer)
    return player, other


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
    if not offer_dict:
        return new_offers
    total = sum(sum(len(i) for i in v.values()) for v in offer_dict.values())
    with tqdm(total=total, desc=f"Matching {book} Offers", unit="offer") as pbar:
        for league, markets in offer_dict.items():
            player, other = _split_by_level(markets)
            lines = []
            if other:
                context = {"stat_data": stats[league]} if league in stats else {}
                lines = score_team_offers(league, other, book, **context)
                new_offers.extend(lines)
                pbar.update(sum(map(len, other.values())))
            if player:
                scored = score_league(league, player, stats, book, pbar)
                if any("Game ID" in line for line in lines):
                    _attach_player_games(scored, lines)
                new_offers.extend(scored)

    if new_offers:
        stamp_records(new_offers, book, scored_at, archive, stats)

    logger.info(f"{len(new_offers)} offers processed")
    return new_offers


def _sleeper_board(markets, scored_at, observed_at):
    board = pd.DataFrame.from_records(chain.from_iterable(markets.values()))
    board["Platform"] = "Sleeper"
    board["Scored At"] = scored_at
    board["Observed At"] = observed_at
    return board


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
    offers = scrape()
    if platform == "Sleeper":
        # The run can start before kickoff and finish fetching the board after it.
        observed_at = pd.Timestamp.now("UTC").tz_localize(None)
        for league, markets in offers.items():
            capture.capture_league(
                league,
                platform,
                partial(_sleeper_board, markets, scored_at, observed_at),
                SLEEPER_CAPTURE_DIR,
                scored_at,
            )
    return process_offers(offers, platform, stats, scored_at=scored_at)
