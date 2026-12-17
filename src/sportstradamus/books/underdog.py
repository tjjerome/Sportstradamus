"""Underdog Fantasy scraper: player props, team and game markets, alternate lines.

Endpoints, payloads and caching are documented in ``docs/underdog_api.md``; the
request plan per run is its §2. Every request here is public: nothing carries
the ten-minute auth token.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path

from tqdm import tqdm

from sportstradamus.books.game_quotes import merge_game_quotes
from sportstradamus.books.underdog_game import alternate_game_contracts, game_contracts
from sportstradamus.collectors.underdog_capture import (
    GameAlternateSnapshot,
    by_id,
    write_entry_capture,
    write_poll_capture,
)
from sportstradamus.helpers import (
    UNDERDOG_EVEN_PICK_MULTIPLIER,
    Scrape,
    get_mlb_pitchers,
    nhl_goalies,
    remove_accents,
    requests,
    stat_map,
    team_code,
)
from sportstradamus.helpers.io import GAME_QUOTES_PATH
from sportstradamus.helpers.scraping import CAPTURE_TIMEOUT_S
from sportstradamus.spiderLogger import logger

_UD_BASE = "https://api.underdogfantasy.com"
# The legacy bulk feed: every player prop across all sports in one request. A
# retired version answers 426 upgrade_required, which Scrape.get logs only at
# DEBUG, so get_ud warns whenever the feed comes back empty.
UD_LINES_URL = f"{_UD_BASE}/v1/over_under_lines"
UD_LOBBY_URL = f"{_UD_BASE}/v1/lobbies/content"
UD_ALT_LINES_URL = f"{_UD_BASE}/v3/over_unders/{{over_under_id}}/alternate_projections"
# Lobby requests 400 without the state config; the product experience id is what
# makes prediction-market lines visible (docs/underdog_api.md §5).
_UD_QUERY = (
    "product=fantasy"
    "&product_experience_id=b34dfd93-d0e8-4da3-8bf4-45c15c548dec"
    "&state_config_id=16fa6ed3-ea21-4654-bcee-fb32d2f31357"
)
# A pill has no pagination (page=2 repeats page 1), so this cap must cover the largest pill
# (750 lines) or its counts truncate without an error (docs/underdog_api.md §6.2).
UD_PILL_LIMIT = 1000
UD_PILL_URL = (
    f"{UD_LOBBY_URL}/lines?sport_id={{sport}}&filter_type=PickemStat&filter_id={{stat_id}}"
    f"&limit={UD_PILL_LIMIT}&{_UD_QUERY}"
)
UD_LINEUP_STATUSES_URL = "https://stats.underdogfantasy.com/v1/lineup_statuses"

# The pill pass runs before get_ud hands back the board, so a slow lobby must cost the board
# seconds, not the run (prophecize is flocked: a run held past the hour makes the next one
# skip); a pill missed now is read again on the next run.
UD_PILL_BUDGET_S = 90
# A refusing lobby answers every pill without lines: this many in a row end the pass.
UD_PILL_EMPTY_STREAK = 5

# Leagues with a Stats model: team markets and alternate lines are fetched only
# where prophecize can price them.
UD_MODELED_LEAGUES = ("NFL", "MLB", "NBA", "WNBA", "NHL")

# Lobby line categories (docs/underdog_api.md §7.6). The feed already carries
# player_prop, so one lobby read per league asks for the other four: moneyline /
# spread / total, period lines, team totals and props, yes/no game props. No pill
# id or token is involved, so every modeled league gets the same coverage.
UD_TEAM_CATEGORIES = ("core", "partial_core", "team_prop", "misc")

# Alternate lines come one market per request with no batch form. Three workers
# on one keep-alive session read ~17 markets/s: ~2,000 markets per two-minute
# budget, nearest kickoffs first, the rest left to a later hourly run. Four
# workers ran at 36/s and the origin started answering ``projections: []`` after
# ~1,850 requests in a minute (2026-09-11); the empty-streak stop below catches
# that.
UD_ALT_LINES_BUDGET_S = 120
UD_ALT_LINES_WORKERS = 3
UD_ALT_LINES_TIMEOUT_S = 10
# Markets answering without rungs in a row before the pass stops: a game about to
# lock answers empty one market at a time, a rate limit answers empty for all.
UD_ALT_LINES_EMPTY_STREAK = 25

# Feed lines it takes for "no even pick" to mean a price change, not a thin slate.
# Production's leanest board since 2026-08-01 still had 4.9 % of its lines even.
UD_EVEN_PICK_MIN_LINES = 300

# Moneylines and yes/no markets carry no stat_value; "over 0.5 occurrences" keeps
# them on the two-sided offer shape (add_dfs skips a 0 line).
_BINARY_LINE = 0.5
# Option choices by payout slot: over is higher / yes / the home side of a
# moneyline or spread, under the other side.
_CHOICE_SLOT = {"higher": 0, "yes": 0, "home": 0, "lower": 1, "no": 1, "away": 1}
# What a line is about, by its appearance's type: a player's stat, a team's, or the whole
# game's. A match line whose options are the two sides (moneyline, spread, their period
# versions) is a pick between the teams, a "matchup", not a game stat.
_APPEARANCE_LEVEL = {"Player": "player", "Team": "team", "Match": "game"}
_SIDE_CHOICES = frozenset({"home", "away"})
# A line is priced only when each of its options is one of these, once. Mass-option
# markets (race to X, winning margin, halftime/fulltime, first team to score) repeat
# yes / no once per outcome inside one line and have no two-sided reading.
_LINE_CHOICES = frozenset(_CHOICE_SLOT) | {"draw"}

_scraper: Scrape | None = None


def _get_scraper() -> Scrape:
    """Return the shared Scrape singleton, creating it on first call."""
    global _scraper
    if _scraper is None:
        _scraper = Scrape()
    return _scraper


def _ud_date(scheduled_at: str) -> str:
    """Underdog UTC timestamp → date string shifted to UTC-5."""
    return (datetime.strptime(scheduled_at, "%Y-%m-%dT%H:%M:%SZ") - timedelta(hours=5)).strftime(
        "%Y-%m-%d"
    )


def _ud_league(sport_id: str) -> str:
    """Strip Underdog's "COMBOS" suffix from a sport_id to get the league code."""
    return sport_id.replace("COMBOS", "")


def _ud_sides(title: str) -> tuple[str, str] | None:
    """``(home, away)`` from a game title: ``AWAY @ HOME``, or ``HOME vs AWAY`` for soccer and solo games."""
    if " @ " in title:
        away, home = title.split(" @ ", 1)
        return home, away
    if " vs " in title:
        home, away = title.split(" vs ", 1)
        return home, away
    return None


def _ud_matches(games: dict, solo_games: dict, team_abbr: dict) -> dict:
    """Map ``str(match_id)`` → home / away / league / date / commence for team and solo games."""
    matches = {}
    for match_id, game in games.items():
        league = _ud_league(game["sport_id"])
        matches[match_id] = {
            "Home": team_code(league, team_abbr.get(game["home_team_id"], "")),
            "Away": team_code(league, team_abbr.get(game["away_team_id"], "")),
            "League": league,
            "Date": _ud_date(game["scheduled_at"]),
            "Commence": game["scheduled_at"],
        }
    for match_id, game in solo_games.items():
        sides = _ud_sides(game["title"])
        if sides is None:
            continue
        matches[match_id] = {
            "Home": sides[0],
            "Away": sides[1],
            "League": _ud_league(game["sport_id"]),
            "Date": _ud_date(game["scheduled_at"]),
            "Commence": game["scheduled_at"],
        }
    return matches


def _team_abbrs(payload: dict) -> dict:
    """``{team_id: abbr}`` from a lobby payload's ``teams`` dict; the feed carries none."""
    return {team_id: team["abbr"] for team_id, team in by_id(payload.get("teams", [])).items()}


def _ud_entities(payload: dict, team_abbr: dict | None = None) -> tuple[dict, dict, dict, dict]:
    """Index players, appearances, matches and team abbreviations from either container style.

    The feed sends lists and no ``teams``; the lobby sends id-keyed dicts. Team
    abbreviations come from the payload's ``teams``, then from ``team_abbr`` (the
    modeled leagues' lobby dicts, read before the feed is parsed), and last from
    each game's ``abbreviated_title``. The title is the weak source: ``AWAY @ HOME``
    holds for US sports, but ``vs`` titles put the home side first in soccer and
    the away side first in esports, so it only serves leagues without a model.
    """
    players = by_id(payload.get("players", []))
    games = by_id(payload.get("games", []))
    appearances = by_id(payload.get("appearances", []))
    team_abbr = {**(team_abbr or {}), **_team_abbrs(payload)}
    for game in games.values():
        sides = _ud_sides(game.get("abbreviated_title") or game["title"])
        if sides is not None:
            team_abbr.setdefault(game["home_team_id"], sides[0])
            team_abbr.setdefault(game["away_team_id"], sides[1])
    matches = _ud_matches(games, by_id(payload.get("solo_games", [])), team_abbr)
    return players, appearances, matches, team_abbr


def _ud_fantasy_market(player: str, league: str, market: str) -> str:
    """Split Underdog 'Fantasy Points' into position-specific MLB/NHL markets."""
    if "Fantasy" in market and league == "MLB":
        pitchers = list(get_mlb_pitchers().values())
        return "Pitcher Fantasy Points" if player in pitchers else "Hitter Fantasy Points"
    if "Fantasy" in market and league == "NHL":
        return "Goalie Fantasy Points" if player in list(nhl_goalies) else "Skater Fantasy Points"
    return market


def _ud_boosts(options: list[dict]) -> list[float]:
    """``[over, under]`` payout multipliers; a missing or suspended side stays 0.

    A three-way period moneyline (``away`` / ``draw`` / ``home``) is priced from
    the home side only: its ``away`` option is not the complement of ``home``.
    """
    boosts = [0.0, 0.0]
    for option in options:
        slot = _CHOICE_SLOT.get(option["choice"])
        if slot is not None and option.get("status", "active") == "active":
            boosts[slot] = float(option["payout_multiplier"])
    if any(option["choice"] == "draw" for option in options):
        boosts[1] = 0.0
    return boosts


def _ud_subject(
    appearance: dict, game: dict, players: dict, team_abbr: dict
) -> tuple[str, str, str] | None:
    """``(entity, league, team)`` a line is keyed on: the player, the team, or a match's home side.

    ``None`` for combo players ("A + B"), which the pipeline cannot score.
    """
    if appearance["type"] == "Player":
        player = players[appearance["player_id"]]
        name = str(player["first_name"] or "") + " " + str(player["last_name"] or "")
        if "+" in name:
            return None
        league = player["sport_id"].replace("COMBOS", "").replace("COMBO", "")
        team = team_code(league, team_abbr.get(appearance["team_id"], ""))
        return remove_accents(name), league, team
    if appearance["type"] == "Match":
        return game["Home"], game["League"], game["Home"]
    team = team_code(game["League"], team_abbr.get(appearance["team_id"], ""))
    return team, game["League"], team


def _ud_offer(
    line: dict, players: dict, appearances: dict, matches: dict, team_abbr: dict
) -> list[dict]:
    """Parse one over/under line into an offer, or ``None`` for lines the pipeline cannot use.

    Player lines keep the legacy shape. Team-appearance lines (team totals, team
    TDs) are keyed on the team and match-appearance lines (moneyline, spread, game
    total, period lines) on the home team, whose handicap ``stat_value`` carries.
    Their market is the appearance type plus the API ``stat`` slug (``team runs``,
    ``match moneyline``): the display name "Moneyline" is the sportsbook team market
    in the archive (``archive._TEAM_ONLY_MARKETS``) and the bare slug (``runs``,
    ``points``) is a player market's internal name, and the archive enumerates a
    market's entities as players when it builds training data.

    ``Market Level`` is stamped here, where the appearance type and the options are in
    hand: the label's prefix is no stand-in, since the board renames the market later and
    drops the prefix. A line of an appearance type outside ``_APPEARANCE_LEVEL`` is one the
    pipeline cannot use, so a new type the API adds drops its lines, not the platform's run.
    """
    stat = line["over_under"]["appearance_stat"]
    appearance = appearances[stat["appearance_id"]]
    level = _APPEARANCE_LEVEL.get(appearance["type"])
    game = matches.get(str(appearance["match_id"]))
    if level is None or game is None:
        return []
    contracts = game_contracts(line, game, appearance, stat["stat"])
    if contracts is not None:
        return contracts
    subject = _ud_subject(appearance, game, players, team_abbr)
    if subject is None:
        return []
    entity, league, team = subject
    if appearance["type"] == "Player":
        market = _ud_fantasy_market(entity, league, stat["display_stat"])
    else:
        market = f"{appearance['type'].lower()} {stat['stat']}"
    if _SIDE_CHOICES.intersection(option["choice"] for option in line["options"]):
        level = {"game": "matchup"}.get(level, level)
    opponent = game["Away"] if game["Home"] == team else game["Home"]
    boosts = _ud_boosts(line["options"])
    offer = {
        "Player": entity,
        "League": league,
        "Team": team,
        "Opponent": opponent,
        "Date": game["Date"],
        "Commence": game["Commence"],
        "Market": market,
        "Market Level": level,
        "Line": _BINARY_LINE if line["stat_value"] is None else float(line["stat_value"]),
        "Boost_Over": boosts[0],
        "Boost_Under": boosts[1],
    }
    if level == "player":
        offer["Platform Game ID"] = str(appearance["match_id"])
    return [offer]


def _ud_offers(payload: dict, team_abbr: dict | None = None) -> list[tuple[dict, dict]]:
    """``(offer, line)`` pairs for every active pre-game line in one feed or lobby payload."""
    players, appearances, matches, team_abbr = _ud_entities(payload, team_abbr)
    lines = payload["over_under_lines"]
    priced = []
    for line in lines.values() if isinstance(lines, dict) else lines:
        choices = [option["choice"] for option in line["options"]]
        if (
            line["status"] != "active"
            or line["live_event"]
            or len(set(choices)) < len(choices)
            or not set(choices) <= _LINE_CHOICES
        ):
            continue
        priced.extend(
            (offer, line) for offer in _ud_offer(line, players, appearances, matches, team_abbr)
        )
    return priced


def _ud_team_offers(
    scraper: Scrape, sports: set[str], observed_at: dict[str, datetime] | None = None
) -> tuple[list[tuple[dict, dict]], dict, dict[str, dict]]:
    """Team and game markets per modeled sport, their lobbies' team abbreviations, and the lobbies.

    One ``match_grouped_lines`` request per sport carrying every category in
    ``UD_TEAM_CATEGORIES``; the combined answer is the union of the single ones. The raw
    payloads come back for the per-poll capture.
    """
    categories = "&".join(f"market_categories%5B%5D={category}" for category in UD_TEAM_CATEGORIES)
    urls = {
        sport: f"{UD_LOBBY_URL}/match_grouped_lines?sport_id={sport}&include_live=true&{categories}&{_UD_QUERY}"
        for sport in sorted(sports & set(UD_MODELED_LEAGUES))
    }
    priced, team_abbr, lobbies = [], {}, {}
    for sport, url in tqdm(urls.items(), desc="Getting Underdog team markets", unit="request"):
        payload = scraper.get(url)
        if payload:
            if observed_at is not None:
                observed_at[f"lobby:{sport}"] = datetime.now(UTC).replace(tzinfo=None)
            lobbies[sport] = payload
            team_abbr.update(_team_abbrs(payload))
            priced.extend(_ud_offers(payload))
    return priced, team_abbr, lobbies


def _ud_rungs(
    offer: dict,
    over_under_id: str,
    deadline: float,
    stop: threading.Event,
    session: requests.Session,
    capture_games: bool,
) -> tuple[list[dict], GameAlternateSnapshot | None] | None:
    """One market's alternate lines as offers; ``None`` once the pass has been stopped.

    A request error or a non-200 answer costs that market its rungs, not the run:
    the main lines are already in hand.
    """
    if stop.is_set() or time.monotonic() > deadline:
        return None
    try:
        response = session.get(
            UD_ALT_LINES_URL.format(over_under_id=over_under_id), timeout=UD_ALT_LINES_TIMEOUT_S
        )
    except requests.RequestException as exc:
        logger.debug(f"Alternate lines {over_under_id}: {exc}")
        return [], None
    if response.status_code != HTTPStatus.OK:
        logger.debug(f"Alternate lines {over_under_id}: {response.status_code}")
        return [], None
    projections = [
        projection for projection in response.json()["projections"] if not projection["is_main"]
    ]
    snapshot = None
    if capture_games and projections:
        snapshot = GameAlternateSnapshot(
            over_under_id, datetime.now(UTC).replace(tzinfo=None), projections
        )
    rungs = []
    for projection in projections:
        if "Game Market" in offer:
            rungs.extend(alternate_game_contracts(offer, projection))
            continue
        over, under = _ud_boosts(projection["options"])
        rungs.append(
            {
                **offer,
                "Line": float(projection["stat_value"]),
                "Boost_Over": over,
                "Boost_Under": under,
            }
        )
    return rungs, snapshot


def _ud_alt_lines(
    candidates: list[tuple[dict, str]], game_alternates: list[GameAlternateSnapshot] | None = None
) -> list[dict]:
    """Alternate-line offers for ``(offer, over_under_id)`` pairs, games about to lock and deep ladders first.

    One session shared by the workers keeps their connections alive: a fresh
    connection per request also meant a DNS lookup per request, which fell over
    under the burst.
    """
    deadline = time.monotonic() + UD_ALT_LINES_BUDGET_S
    stop = threading.Event()
    order = sorted(candidates, key=lambda item: (item[0]["Commence"], -item[0]["Line"]))
    rungs, fetched, empty, streak = [], 0, 0, 0
    with requests.Session() as session, ThreadPoolExecutor(UD_ALT_LINES_WORKERS) as pool:
        results = pool.map(
            lambda item: _ud_rungs(
                *item,
                deadline,
                stop,
                session,
                game_alternates is not None and item[0].get("Game Market") in {"spread", "total"},
            ),
            order,
        )
        for result in tqdm(
            results, total=len(order), desc="Getting Underdog alternate lines", unit="market"
        ):
            if result is None:
                continue
            offers, snapshot = result
            fetched += 1
            rungs.extend(offers)
            if game_alternates is not None and snapshot is not None:
                game_alternates.append(snapshot)
            streak = 0 if offers else streak + 1
            empty += not offers
            if streak == UD_ALT_LINES_EMPTY_STREAK:
                stop.set()
                logger.warning(
                    f"{streak} alternate-line markets in a row answered without rungs; "
                    "stopping the pass (rate limit?)"
                )
    logger.info(
        f"{fetched} alternate-line markets fetched ({empty} without rungs), "
        f"{len(order) - fetched} not fetched"
    )
    return rungs


def _ud_capture_read(session: requests.Session, url: str) -> dict:
    """One capture read: a single attempt under ``CAPTURE_TIMEOUT_S``, ``{}`` when it fails."""
    try:
        response = session.get(url, timeout=CAPTURE_TIMEOUT_S)
        if response.status_code == HTTPStatus.OK:
            return response.json()
        logger.debug(f"Underdog capture read {url}: {response.status_code}")
    except requests.RequestException as exc:
        logger.debug(f"Underdog capture read {url}: {exc}")
    return {}


def _ud_pills(session: requests.Session, feed: dict) -> dict[tuple[str, str], dict]:
    """Each PickemStat pill the feed's modeled-league lines point at, by ``(sport, pickem_stat_id)``.

    A pill's ``lines[]`` carry the per-line ``entry_count`` the feed lacks (docs/underdog_api.md
    §6.4); ``{}`` for a pill that answered nothing. The pass stops at ``UD_PILL_BUDGET_S`` or
    after ``UD_PILL_EMPTY_STREAK`` pills in a row without lines, leaving the rest unread.
    """
    appearances = by_id(feed.get("appearances", []))
    games = by_id(feed.get("games", []))
    pills = set()
    for line in feed["over_under_lines"]:
        stat = line["over_under"]["appearance_stat"]
        appearance = appearances.get(stat["appearance_id"], {})
        game = games.get(str(appearance.get("match_id")), {})
        sport = _ud_league(game.get("sport_id", ""))
        if sport in UD_MODELED_LEAGUES and stat.get("pickem_stat_id"):
            pills.add((sport, stat["pickem_stat_id"]))
    deadline = time.monotonic() + UD_PILL_BUDGET_S
    answers: dict[tuple[str, str], dict] = {}
    streak = 0
    for sport, stat_id in tqdm(sorted(pills), desc="Getting Underdog pills", unit="pill"):
        if streak == UD_PILL_EMPTY_STREAK or time.monotonic() > deadline:
            cause = (
                f"{streak} in a row without lines"
                if streak == UD_PILL_EMPTY_STREAK
                else f"its {UD_PILL_BUDGET_S} s budget spent"
            )
            logger.warning(
                f"Underdog pill pass stopped after {len(answers)} of {len(pills)} pills ({cause})"
            )
            break
        answer = _ud_capture_read(session, UD_PILL_URL.format(sport=sport, stat_id=stat_id))
        answers[sport, stat_id] = answer
        streak = 0 if answer.get("lines") else streak + 1
    return answers


def get_ud(
    capture_dir: Path | None = None, scored_at: datetime | None = None
) -> dict[str, dict[str, list[dict]]]:
    """Retrieve Underdog offers: player props, team and game markets, alternate lines.

    Args:
        capture_dir: Write this poll's capture there (``collectors.underdog_capture``): the
            line states, then each pill's per-line entry counts and the lineup-status decode,
            read once the board is built. ``None`` captures nothing and makes none of those reads.
        scored_at: The run's ``Scored At``, naive UTC: every capture row carries it and its
            files are named by it. Line rows also retain the time their response was read.
            Set with ``capture_dir``.

    Returns:
        dict: ``{league: {market: [offer, ...]}}`` where each offer carries
            ``Player``, ``League``, ``Team``, ``Opponent``, ``Date``, ``Commence``
            (full tip-off ISO timestamp, for the dashboard's "locks in"
            countdown), ``Market``, ``Market Level`` (``player``, ``team``,
            ``matchup`` or ``game``), ``Line``, ``Boost_Over`` and ``Boost_Under``.
            Team and game markets are keyed on the team (the home team for
            match-level lines) under ``"team <slug>"`` / ``"match <slug>"``;
            alternate lines are extra offers on the same market with their own
            ``Line``. ``{}`` when the feed answers nothing.

    Raises:
        RuntimeError: The feed holds ``UD_EVEN_PICK_MIN_LINES`` lines or more and none has
            a side priced at ``UNDERDOG_EVEN_PICK_MULTIPLIER``: its prices may have moved
            to the decimal price the app shows (docs/underdog_api.md §7.4).

    Requests per run: the feed, one lobby read per modeled league with games in
    it (all of its team and game categories), then one alternate-line read per
    modeled, mapped player prop until the budget runs out. A capture run then
    reads each pill the feed's modeled-league lines point at, under its own
    budget, and the decode.
    """
    # style: allow-complexity — one pass budgets fetches and publishes the board and captures.
    scraper = _get_scraper()
    logger.info("Getting Underdog Lines")
    feed = scraper.get(UD_LINES_URL)
    if not feed:
        logger.warning(
            "Underdog feed returned nothing; check for a retired endpoint (docs/underdog_api.md §2)"
        )
        return {}
    observed_at = (
        {"feed": datetime.now(UTC).replace(tzinfo=None)} if capture_dir is not None else None
    )
    sports = {_ud_league(game["sport_id"]) for game in feed["games"]}
    team_offers, team_abbr, lobbies = _ud_team_offers(scraper, sports, observed_at)
    feed_offers = _ud_offers(feed, team_abbr)
    if len(feed_offers) >= UD_EVEN_PICK_MIN_LINES and not any(
        UNDERDOG_EVEN_PICK_MULTIPLIER in (offer["Boost_Over"], offer["Boost_Under"])
        for offer, _ in feed_offers
    ):
        raise RuntimeError(
            f"Underdog's feed holds {len(feed_offers)} lines and none is priced at "
            f"{UNDERDOG_EVEN_PICK_MULTIPLIER}. The feed may have moved to the decimal price "
            "Underdog's app shows; every Underdog pick would then be priced about 1.87 times "
            "too high. See docs/underdog_api.md §7.4."
        )
    priced = feed_offers + team_offers
    candidates = {
        line["over_under_id"]: offer
        for offer, line in priced
        if line["over_under"]["has_alternates"]
        and offer["League"] in UD_MODELED_LEAGUES
        and (
            offer["Market"] in stat_map["Underdog"]
            or offer.get("Game Market") in {"spread", "total"}
        )
    }
    offers: dict = {}
    game_alternates: list[GameAlternateSnapshot] = []
    rungs = _ud_alt_lines(
        [(offer, key) for key, offer in candidates.items()],
        game_alternates if capture_dir is not None else None,
    )
    seen = set()
    for offer in [offer for offer, _ in priced] + rungs:
        selection = offer.get("Game Option ID")
        if selection and selection in seen:
            continue
        offers.setdefault(offer["League"], {}).setdefault(offer["Market"], []).append(offer)
        if selection:
            seen.add(selection)
    logger.info(
        f"{sum(len(rows) for markets in offers.values() for rows in markets.values())} Underdog offers found"
    )
    if capture_dir is not None:
        # Diagnostics: nothing that goes wrong in the capture may cost the board its offers.
        # Last, so its pill reads can neither delay the board's requests nor get them blocked;
        # the line states need no request and land before those reads can fail.
        try:
            write_poll_capture(
                feed,
                lobbies,
                capture_dir,
                scored_at,
                observed_at=observed_at,
                game_alternates=game_alternates,
            )
            with requests.Session() as session:
                pills = _ud_pills(session, feed)
                statuses = _ud_capture_read(session, UD_LINEUP_STATUSES_URL)
            write_entry_capture(pills, statuses, capture_dir, scored_at)
        except Exception:
            logger.exception("Underdog poll capture failed")
    return merge_game_quotes(offers, "Underdog", GAME_QUOTES_PATH, scored_at)
