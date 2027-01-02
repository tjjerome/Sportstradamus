"""Sleeper player props and verified Team Picks."""

from datetime import UTC, datetime
from decimal import Decimal
from http import HTTPStatus
from operator import itemgetter
from time import monotonic
from urllib.parse import urlencode

import requests
from tqdm import tqdm

from sportstradamus.books.game_quotes import game_offer
from sportstradamus.game_lines import EARLY_WINDOWS
from sportstradamus.helpers import ABBR_MAP, remove_accents
from sportstradamus.helpers.plain_log import logger
from sportstradamus.helpers.text import team_code

SLEEPER_AVAILABLE_URL = "https://api.sleeper.app/lines/available"
SLEEPER_ALT_URL = "https://api.sleeper.app/lines/available_alt"
SLEEPER_GAMES_URL = "https://api.sleeper.app/scores/lines_game_picker"
SLEEPER_EVENTS_URL = "https://api.sleeper.app/predictions/events"
SLEEPER_PLAYERS_URL = "https://api.sleeper.app/players/{league}?exclude_injury=false"

# Games feed origin took 4 to 113 s on a CDN miss in 11 probes; the shared 60 s cut 3 of them.
SLEEPER_TIMEOUT_S = 120
# Tries per GET: a prompt retry often lands on the CDN entry the slow try warmed.
SLEEPER_ATTEMPTS = 3
# Schedule timestamps are Unix milliseconds.
_MILLISECONDS_PER_SECOND = 1000
# The public scoreboard's event request batches up to ten IDs.
_EVENT_BATCH = 10
# Reserve at most a minute of the hourly job for the additional public market batches.
_EVENT_BUDGET_S = 60
# The event feed prices one hundred cents of winning settlement.
_CONTRACT_CENTS = Decimal(100)
# The disclosed standard fee covers the venue and broker per executed contract.
_STANDARD_FEE = Decimal("0.02")
_FULL_GAME_SERIES = {"moneyline": "GAME", "spread": "SPREAD", "total": "TOTAL"}


def _sleeper_games_map(game_payload: list[dict]) -> dict:
    """Map ``{league: {game_id: {teams, date}}}`` from the Sleeper games feed.

    Team metadata arrives either as a bare abbreviation or as a nested
    ``{"team": abbr}`` dict; both forms are flattened to the abbreviation.
    """
    games = {}
    for game in game_payload:
        games.setdefault(game["sport"], {})
        metadata = game.get("metadata", {})
        home_team = metadata.get("home_team")
        if isinstance(home_team, dict):
            home_team = home_team.get("team")
        away_team = metadata.get("away_team")
        if isinstance(away_team, dict):
            away_team = away_team.get("team")
        info = {
            "teams": [ABBR_MAP.get(home_team, home_team), ABBR_MAP.get(away_team, away_team)],
            "date": game.get("date"),
        }
        if start := game.get("start_time"):
            info["Commence"] = datetime.fromtimestamp(
                start / _MILLISECONDS_PER_SECOND, UTC
            ).isoformat()
        games[game["sport"]][game["game_id"]] = info
    return games


def _sleeper_prop_offers(prop: dict, players: dict, league: str, games: dict) -> list[dict]:
    """Parse one Sleeper prop into per-line offers.

    Returns ``[]`` when the player is unknown or the game lacks two teams. A
    line carrying a single outcome is padded with an empty option so the
    over boost always lands in slot 0 and the under boost in slot 1. A team
    subject is no entry of ``players``, so every offer here is a player's.
    """
    player = players.get(prop["subject_id"])
    if player is None:
        return []

    player_name = remove_accents(" ".join([player["first_name"], player["last_name"]]))
    # The game's two codes are already through ABBR_MAP: against the raw code a home team
    # whose code is remapped (WSH to WAS) matches neither and becomes its own opponent.
    player_team = ABBR_MAP.get(player["team"], player["team"])
    game = games.get(league, {}).get(prop["game_id"], {})
    teams = game.get("teams")
    if not teams or len(teams) != 2:
        return []

    game_date = game.get("date")
    opp = next(team for team in teams if team != player_team) if player_team else None

    all_outcomes = sorted(prop["options"], key=itemgetter("outcome", "outcome_value"))
    lines = {x["outcome_value"] for x in all_outcomes}
    offers = []
    for line in lines:
        outcomes = [x for x in all_outcomes if x["outcome_value"] == line]
        if len(outcomes) < 2:
            outcomes = [*outcomes, {}] if outcomes[0]["outcome"] == "over" else [{}, *outcomes]
        offer = {
            "Player": player_name,
            "League": league.upper(),
            "Team": player_team,
            "Opponent": opp,
            "Date": game_date,
            "Market": prop["wager_type"],
            "Market Level": "player",
            "Line": line,
            "Boost_Over": float(outcomes[0].get("payout_multiplier", 0)),
            "Boost_Under": float(outcomes[1].get("payout_multiplier", 0)),
        }
        offer.update(_sleeper_fixture_fields(game, prop["game_id"]))
        offers.append(offer)
    return offers


def _sleeper_fixture_fields(game, game_id):
    if "Commence" not in game:
        return {}
    return {"Commence": game["Commence"], "Platform Game ID": str(game_id)}


def _sleeper_fetch_json(
    url: str, *, deadline: float | None = None, required: bool = False
) -> dict | list | None:
    """GET a Sleeper endpoint; return the parsed JSON body, or ``None`` on a non-200.

    A non-200 is logged with its status: the caller drops what the feed would have held, and
    nothing else says why. From a ``required`` feed, one no board builds without, it raises
    instead. A timeout or dropped connection is tried again, ``SLEEPER_ATTEMPTS`` tries in
    all; the last try's error raises. A deadline bounds all attempts for optional game prices.

    Raises:
        requests.HTTPError: A ``required`` feed answered a non-200.
    """
    for attempt in range(1, SLEEPER_ATTEMPTS + 1):
        timeout = SLEEPER_TIMEOUT_S if deadline is None else deadline - monotonic()
        if timeout <= 0:
            raise requests.Timeout("Team Picks time budget exhausted")
        try:
            response = requests.get(url, timeout=timeout)
            break
        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == SLEEPER_ATTEMPTS:
                raise
            logger.warning(
                f"Sleeper GET {attempt}/{SLEEPER_ATTEMPTS} failed: {url} ({type(error).__name__})"
            )
    if response.status_code != HTTPStatus.OK:
        answered = f"Sleeper GET answered {response.status_code}: {url}"
        if required:
            raise requests.HTTPError(answered, response=response)
        logger.warning(answered)
        return None
    return response.json()


def _team_outcomes(entry, market, league, home, away):
    if market == "total":
        line = float(entry["line"])
        return line, (("yes", "over", "loss"), ("no", "under", "win"))
    subject = team_code(league, entry["subject_id"])
    if subject not in (home, away):
        return 0.0, ()
    yes, no = ("home", "away") if subject == home else ("away", "home")
    if market == "moneyline":
        return 0.0, (("yes", yes, "loss"), ("no", f"not_{yes}", "win"))
    line = float(entry["line"]) * (1 if subject == home else -1)
    return line, (("yes", yes, "loss"), ("no", no, "win"))


def _team_contracts(event, fixture):
    league = event["sport"].upper()
    home, away = (team_code(league, team) for team in fixture["teams"])
    market = event["market_type"]
    series = _FULL_GAME_SERIES.get(market)
    start = datetime.fromtimestamp(event["expected_start_time"] / _MILLISECONDS_PER_SECOND, UTC)
    display = event["display_data"]
    if not all(
        (
            series,
            event["provider_id"].split("-", 1)[0] == f"KX{league}{series}",
            fixture["Commence"] == start.isoformat(),
            start > datetime.now(UTC),
            (home, away)
            == tuple(team_code(league, display[f"{side}_id"]) for side in ("home", "away")),
        )
    ):
        return
    for entry in event["markets"]:
        if entry["status"] != "active":
            continue
        line, choices = _team_outcomes(entry, market, league, home, away)
        if market != "moneyline" and line % 1 != 0.5:
            continue
        updated = entry.get("updated_at")
        for side, outcome, tie in choices:
            ask = Decimal(entry[f"{side}_ask_dec"])
            if not 0 < ask < _CONTRACT_CENTS:
                continue
            bid = Decimal(entry[f"{side}_bid_dec"])
            midpoint = float((ask + bid) / (2 * _CONTRACT_CENTS))
            offer = game_offer(
                {
                    "League": league,
                    "Team": home,
                    "Opponent": away,
                    "Date": fixture["date"],
                    "Commence": fixture["Commence"],
                    "Game Market": market,
                    "Game Window": "full",
                    "Game Outcome": outcome,
                    "Game Tie": tie,
                    "Line": line,
                    "Platform Game ID": str(event["game_id"]),
                    "Game Option ID": f"{entry['market_id']}:{side}",
                    "Game Fair Prob": midpoint,
                    "Game Combinable": None,
                }
            )
            if updated is not None:
                raw_price = ask / _CONTRACT_CENTS
                quoted_at = datetime.fromtimestamp(updated / _MILLISECONDS_PER_SECOND, UTC)
                offer.update(
                    {
                        "Game Raw Price": str(raw_price),
                        "Game Public Cost": str(raw_price + _STANDARD_FEE),
                        "Game Public Fair Prob": midpoint,
                        "Game Price Observed At": quoted_at.isoformat(),
                        "Game Price Provider": "kalshi",
                    }
                )
            yield offer


def _sleeper_team_picks(games_payload, games):
    at = datetime.now(UTC).timestamp() * _MILLISECONDS_PER_SECOND
    events = {
        event_id: (game["sport"], game["game_id"])
        for game in sorted(games_payload, key=lambda g: g.get("start_time") or 0)
        if all(
            (
                game["sport"].upper() in EARLY_WINDOWS,
                game.get("status") == "pre_game",
                (game.get("start_time") or 0) > at,
            )
        )
        for event_id in game["metadata"].get("contract_event_ids", "").split(",")
        if event_id
    }
    deadline = monotonic() + _EVENT_BUDGET_S
    ids = list(events)
    for index in range(0, len(ids), _EVENT_BATCH):
        batch = ids[index : index + _EVENT_BATCH]
        query = urlencode([("ids[]", event_id) for event_id in batch])
        try:
            data = _sleeper_fetch_json(f"{SLEEPER_EVENTS_URL}?{query}", deadline=deadline)
        except (requests.Timeout, requests.ConnectionError) as error:
            logger.warning("Sleeper Team Picks stopped at event %s: %s", index, error)
            return
        if data is None:
            continue
        for event in data:
            if event["status"] == "active" and events.get(event["event_id"]) == (
                event["sport"],
                event["game_id"],
            ):
                yield from _team_contracts(event, games[event["sport"]][event["game_id"]])


def get_sleeper():
    """Retrieve player props and available pregame Team Picks from Sleeper.

    Fetches standard and alternate lines, resolves player names and
    team abbreviations, and structures offers by league and market.

    Returns:
        dict: ``{league: {market: [offer, ...]}}`` where each offer contains
            ``Player``, ``League``, ``Team``, ``Opponent``, ``Date``,
            ``Market``, ``Market Level``, ``Line``, ``Boost_Over``, and
            ``Boost_Under``.

    Raises:
        requests.Timeout: A feed timed out on each of ``SLEEPER_ATTEMPTS`` tries
            (``requests.ConnectionError`` likewise, on a dropped connection).
        requests.HTTPError: The lines or games feed answered a non-200.
    """
    offers = {}
    res = _sleeper_fetch_json(SLEEPER_AVAILABLE_URL, required=True)
    leagues = {x["sport"] for x in res}

    alt = _sleeper_fetch_json(SLEEPER_ALT_URL)
    if alt is not None:
        res.extend(alt)

    games_payload = _sleeper_fetch_json(SLEEPER_GAMES_URL, required=True)
    games = _sleeper_games_map(games_payload)
    for pick in _sleeper_team_picks(games_payload, games):
        offers.setdefault(pick["League"], {}).setdefault(pick["Market"], []).append(pick)

    for league in tqdm(leagues, desc="Getting Sleeper lines...", leave=False):
        players = _sleeper_fetch_json(SLEEPER_PLAYERS_URL.format(league=league))
        if players is None:
            continue
        props = [x for x in res if x["sport"] == league]
        for prop in props:
            for n in _sleeper_prop_offers(prop, players, league, games):
                offers.setdefault(n["League"], {}).setdefault(n["Market"], []).append(n)

    return offers
