"""Small rendered pieces of the dashboard: sparks, glyphs, art, team colors, faces, tickets.

``spark_svg`` colors a move by the bet's side, draws a round trip gray and colors each form bar
by whether its game cleared (the old trace was green whatever happened), all in theme tokens;
``form_spark`` reads a game on the line as a push and an NFL gamelog by frame order. Glyphs,
team fills and the ambient art stay on their tokens and under the opacity ceiling, every shipped
asset exists, and every current team resolves to its own color, not the fallback. Headshots
resolve a cached player to a data URI and fall back to initials when two players share a name.
The satellite picker caps each game's sky stars and counts a leg's alt lines once. A ticket
reads its status, return and EV beside its Model EV, a partial slip on its own treatment. A
query parameter overrides the user agent's viewport.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner
from PIL import Image
from streamlit.testing.v1 import AppTest

from sportstradamus.collectors import headshots
from sportstradamus.dashboard import assets, theme
from sportstradamus.dashboard.columns import format_countdown
from sportstradamus.dashboard.components import form_spark, game_replay
from sportstradamus.dashboard.components.form_spark import form_sparks
from sportstradamus.dashboard.components.glyphs import countdown_mark, game_shape_glyph
from sportstradamus.dashboard.components.satellite_picker import PER_GAME_CAP, satellite_groups
from sportstradamus.dashboard.components.spark_svg import form_svg, move_color, movement_svg
from sportstradamus.dashboard.components.tickets import build_tickets
from sportstradamus.dashboard.narrative import SHAPE_DISPLAY
from sportstradamus.dashboard.theme import GRAY, GRAY_SECONDARY, team_colors
from sportstradamus.prediction.stories.context import classify_shape
from sportstradamus.prediction.team_legs import corr_key

_HEXES = re.compile(r"#[0-9A-Fa-f]{6}")


_RECT = re.compile(
    r'<rect x="([\d.eE+-]+)" y="([\d.eE+-]+)" width="([\d.eE+-]+)" '
    r'height="([\d.eE+-]+)" fill="(#[0-9A-Fa-f]{6})"/>'
)


def _rects(svg: str) -> list[dict]:
    """The form bars, left to right — i.e. oldest game first."""
    return [
        {"x": float(x), "y": float(y), "width": float(w), "height": float(h), "fill": fill}
        for x, y, w, h, fill in _RECT.findall(svg)
    ]


def test_move_color_is_green_toward_the_bet_red_away_and_gray_at_zero():
    """A falling fair line prices the Over more generously — a lower line to clear or a
    richer multiplier — and a rising one the Under. A move that netted out is gray."""
    assert move_color(-0.8, "Over") == theme.GREEN
    assert move_color(0.8, "Over") == theme.RED
    assert move_color(0.16, "Under") == theme.GREEN
    assert move_color(-0.16, "Under") == theme.RED
    assert move_color(0.0, "Over") == move_color(0.0, "Under") == theme.GRAY


def test_a_round_trip_draws_its_journey_in_gray():
    """Travis Etienne's receptions repriced seven times and landed back on 2.5. Deciding
    "held" from the net delta flattened that into a straight rule and hid every move."""
    svg = movement_svg([2.5, 3.5, 3.5, 2.5], bet="Over", n_changes=7, title="")
    assert "polyline" in svg
    assert theme.GRAY in svg
    assert theme.GREEN not in svg and theme.RED not in svg


def test_form_colors_the_bar_by_whether_the_game_cleared():
    """The regression that motivated the redesign: the old trace was unconditionally green
    whatever the games did, so its color carried no intent (DESIGN.md §2)."""
    mixed = form_svg([10.0, 20.0], 15.0)
    assert {r["fill"] for r in _rects(mixed)} == {theme.GREEN, theme.RED}

    assert {r["fill"] for r in _rects(form_svg([20.0, 30.0], 15.0))} == {theme.GREEN}
    assert {r["fill"] for r in _rects(form_svg([1.0, 2.0], 15.0))} == {theme.RED}


def _receipts_switches():  # an AppTest script body: it runs without this module's imports
    import streamlit as st

    from sportstradamus.dashboard.components.by_side import render_by_side
    from sportstradamus.dashboard.components.game_replay import render_game_replay

    render_by_side(st.session_state["split"], st.session_state["split"])
    render_game_replay()


def test_the_split_and_the_replay_period_stay_lit(monkeypatch):
    """A second click on the lit segment would clear it while the table kept its choice."""
    rates = dict.fromkeys(("hit_rate", "breakeven_rate", "pred_rate", "book_rate"), 0.5)
    split = pd.DataFrame(
        [{"split": "side", "key": "all", "side": "Over", "n": 10, "units": 1.0, "roi": 0.1} | rates]
    )
    cell = {"League": "NFL", "Game Window": "full", "Game Market": "total", "Pillar": "Model"}
    replay = pd.DataFrame(
        [cell | {"Horizon": "14d", "Price Source": "Published forecast", "Brier": 0.2, "Lines": 5}]
    ).assign(ROI=None, Wagers=None, Pending=None)
    monkeypatch.setattr(game_replay, "load_game_replay", lambda: replay)
    monkeypatch.setattr(game_replay, "sport_filtered", lambda frame: frame)
    at = AppTest.from_function(_receipts_switches, default_timeout=15)
    at.session_state["split"] = split
    at.run()
    assert not at.exception
    for key in ("receipts_by_side_split", "game_replay_horizon"):
        assert at.segmented_control(key=key).proto.required, key


def test_every_hex_is_a_theme_token():
    """DESIGN.md §2: semantic colors by intent, and gold is chrome — never a data mark."""
    allowed = {theme.GREEN, theme.RED, theme.GRAY, theme.BORDER}
    svgs = [
        movement_svg([1.0, 2.0], bet="Over", n_changes=1, title=""),
        movement_svg([2.0, 1.0], bet="Over", n_changes=1, title=""),
        movement_svg([1.0, 1.0], bet="Over", n_changes=1, title=""),
        movement_svg([1.0], bet="Over", n_changes=0, title=""),
        form_svg([1.0, 2.0], 1.5),
    ]
    for svg in svgs:
        assert set(_HEXES.findall(svg)) <= allowed
        assert theme.GOLD not in svg


# Deliberately out of date order: a correct read sorts on GAME_DATE, not row position.
_NBA_GAMELOG = pd.DataFrame(
    {
        "PLAYER_NAME": ["Star"] * 7 + ["Bench"],
        "GAME_DATE": [
            "2026-01-05",
            "2026-01-01",
            "2026-01-07",
            "2026-01-02",
            "2026-01-06",
            "2026-01-03",
            "2026-01-04",
            "2026-01-04",
        ],
        "PTS": [24.0, 10.0, 31.0, 12.0, 27.0, 18.0, 22.0, 4.0],
    }
)


def _pool(*rows: dict) -> pd.DataFrame:
    """A focus game's offer rows. Empty keeps its columns, the way an ``offers`` slice does."""
    filled = [
        {
            "League": "NBA",
            "Platform": "Underdog",
            "Date": "2026-01-08",
            "Market": "Points",
            "Bet": "Over",
            "Stat": "PTS",
            "Line": 20.5,
            **row,
        }
        for row in rows
    ]
    return pd.DataFrame(
        filled, columns=["League", "Platform", "Date", "Player", "Market", "Bet", "Stat", "Line"]
    )


def _sparks(pool: pd.DataFrame, monkeypatch, gamelog=_NBA_GAMELOG) -> dict:
    monkeypatch.setattr(form_spark, "load_gamelog", lambda _league: gamelog)
    return form_sparks(pool, corr_key)


def test_the_caption_reads_a_game_on_the_line_as_a_push_not_an_over(monkeypatch):
    # Star's 22 lands on a line of 22: three games cleared it, one tied, one fell short.
    sparks = _sparks(_pool({"Player": "Star", "Line": 22.0}), monkeypatch)
    assert "last 5 vs line · 3/5 over" in sparks["Star|Points|Over"]


def test_an_nfl_pool_reads_the_frame_order_it_has_no_date_column(monkeypatch):
    """``GAMELOG_SCHEMA["NFL"]["date"]`` is None — the parquet is written in
    (season, week) order, so row order is the chronology and must be left alone."""
    gamelog = pd.DataFrame(
        {
            "player display name": ["Star"] * 6,
            "week": [1, 2, 3, 4, 5, 6],
            "receptions": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    pool = _pool(
        {
            "League": "NFL",
            "Player": "Star",
            "Market": "Receptions",
            "Stat": "receptions",
            "Line": 4.5,
        }
    )
    sparks = _sparks(pool, monkeypatch, gamelog=gamelog)
    assert sparks["Star|Receptions|Over"].startswith(form_svg([2.0, 3.0, 4.0, 5.0, 6.0], 4.5))


_SHAPES = ["shootout", "blowout", "coinflip", "even", "grind"]


# The whole palette the set is allowed to draw with: the gold and neutral DESIGN §2
# tokens, the white gradient centers, and the two dark-gold ends the cores fade to.
_TOKEN_HEXES = {"#C9A227", "#8A91A0", "#fff", "#6f560f", "#7a5f18"}


def test_glyphs_draw_only_in_token_colors():
    for shape in _SHAPES:
        used = set(re.findall(r"#[0-9A-Fa-f]{3,8}", game_shape_glyph(shape)))
        assert used <= _TOKEN_HEXES, f"{shape} glyph is off-token: {used - _TOKEN_HEXES}"


def test_every_game_shape_has_its_own_glyph():
    # A shape the table lacks would draw as the clouded one, silently.
    assert len({game_shape_glyph(shape) for shape in SHAPE_DISPLAY}) == len(SHAPE_DISPLAY)
    assert set(SHAPE_DISPLAY) == {
        classify_shape(total, margin)
        for total in (None, 0.5, 1.0, 1.5)
        for margin in (None, 0.0, 1.0)
    }


def test_countdown_sets_its_time_in_mono_and_names_the_live_star():
    """The Tonight kicker is Cinzel, a face DESIGN.md bans for numerals, so the time carries a
    face of its own; the star that replaces it has no text, so it carries its name."""
    timer = countdown_mark(95)
    assert f'<span class="countdown">{format_countdown(95)}</span>' in timer
    assert re.search(r"\.countdown\{font-family:'IBM Plex Mono',monospace", theme.APP_CSS)
    assert 'role="img" aria-label="In progress"' in countdown_mark(0)


_REPO = Path(__file__).resolve().parents[2]


_MANIFEST_PATH = (
    _REPO / "src" / "sportstradamus" / "data" / "assets" / "ambient" / "ambient_manifest.json"
)


def test_shipped_manifest_slots_stay_under_the_opacity_ceiling():
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    for slot, entry in manifest["slots"].items():
        assert 0 <= entry["opacity"] <= 0.20, f"{slot} exceeds the DESIGN.md §3 ceiling"


def test_shipped_manifest_names_files_that_exist():
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    for slot, entry in manifest["slots"].items():
        assert entry["file"], f"{slot} has no file — the slot renders its fallback"
        assert (_MANIFEST_PATH.parent / entry["file"]).is_file(), f"{slot} names a missing file"


_ASSETS_PATH = _REPO / "src" / "sportstradamus" / "data" / "config" / "team_assets.json"


_LEAGUE_CODES = {
    "NBA": (
        "ATL",
        "BKN",
        "BOS",
        "CHA",
        "CHI",
        "CLE",
        "DAL",
        "DEN",
        "DET",
        "GSW",
        "HOU",
        "IND",
        "LAC",
        "LAL",
        "MEM",
        "MIA",
        "MIL",
        "MIN",
        "NO",
        "NYK",
        "OKC",
        "ORL",
        "PHI",
        "PHX",
        "POR",
        "SAC",
        "SAS",
        "TOR",
        "UTA",
        "WAS",
    ),
    "NFL": (
        "ARI",
        "ATL",
        "BAL",
        "BUF",
        "CAR",
        "CHI",
        "CIN",
        "CLE",
        "DAL",
        "DEN",
        "DET",
        "GB",
        "HOU",
        "IND",
        "JAX",
        "KC",
        "LAC",
        "LAR",
        "LV",
        "MIA",
        "MIN",
        "NE",
        "NO",
        "NYG",
        "NYJ",
        "PHI",
        "PIT",
        "SEA",
        "SF",
        "TB",
        "TEN",
        "WAS",
    ),
    "NHL": (
        "ANA",
        "BOS",
        "BUF",
        "CAR",
        "CBJ",
        "CGY",
        "CHI",
        "COL",
        "DAL",
        "DET",
        "EDM",
        "FLA",
        "LA",
        "MIN",
        "MTL",
        "NJ",
        "NSH",
        "NYI",
        "NYR",
        "OTT",
        "PHI",
        "PIT",
        "SEA",
        "SJ",
        "STL",
        "TB",
        "TOR",
        "UTA",
        "VAN",
        "VGK",
        "WAS",
        "WPG",
    ),
    "MLB": (
        "ARI",
        "ATL",
        "BAL",
        "BOS",
        "CHC",
        "CWS",
        "CIN",
        "CLE",
        "COL",
        "DET",
        "HOU",
        "KC",
        "LAA",
        "LAD",
        "MIA",
        "MIL",
        "MIN",
        "NYM",
        "NYY",
        "ATH",
        "PHI",
        "PIT",
        "SD",
        "SF",
        "SEA",
        "STL",
        "TB",
        "TEX",
        "TOR",
        "WAS",
    ),
    "WNBA": (
        "ATL",
        "CHI",
        "CON",
        "DAL",
        "GSV",
        "IND",
        "LAS",
        "LVA",
        "MIN",
        "NYL",
        "POR",
        "PHX",
        "SEA",
        "TOR",
        "WAS",
    ),
}


def _raw_assets() -> dict:
    with _ASSETS_PATH.open() as f:
        return json.load(f)


def test_every_current_team_resolves_to_a_non_fallback_color() -> None:
    for league, codes in _LEAGUE_CODES.items():
        for code in codes:
            primary, secondary = team_colors(league, code)
            assert (primary, secondary) != (GRAY, GRAY_SECONDARY), (
                f"{league}/{code} resolved to the fallback pair"
            )


def test_team_fills_never_gold() -> None:
    assert "#C9A227" not in _ASSETS_PATH.read_text(), (
        "gold #C9A227 must never appear in team_assets.json"
    )
    assets = _raw_assets()
    for league, teams in assets.items():
        for code, entry in teams.items():
            assert entry["primary"] != "#C9A227", f"{league}/{code} primary is gold"
            assert entry["secondary"] != "#C9A227", f"{league}/{code} secondary is gold"


_CUTOUT_SIZE = (1040, 760)  # the NBA/WNBA frame


def _noise(size: tuple[int, int], channel: str, seed: int = 7) -> Image.Image:
    """A block of noise with one channel dominant — busy enough to clear the ghost probe."""
    rng = random.Random(seed)
    pixels = []
    for _ in range(size[0] * size[1]):
        low, high = rng.randrange(0, 90), rng.randrange(160, 256)
        pixels.append((high, low, low) if channel == "r" else (low, low, high))
    image = Image.new("RGB", size)
    image.putdata(pixels)
    return image


def _cutout(subject_top: int) -> bytes:
    """A transparent torso cutout: a red head band over a blue body, starting at ``subject_top``."""
    canvas = Image.new("RGBA", _CUTOUT_SIZE, (0, 0, 0, 0))
    canvas.paste(_noise((240, 260), "r").convert("RGBA"), (400, subject_top))
    canvas.paste(_noise((400, 400), "b", seed=8).convert("RGBA"), (320, subject_top + 260))
    return _encode(canvas)


def _encode(image: Image.Image) -> bytes:
    payload = io.BytesIO()
    image.save(payload, "PNG")
    return payload.getvalue()


class _FakeScrape:
    """Stands in for ``Scrape``, recording which URLs a run actually asked for."""

    def __init__(self, payloads: dict[str, bytes]):
        self.payloads = payloads
        self.asked: list[str] = []

    def get_bytes(self, url):
        self.asked.append(url)
        return self.payloads.get(url)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point both modules at an empty tmp cache and hand back the fake CDN behind it."""
    monkeypatch.setattr(headshots, "HEADSHOT_DIR", tmp_path)
    monkeypatch.setattr(headshots, "INDEX_PATH", tmp_path / "index.parquet")
    monkeypatch.setattr(assets, "HEADSHOT_DIR", tmp_path)
    monkeypatch.setattr(assets, "HEADSHOT_INDEX_PATH", tmp_path / "index.parquet")
    scrape = _FakeScrape({"u/ok": _cutout(subject_top=40)})
    monkeypatch.setattr(headshots, "Scrape", lambda: scrape)
    monkeypatch.setattr(
        headshots,
        "_enumerate",
        lambda league: pd.DataFrame(
            [
                {"id": "1", "name": "Ada Lovelace", "team": "NYL", "url": "u/ok"},
                {"id": "2", "name": "Grace Hopper", "team": "SEA", "url": "u/gone"},
            ]
        ),
    )
    return scrape


def _run(*args) -> None:
    result = CliRunner().invoke(headshots.headshots, ["--league", "WNBA", *args])
    assert result.exit_code == 0, result.output


def _hs_pool(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_a_cached_player_resolves_to_a_webp_data_uri(cache):
    _run()
    uris = assets.headshot_uris(
        _hs_pool({"League": "WNBA", "Player": "Ada Lovelace", "Team": "NYL"})
    )
    assert uris["Ada Lovelace"].startswith("data:image/webp;base64,")
    assert base64.b64decode(uris["Ada Lovelace"].split(",", 1)[1])[:4] == b"RIFF"


def test_two_players_sharing_a_name_on_one_figure_both_fall_back_to_initials(cache, tmp_path):
    _run()
    index = pd.read_parquet(tmp_path / "index.parquet")
    twin = index[index["id"] == "1"].assign(id="3", team="LVA", file="wnba/3.webp")
    (tmp_path / "wnba" / "3.webp").write_bytes(
        (tmp_path / "wnba" / "1.webp").read_bytes() + b"\x00"
    )
    pd.concat([index, twin]).to_parquet(tmp_path / "index.parquet", index=False)
    uris = assets.headshot_uris(
        _hs_pool(
            {"League": "WNBA", "Player": "Ada Lovelace", "Team": "NYL"},
            {"League": "WNBA", "Player": "Ada Lovelace", "Team": "LVA"},
        )
    )
    assert uris == {}


def _offer(player, market, bet, line, game, team, platform, ev):
    """An offer at ``ev`` with no ``Pick`` column: the board's slate picks do not gate the sky."""
    return {
        "Player": player,
        "Market": market,
        "Bet": bet,
        "Line": line,
        "Game": game,
        "Team": team,
        "Platform": platform,
        # Kelly runs against EV, so ranking on the model's Kelly reverses every order.
        "Kelly": 1.0 - ev,
        "EV": ev,
        "Offer Fit Prob": 0.55,
        "Fit Median": line,
        "Market Level": "player",
        "League": "NBA",
        "Date": "2026-06-14",
        "Win Prob": 0.6,
        "Boost": 2.0,
    }


def test_caps_per_game_and_ranks_games_by_best_ev():
    rows = [
        _offer(f"P{i}", "PTS", "Over", 20 + i, "BOS/MIA", "BOS", "Underdog", 0.80 + i * 0.001)
        for i in range(PER_GAME_CAP + 3)
    ]
    rows.append(_offer("Top", "PTS", "Over", 40.5, "DEN/LAL", "DEN", "Underdog", 0.95))
    alone = _offer("No Curve", "PTS", "Over", 9.5, "ATL/ORL", "ATL", "Underdog", 0.99)
    rows.append(alone | {"Fit Median": float("nan")})
    groups = satellite_groups(
        pd.DataFrame(rows),
        focus=("NBA", "2026-06-14", "NYK/SAS"),
        platform="Underdog",
        exclude_keys=set(),
    )
    assert groups[0][0] == "DEN/LAL"  # the highest-EV leg leads
    bos = dict(groups)["BOS/MIA"]
    assert len(bos) == PER_GAME_CAP  # capped per game
    assert [r["Player"] for r in bos] == [f"P{i}" for i in range(PER_GAME_CAP + 2, 2, -1)]


def test_a_legs_alt_lines_count_once_at_their_best_ev():
    """Alt lines share one leg key, so they are one sky star and take one slot of the cap."""
    alts = [
        _offer("Alt", "PTS", "Over", 20.5 + i, "BOS/MIA", "BOS", "Underdog", 0.99 - i * 0.01)
        for i in range(PER_GAME_CAP)
    ]
    others = [
        _offer(f"P{i}", "REB", "Over", 8.5, "BOS/MIA", "MIA", "Underdog", 0.80 - i * 0.01)
        for i in range(PER_GAME_CAP - 1)
    ]
    # Worst alt line first, so keeping a key's first row instead of its best one fails.
    offers = pd.DataFrame([*reversed(alts), *others])
    groups = satellite_groups(
        offers, focus=("NBA", "2026-06-14", "NYK/SAS"), platform="Underdog", exclude_keys=set()
    )
    rows = dict(groups)["BOS/MIA"]
    assert [r["Player"] for r in rows] == ["Alt", *(f"P{i}" for i in range(PER_GAME_CAP - 1))]
    assert rows[0]["Line"] == 20.5


_LEG_A = {
    "player": "Wilson",
    "bet": "Over",
    "market": "PTS",
    "line": 23.5,
    "league": "WNBA",
    "game": "LVA/CHI",
    "date": "2026-06-30",
    "stat": "PTS",
    "win_prob": 0.60,
    "boost": 1.0,
    "push_prob": 0.0,
    "kelly": 0.08,
}


_LEG_B = {
    "player": "Boston",
    "bet": "Over",
    "market": "REB",
    "line": 8.5,
    "league": "WNBA",
    "game": "LVA/CHI",
    "date": "2026-06-30",
    "stat": "REB",
    "win_prob": 0.55,
    "boost": 1.0,
    "push_prob": 0.0,
    "kelly": 0.05,
}


def _slip(**overrides) -> dict:
    row = {
        "slip_id": "s1",
        "saved_at": "2026-06-30T12:00:00",
        "builder_type": "constellation",
        "platform": "Underdog",
        "League": "WNBA",
        "Game": "LVA/CHI",
        "legs": [_LEG_A, _LEG_B],
        "bet_size": 2,
        "play_type": "Flex",
        "indep_p": 0.33,
        "joint_p": 0.33,
        "payout_multiplier": 6.0,
        "payout_approximate": False,
        "model_ev": 1.145,
        "bankroll": Decimal("1000.00"),
        "stake": Decimal("12.00"),
        "shrinkage": 1.0,
        "headline": "The Aces set the pace",
        "status": "pending",
    }
    row.update(overrides)
    return row


def test_won_slip_status_color_stamp_and_return():
    row = _slip(
        status="won",
        legs_hit=2,
        result=json.dumps([0, 0]),
        payout_realized=6.0,
        graded_at="2026-07-01T02:00:00",
    )
    tickets = build_tickets(pd.DataFrame([row]))
    assert len(tickets) == 1
    t = tickets[0]
    assert t["status"] == "won"
    assert t["color"] == theme.GREEN
    assert t["stamp"] == "WON"
    assert t["headline"] == "The Aces set the pace"
    # Return realized, not "to win": stake * payout_realized = 12 * 6.0 = 72.
    assert t["value_label"] == "Return"
    assert isinstance(t["value"], Decimal) and t["value"] == Decimal("72")


def _tickets():  # an AppTest script body: it runs without this module's imports
    import pandas as pd
    import streamlit as st

    from sportstradamus.dashboard.components.tickets import build_tickets, render_tickets

    render_tickets(build_tickets(pd.DataFrame(st.session_state["slips"])))


def test_a_partial_slip_shows_its_return_and_a_dash_when_none_was_recorded():
    """Neither won nor lost. Nightly grades a slip locked before payout tiers were stored as
    partial with no payout; it cashed for an unknown sum, so its return is a dash, not $0."""
    graded = {"status": "partial", "legs_hit": 1, "result": json.dumps([0, 1])}
    at = AppTest.from_function(_tickets, default_timeout=15)
    at.session_state["slips"] = [
        _slip(**graded, payout_realized=2.5),
        _slip(**graded, payout_realized=float("nan")),
    ]
    at.run()
    assert not at.exception
    assert sum(":orange[**PARTIAL**]" in m.value for m in at.markdown) == 2
    returns = [
        re.search(r'Return</div><div class="stat-value">([^<]*)<', m.value)[1]
        for m in at.markdown
        if "Return" in m.value
    ]
    assert returns == ["$30", "—"]


def test_a_ticket_under_ten_dollars_shows_its_cents():
    """Whole dollars made a $0.40 stake read $0, so a small slip looked free."""
    at = AppTest.from_function(_tickets, default_timeout=15)
    at.session_state["slips"] = [_slip(stake=Decimal("0.40")), _slip()]
    at.run()
    assert not at.exception
    money = [
        re.findall(r'(Stake|To win)</div><div class="stat-value">([^<]*)<', m.value)
        for m in at.markdown
        if "Stake" in m.value
    ]
    assert money == [
        [("Stake", "$0.40"), ("To win", "$2.40")],
        [("Stake", "$12"), ("To win", "$72")],
    ]


def test_a_ticket_carries_the_fitted_ev_beside_the_model_ev_and_the_stake():
    t = build_tickets(pd.DataFrame([_slip(ev=0.97)]))[0]
    assert t["ev"] == pytest.approx(0.97)
    assert t["model_ev"] == pytest.approx(1.145)
    assert isinstance(t["stake"], Decimal) and t["stake"] == Decimal("12")


_SCRIPT = """
import streamlit as st
from sportstradamus.dashboard.viewport import is_mobile

st.write(f"mobile={is_mobile()}")
"""


def _vp_run(force: bool | None = None, query_m: str | None = None) -> str:
    at = AppTest.from_string(_SCRIPT, default_timeout=10)
    if force is not None:
        at.session_state["_force_mobile"] = force
    if query_m is not None:
        at.query_params["m"] = query_m
    at.run()
    assert not at.exception
    return at.markdown[0].value


def test_query_param_overrides_ua():
    assert _vp_run(query_m="1") == "mobile=True"
    assert _vp_run(query_m="0") == "mobile=False"
