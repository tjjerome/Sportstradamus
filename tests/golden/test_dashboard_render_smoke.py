"""First AppTest smoke checks for the Streamlit dashboard (P8 Phase A, spec §3.2/§3.4).

``AppTest`` copies the target script into a temp location before executing it, which
breaks ``__file__``-relative paths — ``app.py`` builds its ``st.Page`` paths via
``Path(__file__).parent / "surfaces"``, so a naive ``AppTest.from_file("app.py")``
resolves ``_surfaces`` against the temp copy's directory and every ``st.Page(...)``
raises "file could not be found." The fix is a runpy wrapper: the wrapper string
bakes in ``app.py``'s real absolute path as a literal, then ``runpy.run_path``
executes it with its OWN ``__file__`` intact, sidestepping the temp-copy problem.

That workaround is only needed for ``AppTest.from_string``. ``AppTest.from_file``
given an absolute, existing path runs the script in place (no temp copy), so
``switch_page`` — which resolves relative to ``AppTest``'s own script path — works
against it directly; the Board test below uses ``from_file`` for that reason.

``switch_page`` itself has a second, separate gap for any page whose registered
``url_path=`` differs from its filename slug: it computes the target page hash as
``calc_hash(page_icon_and_name(script_path))`` (a filename-derived name — the old
pages/ directory convention), but the real ``StreamlitPage._script_hash`` a running
``st.navigation()`` matches against is ``calc_hash(self._url_path)``. Board/Games/
Receipts/Tonight all register a ``url_path`` equal to their filename stem, so the
two computations coincidentally agree and ``switch_page`` "just works" for them.
The three Model Lab pages register hyphenated ``url_path``s (``lab-correlations``
vs the filename ``lab_correlations``), so the hashes never match and
``switch_page`` silently no-ops — the run after it looks identical to never having
switched at all (no exception, title stays on the previous page). The Lab
Correlations test below overrides ``AppTest._page_hash`` directly with the correct
``calc_hash(url_path)`` right after calling ``switch_page`` (which still does its
other job of validating the file exists and copying it into the tree) to route
around this; any future AppTest smoke test for lab_diagnostics.py/lab_training.py
needs the identical override.

A third gap, hit by the Lab Diagnostics test: patching a ``@st.cache_data``-backed
loader's path constant (e.g. ``HISTORY_PATH``) is not reliably enough on its own when
an earlier test in the same session already ran an AppTest against a page that reads
through the same cached loader — Streamlit's script runner does not always re-execute
the loader's module fresh on ``switch_page``, so a stale (possibly empty) cache entry
from an earlier test can outlive that test's own monkeypatch teardown and get served
to this one instead of a fresh read of the newly patched path. Call
``st.cache_data.clear()`` right before constructing the ``AppTest`` for any page whose
data comes through a cached loader whose path constant this test patches — it makes
the test's outcome independent of what ran earlier in the session instead of chasing
which specific prior test caused the staleness.

A fourth gap, hit by the Lab Training test (P8 Task B5): ``lab_training.py`` imports
``MODEL_STATS_PATH``/``LIVE_METRICS_PATH`` directly from ``helpers.io``
(``from sportstradamus.helpers.io import LIVE_METRICS_PATH, MODEL_STATS_PATH``)
rather than going through ``dashboard.data`` at all — a *third* module-level binding
of ``MODEL_STATS_PATH`` beyond ``helpers.io`` itself and ``dashboard.data``'s own
`from ... import MODEL_STATS_PATH`. The page reads its own bound name directly
(``MODEL_STATS_PATH.stat().st_mtime``, ``lifecycle_table(MODEL_STATS_PATH, ...)``),
so all three locations need patching — plus ``dashboard.data.MODEL_STATS_PATH`` for
``load_model_stats()``'s own cached read. Any page that imports a path constant by
name into its own module (rather than only calling a `dashboard.data` loader function)
needs this same triple-binding treatment.

The profit-sim summary-table block shipped two latent ``NameError``s once that only a real
Streamlit run hit, so its pin slices the ``summary_rows`` → ``summary_df`` block out of
``components/profit_sim.py`` and exec's it with a stub ``summarize_runs``.
"""

from __future__ import annotations

import errno
import functools
import html
import importlib
import json
import pathlib
import re
import sys
import textwrap
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus.dashboard.components.constellation_alts import ladder_mains, star_key
from sportstradamus.leg_schema import build_leg
from sportstradamus.training.gate_thresholds import GATE1_NONINF_MARGIN

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()


_WRAPPER = f"import runpy; runpy.run_path(r'{_APP}', run_name='__main__')"


# Mirrors prediction/persist.py's _OFFER_KEEP_COLS schema (real current_offers.parquet
# contract) — two rows split across two dates so the default Tonight lens (soonest
# Date) has something to narrow against.
_OFFER_ROWS = [
    {
        "League": "NBA",
        "Date": "2026-07-04",
        "Team": "NYK",
        "Opponent": "SAS",
        "Home": False,
        "Game": "NYK/SAS",
        "Player": "J. Brunson",
        "Market": "PTS",
        "Stat": "PTS",
        "Platform": "Underdog",
        "Bet": "Over",
        "Line": 25.5,
        "Consensus Line": 25.0,
        "Boost": 1.85,
        "Win Prob": 0.58,
        "Model EV": 1.07,
        "Market EV": 1.02,
        "Star": 2.4,
    },
    {
        "League": "WNBA",
        "Date": "2026-07-05",
        "Team": "LVA",
        "Opponent": "IND",
        "Home": True,
        "Game": "LVA/IND",
        "Player": "A. Wilson",
        "Market": "PTS",
        "Stat": "PTS",
        "Platform": "Underdog",
        "Bet": "Over",
        "Line": 23.5,
        "Consensus Line": 23.0,
        "Boost": 1.90,
        "Win Prob": 0.61,
        "Model EV": 1.11,
        "Market EV": 1.03,
        "Star": 1.9,
    },
]


def _hero_kicker(at: AppTest) -> str:
    """The page_hero ``<h1 class="hero-kicker">`` page name from the rendered app.

    Surfaces open with ``components.hero.page_hero`` (an ``st.html`` block) instead of
    ``st.title``; ``class="hero-kicker"`` uniquely tags the hero markup (the injected
    APP_CSS carries a ``.hero-kicker`` selector but never that attribute form).
    """
    heroes = [h.body for h in at.get("html") if 'class="hero-kicker"' in h.body]
    assert heroes, "no page-hero rendered"
    match = re.search(r'class="hero-kicker">◈ ([^<]*)</h1>', heroes[0])
    assert match, "hero-kicker h1 not found"
    return html.unescape(match.group(1))


def _stat_cells(at: AppTest) -> dict[str, str]:
    """Every ``hero.stat_strip`` cell on the page, label to value."""
    pattern = r'stat-label">([^<]*)</div><div class="stat-value"[^>]*>([^<]*)<'
    return {
        html.unescape(label): html.unescape(value)
        for m in at.markdown
        for label, value in re.findall(pattern, m.value)
    }


def test_app_boots_and_tonight_renders(monkeypatch, tmp_path):
    """Bare ``.run()`` with no navigation lands on Tonight (``app.py``'s default page).

    ``current_offers`` points at the schema fixture so the boot exercises the card loop
    against the current contract rather than whatever snapshot is on disk.
    """
    fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame(_OFFER_ROWS).to_parquet(fixture)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", fixture)
    st.cache_data.clear()

    at = AppTest.from_string(_WRAPPER, default_timeout=30)
    at.run()
    assert not at.exception
    assert _hero_kicker(at) == "TONIGHT'S SLATE"
    # A second click on the lit segment used to clear the switch while the page went on
    # filtering as "All", so no segment showed which sport was in force.
    assert at.segmented_control(key="_sport_widget").proto.required


def test_app_names_the_missing_file_when_the_data_tree_is_not_set_up(monkeypatch):
    """``helpers.config`` reads git-ignored config files as it is imported, so on a machine
    without them every page showed the import's raw ``FileNotFoundError`` traceback."""
    missing = "/srv/sportstradamus/data/config/book_weights.json"

    def no_such_file(*_):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", missing)

    # theme.py calls ambient_css as it is imported: import it afresh with that call failing,
    # the way the config module fails on its first missing file.
    monkeypatch.setattr("sportstradamus.dashboard.assets.ambient_css", no_such_file)
    monkeypatch.delitem(sys.modules, "sportstradamus.dashboard.theme", raising=False)
    monkeypatch.delattr("sportstradamus.dashboard.theme", raising=False)

    at = AppTest.from_file(str(_APP), default_timeout=30).run()
    assert not at.exception
    (error,) = at.error
    assert missing in error.value
    assert "CONTRIBUTING.md" in error.value
    assert not at.get("html")


def _tonight_cards(monkeypatch, tmp_path, rows: list[dict]) -> list[str]:
    """Tonight's game cards over ``rows``, with no story or parlay to headline them.

    The injected APP_CSS is markdown too and carries every .tc-* selector; each card is the
    block that opens on the .tonight-card div.
    """
    fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame(rows).to_parquet(fixture)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", fixture)
    monkeypatch.setattr(data_module, "CURRENT_GAME_STORIES_PATH", tmp_path / "no_stories.parquet")
    monkeypatch.setattr(data_module, "CURRENT_PARLAYS_PATH", tmp_path / "no_parlays.parquet")
    st.cache_data.clear()

    at = AppTest.from_string(_WRAPPER, default_timeout=30)
    at.run()
    assert not at.exception
    return [m.body for m in at.markdown if m.body.startswith('<div class="tonight-card')]


def test_tonight_ring_shows_the_games_best_ev(monkeypatch, tmp_path):
    """The best-EV ring reads the fit, never the model's claim, and a pick lights the card.

    The ring prices the fit's Win % as one pick of a 3-pick Power entry (6.5x, so a 1.0
    multiplier pays 6.5 ** (1/3) a pick): NYK/SAS's 0.60 reads 1.12, BOS/LAL's 0.574 reads 1.07,
    both fill green. DEN/PHX was not priced, so its Model EV 1.20 and Kelly buy it an empty
    ring, a dash and no light.
    """
    from sportstradamus.dashboard.theme import GREEN

    leg = {**_OFFER_ROWS[0], "Boost": 1.0}
    cards = _tonight_cards(
        monkeypatch,
        tmp_path,
        [
            {**leg, "Fit Prob": 0.60, "Fit Prob Low": 0.56, "EV": 1.098, "Pick": True},
            {
                **leg,
                "Team": "BOS",
                "Opponent": "LAL",
                "Home": True,
                "Game": "BOS/LAL",
                "Player": "J. Tatum",
                "Fit Prob": 0.574,
                "Fit Prob Low": 0.5355,
                "EV": 1.05,
                "Pick": True,
            },
            {
                **leg,
                "Team": "DEN",
                "Opponent": "PHX",
                "Home": True,
                "Game": "DEN/PHX",
                "Player": "N. Jokic",
                "Model EV": 1.20,
                "Kelly": 0.05,
                "Pick": False,
            },
        ],
    )
    by_team = {team: next(c for c in cards if f">{team} " in c) for team in ("NYK", "BOS", "DEN")}
    assert "</svg>1.12</span>" in by_team["NYK"]
    assert "</svg>1.07</span>" in by_team["BOS"]
    assert f'stroke="{GREEN}"' in by_team["BOS"]
    assert not any("+EV" in card for card in cards)
    assert "</svg>—</span>" in by_team["DEN"]
    assert f'stroke="{GREEN}"' not in by_team["DEN"]
    assert not by_team["BOS"].startswith('<div class="tonight-card muted"')
    assert by_team["DEN"].startswith('<div class="tonight-card muted"')
    assert all('role="img" aria-label="Clouded: ' in card for card in cards)
    # The card's button covers every mark's hover title, so the foot's marks open their words.
    assert all(
        "</summary><div>Best EV in the game · " in card and "<br>Clouded: " in card
        for card in cards
    )


@pytest.mark.slow
def test_a_tonight_card_opens_its_game_in_the_same_session(monkeypatch, tmp_path):
    """A card is a button in the running session, so the slip, the bankroll and the phone
    layout a reader set before the click are still there on the Games page it opens. A slip
    held from another game keeps neither the card nor the picker from opening this one."""
    priced = {**_OFFER_ROWS[0], "Fit Prob": 0.52, "EV": 0.96, "Pick": True}
    first = {**priced, "Team": "BOS", "Opponent": "LAL", "Game": "BOS/LAL", "Player": "J. Tatum"}
    fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame([priced, first]).to_parquet(fixture)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", fixture)
    monkeypatch.setattr(data_module, "CURRENT_GAME_FORECASTS_PATH", tmp_path / "absent")
    label = "NBA · NYK vs SAS · 2026-07-04"

    for legs in ([], [build_leg(priced)], [build_leg(first)]):
        st.cache_data.clear()
        at = AppTest.from_file(str(_APP), default_timeout=30)
        at.session_state["_force_mobile"] = True
        at.session_state["slip_legs"] = list(legs)
        at.session_state["slip_bankroll"] = Decimal("2500")
        at.run()
        next(b for b in at.button if b.label == "View NYK vs SAS").click().run()
        assert not at.exception
        assert _hero_kicker(at) == "THE CONSTELLATION"
        picker = at.selectbox(key="game_select")
        assert picker.options[0] != label and picker.value == label
        assert at.session_state["slip_legs"] == legs
        assert at.session_state["slip_bankroll"] == Decimal("2500")
        assert at.session_state["_force_mobile"]
        for other in (picker.options[0], label):
            at.selectbox(key="game_select").set_value(other).run()
            assert not at.exception
            assert at.selectbox(key="game_select").value == other
            assert at.session_state["slip_legs"] == legs


def test_board_renders_condensed_grid(monkeypatch, tmp_path):
    """P8 Phase B smoke: Board navigates clean and the condensed grid has no exception.

    ``load_current_offers`` mtime-keys off ``CURRENT_OFFERS_PATH`` on disk — this
    points that at a synthetic schema-correct fixture instead of touching the real
    ``data/runtime/current_offers.parquet`` a live dashboard/cron would depend on.
    """
    fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame(_OFFER_ROWS).to_parquet(fixture)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", fixture)

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/board.py")
    at.run()
    assert not at.exception
    assert _hero_kicker(at) == "THE BOARD"


def _dock_bar(at: AppTest) -> str:
    """The phone dock's one-line summary, blank with no dock."""
    lines = (
        re.search(r'class="slip-dock-line">([^<]* legs? · [^<]*)<', m.value) for m in at.markdown
    )
    return next((line[1] for line in lines if line), "")


@pytest.mark.slow
def test_a_page_with_nothing_to_show_says_so(monkeypatch, tmp_path):
    """No snapshot yet, one with no rows, a sport out of season, and a slate that starts on a
    later day: every money-loop page draws, on a desk and on a phone, and marks what is
    missing. The all-future slate leaves Tonight and Games their games and only the phone
    Board, which has no grid to say it, a mark of its own."""
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    for name in vars(data_module):
        if name.endswith("_PATH"):
            monkeypatch.setattr(data_module, name, tmp_path / "absent" / name)
    row = {**_OFFER_ROWS[0], "Fit Prob": 0.52, "EV": 0.96}
    snapshots = {
        "absent": None,
        "no rows": pd.DataFrame([row]).iloc[:0],
        "out of season": pd.DataFrame([row]),
        "all future": pd.DataFrame([{**row, "Date": "2099-07-04"}]),
    }
    offers = tmp_path / "current_offers.parquet"
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers)
    for state, snapshot in snapshots.items():
        if snapshot is not None:
            snapshot.to_parquet(offers)
        for mobile in (False, True):
            st.cache_data.clear()
            at = AppTest.from_file(str(_APP), default_timeout=30)
            at.session_state["_force_mobile"] = mobile
            if state == "out of season":
                at.session_state["_sport_widget"] = "NHL"
            for page in ("tonight", "board", "games"):
                at.switch_page(f"surfaces/{page}.py").run()
                assert not at.exception, (state, mobile, page)
                missing = [mark for mark in _empty_marks(at) if mark != "No locked slips"]
                expected = ["No offers yet"]
                if state == "all future":
                    expected = ["No offers match"] if mobile and page == "board" else []
                assert missing == expected, (state, mobile, page)


@pytest.mark.slow
def test_a_slip_goes_from_the_board_to_the_receipts(monkeypatch, tmp_path):
    """The money loop on a phone, one session end to end: Tonight's card opens the game, a
    Board card's detail opens, a leg is added on the Board and one on the Games map, the dock
    prices the pair, the slip locks, and Receipts shows its pending ticket.

    A phone draws native cards and the dock, which AppTest can press. The map's star is the
    one step it cannot: the component's value is landed in its slot, as the frontend leaves it.
    """
    from tests.golden.test_receipts import HISTORY

    # The Board opens on the owner's today.
    day = pd.Timestamp.now("America/Chicago").date()
    legs = [
        {
            **_OFFER_ROWS[0],
            "Player": player,
            "Team": team,
            "Opponent": opponent,
            "Home": team == "SAS",
            "Date": day.isoformat(),
            "Commence": (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)).isoformat(),
            "Market Level": "player",
            "Main Line": True,
            "Pick": True,
            "Fit Prob": 0.62,
            # Scored before the curves: with no curve an offer fitted since never plays.
            "Offer Fit Prob": None,
            "Fit Median": None,
            "Moneyline": 0.5,
            "EV": 1.1,
        }
        for player, team, opponent in (
            ("J. Brunson", "NYK", "SAS"),
            ("V. Wembanyama", "SAS", "NYK"),
        )
    ]
    pd.DataFrame(legs).to_parquet(tmp_path / "current_offers.parquet")
    HISTORY.to_parquet(tmp_path / "history.parquet")
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    io_module = importlib.import_module("sportstradamus.helpers.io")
    for name in vars(data_module):
        if name.endswith("_PATH"):
            monkeypatch.setattr(data_module, name, tmp_path / "absent" / name)
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", tmp_path / "current_offers.parquet")
    for module in (io_module, data_module):
        monkeypatch.setattr(module, "HISTORY_PATH", tmp_path / "history.parquet")
        monkeypatch.setattr(module, "USER_SLIPS_PATH", tmp_path / "user_slips.parquet")
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=60)
    at.session_state["_force_mobile"] = True

    def press(key: str) -> None:
        at.button(key=key).click().run()
        assert not at.exception, key

    def visit(page: str) -> None:
        at.switch_page(f"surfaces/{page}.py").run()
        assert not at.exception, page

    at.run()
    game = f"NBA · SAS vs NYK · {day.isoformat()}"
    press(f"tonight_go_{game}")
    assert _hero_kicker(at) == "THE CONSTELLATION"
    assert at.selectbox(key="game_select").value == game

    visit("board")
    press("offer_card_detail_0")
    assert any('class="omen-seal"' in m.value for m in at.markdown)
    press("offer_card_add_0")
    assert _dock_bar(at) == "1 leg · add another to price"
    press("offer_card_add_0")
    [toast] = at.toast
    assert toast.value.endswith(" is already in the slip")
    assert _dock_bar(at) == "1 leg · add another to price"

    visit("games")
    at.session_state["cb_constellation"] = {
        "seq": 1,
        "lit": {star_key(legs[1], ladder_mains(pd.DataFrame(legs))): True},
        "detail": None,
    }
    at.run()
    assert not at.exception
    assert [leg["player"] for leg in at.session_state["slip_legs"]] == [
        "J. Brunson",
        "V. Wembanyama",
    ]
    # Two fitted 0.62 legs at 1.85x each, on Underdog's 3.5x two-pick.
    priced = _dock_bar(at)
    assert priced.startswith("2 legs · EV ") and not priced.endswith("$0")

    press("slip_dock_toggle")
    press("slip_dock_lock")
    assert [toast.value for toast in at.toast] == ["Slip locked"]
    assert _dock_bar(at) == ""
    visit("receipts")
    assert any("**PENDING**" in m.value for m in at.markdown)
    shown = " ".join(c.value for c in at.caption)
    assert "Underdog · Power · 2 legs" in shown
    assert "J. Brunson" in shown and "V. Wembanyama" in shown


# Mirrors prediction/parlay.py's row-construction contract: legs is a
# list[dict] of leg_schema.LEG_FIELDS-shaped records, and Corr Pairs/Boost
# Pairs are flat tuples over itertools.combinations(legs, 2) order.
_PARLAY_ROWS = [
    {
        "League": "NBA",
        "Platform": "Underdog",
        "Date": "2026-07-01",
        "Bet Size": 2,
        "Legs Resolved": 2,
        "Misses": 0,
        "Boost": 3.0,
        "Fit Indep P": 0.35,
        "EV": 0.44,  # p_corr = 0.44/3 > p_indep = 0.35/3 ⇒ scatter "above line"
        "legs": [
            {"player": "J. Brunson", "market": "PTS", "league": "NBA"},
            {"player": "K. Towns", "market": "REB", "league": "NBA"},
        ],
        "Corr Pairs": (0.12,),
        "Boost Pairs": (1.1,),
    },
    {
        "League": "NBA",
        "Platform": "Underdog",
        "Date": "2026-07-02",
        "Bet Size": 2,
        "Legs Resolved": 2,
        "Misses": 1,
        "Boost": 3.0,
        "Fit Indep P": 0.40,
        "EV": 0.38,  # p_corr = 0.38/3 < p_indep = 0.40/3 ⇒ scatter "below line"
        "legs": [
            {"player": "A. Wilson", "market": "AST", "league": "NBA"},
            {"player": "A. Wilson", "market": "TOV", "league": "NBA"},
        ],
        "Corr Pairs": (0.42,),
        "Boost Pairs": (1.5,),
    },
]


def _correlations_lab(monkeypatch, tmp_path, rows: list[dict]) -> AppTest:
    """Lab Correlations over a parlay history of ``rows``.

    ``load_parlays`` reads through ``helpers.io.read_parlay_hist``, which reads
    ``io``'s own ``PARLAY_HIST_PATH`` binding directly rather than the name
    ``dashboard.data`` imports — both bindings need patching, or the real
    ~1.7M-row production ``parlay_hist.parquet`` loads instead of the fixture.

    The prediction history is pointed at a file that is not there: the page's sidebar takes
    its date range and leagues from it, and a checkout that holds the real one filters every
    fixture parlay out.
    """
    fixture = tmp_path / "parlay_hist.parquet"
    pd.DataFrame(rows).to_parquet(fixture)
    monkeypatch.setattr("sportstradamus.helpers.io.PARLAY_HIST_PATH", fixture)
    monkeypatch.setattr("sportstradamus.helpers.io.PARLAY_HIST_DIR", tmp_path / "parlay_hist")
    monkeypatch.setattr("sportstradamus.dashboard.data.PARLAY_HIST_PATH", fixture)
    no_history = tmp_path / "history.parquet"
    monkeypatch.setattr("sportstradamus.helpers.io.HISTORY_PATH", no_history)
    monkeypatch.setattr("sportstradamus.dashboard.data.HISTORY_PATH", no_history)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_correlations.py")
    at._page_hash = calc_hash("lab-correlations")  # see module docstring
    at.run()
    assert not at.exception
    return at


def _section_hints(at: AppTest) -> dict[str, str]:
    """Every ``hero.section`` heading on the page that carries a hover hint, name to hint."""
    pattern = r'class="section-kicker"[^>]*? title="([^"]*)">◈ ([^<]*)<'
    return {
        html.unescape(name): html.unescape(hint)
        for m in at.markdown
        for hint, name in re.findall(pattern, m.value)
    }


def _empty_marks(at: AppTest) -> list[str]:
    """What each eclipse mark on the page says is missing, in page order."""
    pattern = r'class="empty-mark" title="([^"]*)"'
    return [html.unescape(t) for m in at.markdown for t in re.findall(pattern, m.value)]


def _download_labels(at: AppTest) -> list[str]:
    """Each download button's label, what a screen reader names it by: words, not an icon."""
    return [button.proto.label for button in at.get("download_button")]


def test_lab_correlations_renders_heatmap_and_panels(monkeypatch, tmp_path):
    """P8 Task B3 smoke: Lab Correlations navigates clean with the new heatmap section."""
    at = _correlations_lab(monkeypatch, tmp_path, _PARLAY_ROWS)
    assert _hero_kicker(at) == "CORRELATIONS"
    assert _download_labels(at) == ["Export the filtered parlays (CSV)"]


def test_lab_correlations_says_when_the_night_failed_to_resolve(monkeypatch, tmp_path):
    """The hero's timestamp is fresh after a night whose parlay stage failed."""
    meta = {"last_run": "2026-12-30T09:00:00Z", "failed": ["parlays"]}
    monkeypatch.setattr("sportstradamus.dashboard.data.load_resolve_meta", lambda: meta)
    at = _correlations_lab(monkeypatch, tmp_path, _PARLAY_ROWS)
    assert "The nightly run failed to resolve: parlays." in [w.value for w in at.warning]


def test_lab_correlations_tells_a_hit_from_a_miss_by_shape(monkeypatch, tmp_path):
    """The value-add scatter marked a hit green and a miss red on one shape: colour alone."""
    at = _correlations_lab(monkeypatch, tmp_path, _PARLAY_ROWS)
    specs = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    # Over real pair tables the Pair matrix draws its heatmap before the scatter.
    scatter = next(s for s in specs if s["data"][0].get("name") == "Hit")
    shapes = {trace["name"]: trace["marker"]["symbol"] for trace in scatter["data"][:2]}
    assert set(shapes) == {"Hit", "Miss"}
    assert shapes["Hit"] != shapes["Miss"]


def test_lab_correlations_says_what_its_charts_leave_out(monkeypatch, tmp_path):
    """The calibration bins stop at the 95th percentile of the predictions and the pair matrix
    blanks a thin pair; each section's hover now says so, the calibration with its count."""
    at = _correlations_lab(monkeypatch, tmp_path, _PARLAY_ROWS)
    hints = _section_hints(at)
    # The fixture's two predictions are 0.147 and 0.127: the first lies past the last bin.
    assert "95% quantile" in hints["Calibration"]
    assert "1 of 2 parlays outside them are not drawn" in hints["Calibration"]
    assert "fewer than 3 team samples is left blank" in hints["Pair matrix"]


def test_lab_correlations_marks_a_section_with_nothing_to_draw(monkeypatch, tmp_path):
    """Parlays that never carry both chances have no value-add to plot, and a league whose
    summary holds no opposing pair has no opposing matrix: each says so instead of leaving a
    bare heading, a blank grid or a crash."""
    summary = pd.DataFrame(
        [
            {
                "market_a": "PTS",
                "market_b": "AST",
                "rho_mean": 0.3,
                "n_teams": 9,
                "scope": "same_team",
            }
        ]
    )
    summary.to_parquet(tmp_path / "corr.parquet")
    monkeypatch.setattr(
        "sportstradamus.dashboard.data._corr_market_summary_path",
        lambda league: tmp_path / "corr.parquet",
    )
    rows = [{**_PARLAY_ROWS[0], "EV": None}, {**_PARLAY_ROWS[1], "Fit Indep P": None}]
    at = _correlations_lab(monkeypatch, tmp_path, rows)
    assert [mark for mark in _empty_marks(at) if "both chances" in mark]

    at.radio(key="corr_heatmap_scope").set_value("opposing").run()
    assert not at.exception
    assert [mark for mark in _empty_marks(at) if "opposing" in mark.lower()]


def _diag_row(league: str, market: str, i: int) -> dict:
    """One resolved-offer row for the Lab Diagnostics fixture below.

    Alternates Over/Under and win/loss by ``i`` so both the market table (n>=5) and
    the Murphy-decomposition panel (n>=20) have a real accuracy/calibration spread
    per cell instead of a degenerate all-hit or all-miss column.
    """
    over = i % 2 == 0
    line = 20.0
    actual = line + 3 if (over == (i % 4 == 0)) else line - 3
    return {
        "Player": f"Player {i}",
        "League": league,
        "Date": f"2026-06-{(i % 27) + 1:02d}",
        "Market": market,
        "Team": "NYK",
        "Projection": line + 1,
        "Market Projection": line,
        "Dist": "SkewNormal",
        "CV": 0.3,
        "Model Param": None,
        "Served Skew": None,
        "Gate": None,
        "Temperature": None,
        "Disp Cal": None,
        "Step": None,
        "Line": line,
        "Boost": 1.0,
        "Platform": "Underdog",
        "Bet": "Over" if over else "Under",
        "Win Prob": 0.55 + (0.01 * (i % 5)),
        "Market Prob": 0.52,
        "Close Market Prob": None,
        "Market CLV": None,
        "Model CLV": None,
        "Alt Line": False,
        "Actual": actual,
    }


# 25 rows/cell so the market table (n>=5), the sharpness view, and the Murphy
# decomposition panel (n>=20) all render real content for the PTS and AST cells. REB is
# Boost 0 throughout: no platform posted it, so it was never a bet and must not surface.
_DIAG_ROWS = (
    [_diag_row("NBA", "PTS", i) for i in range(25)]
    + [_diag_row("NBA", "AST", i) for i in range(25)]
    + [{**_diag_row("NBA", "REB", i), "Boost": 0.0} for i in range(25)]
)


def _diagnostics_lab(monkeypatch, tmp_path, rows: list[dict]) -> AppTest:
    """Lab Diagnostics over a prediction history of ``rows``.

    ``load_history`` reads through ``helpers.io.read_history``, which reads ``io``'s own
    ``HISTORY_PATH`` binding directly rather than the name ``dashboard.data`` imports —
    both need patching, same two-binding shape as Lab Correlations' ``PARLAY_HIST_PATH``
    above. Also needs ``st.cache_data.clear()`` — see the module docstring's third gap.
    """
    fixture = tmp_path / "history.parquet"
    pd.DataFrame(rows).to_parquet(fixture)
    monkeypatch.setattr("sportstradamus.helpers.io.HISTORY_PATH", fixture)
    monkeypatch.setattr("sportstradamus.dashboard.data.HISTORY_PATH", fixture)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_diagnostics.py")
    at._page_hash = calc_hash("lab-diagnostics")  # see module docstring
    at.run()
    assert not at.exception
    return at


def test_lab_diagnostics_renders_market_table_and_start_here_strip(monkeypatch, tmp_path):
    """P8 Task B4 smoke: Lab Diagnostics navigates clean with the worst-BSS-first table,
    the "start here" tiles, and the Family/Norm meta columns."""
    at = _diagnostics_lab(monkeypatch, tmp_path, _DIAG_ROWS)
    assert _hero_kicker(at) == "DIAGNOSTICS"
    assert _download_labels(at) == ["Export the market table (CSV)"]
    assert any("Posted sides only" in m.value for m in at.markdown)
    tile_labels = set(_stat_cells(at))
    assert {"NBA - PTS", "NBA - AST"} <= tile_labels
    assert "NBA - REB" not in tile_labels
    assert any("Share of the posted offers in the current filter" in m.value for m in at.markdown)


def test_lab_diagnostics_says_what_its_charts_leave_out(monkeypatch, tmp_path):
    """The reliability bins open above an even chance, the sharpness view stops at the busiest
    markets and a thin cell gets no row; each section's hover now says so."""
    rows = [{**row, "Win Prob": 0.45} if i < 10 else row for i, row in enumerate(_DIAG_ROWS)]
    hints = _section_hints(_diagnostics_lab(monkeypatch, tmp_path, rows))
    assert "10 of 50 offers at or under 50% are not drawn" in hints["Reliability"]
    assert "12 markets" in hints["Sharpness"]
    assert "fewer than 5" in hints["Accuracy"]
    assert "fewer than 20" in hints["Murphy decomposition"]


def test_lab_diagnostics_reliability_chart_shows_every_bin(monkeypatch, tmp_path):
    """The axis started at 40%, so a bin that hit less often than that was drawn off the chart."""
    misses = [
        {**row, "Win Prob": 0.72, "Bet": "Over", "Actual": row["Line"] - 3}
        for row in _DIAG_ROWS[:10]
    ]
    at = _diagnostics_lab(monkeypatch, tmp_path, [*_DIAG_ROWS, *misses])
    specs = [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]
    # Over real runtime files the Pillars section draws a reliability chart of its own first;
    # only the market one carries the sample counts.
    chart = next(s for s in specs if "Sample count" in [trace.get("name") for trace in s["data"]])
    assert chart["layout"]["yaxis"]["range"] == [0, 1]


def test_lab_diagnostics_leaves_game_lines_to_their_own_section(monkeypatch, tmp_path):
    """A settled game line has no trained cell and may have no Win Prob; the market sections
    skip it, and Accuracy's hover says where it is scored."""
    line = {
        **_diag_row("NBA", "full moneyline away loss", 0),
        "Boost": 2.5,
        "Win Prob": None,
        "Game Market": "moneyline",
        "Game Result": "win",
        "Game ID": "0022600399",
    }
    lines = [{**line, "Player": f"T{i}", "Game Option ID": str(i)} for i in range(25)]
    at = _diagnostics_lab(monkeypatch, tmp_path, [*_DIAG_ROWS, *lines])
    assert not [label for label in _stat_cells(at) if "moneyline" in label]
    hints = _section_hints(at)
    assert "of 50 offers" in hints["Reliability"]
    assert "Game line replay" in hints["Accuracy"]


def test_lab_diagnostics_marks_a_section_with_too_few_offers(monkeypatch, tmp_path):
    """Four settled offers are under every section's floor: Accuracy, Bias, Skill and Murphy
    decomposition stood as bare headings, and each now says why it is empty."""
    marks = _empty_marks(_diagnostics_lab(monkeypatch, tmp_path, _DIAG_ROWS[:4]))
    assert sum("has 5 settled offers" in mark for mark in marks) == 3
    assert sum("has 20 settled offers" in mark for mark in marks) == 1


def _training_cell(league: str, market: str, *, ship: bool, n_fails: int) -> dict:
    """One ``model_stats.parquet`` row with exactly ``n_fails`` gates set to False,
    starting from ``g6_pass`` backward so a 1-fail cell fails only g6 (the newest
    gate this task wires up), matching the real schema's full gate + g6 column set.
    """
    gate_cols = ["g1_pass", "g2_pass", "g3_pass", "g4_pass", "g5_pass", "g6_pass"]
    fail_set = set(gate_cols[len(gate_cols) - n_fails :]) if n_fails else set()
    row = {
        "league": league,
        "market": market,
        "distribution": "SkewNormal",
        "shipped": "devel",
        "n_validation": 500,
        "brier_skill_score": 0.10 if ship else -0.02,
        "kelly_shrinkage": 0.10 if ship else 0.0,
        "g1_brier_diff_mean": -0.05,
        "g1_brier_diff_ci_lo": -0.08,
        "g1_brier_diff_ci_hi": -0.02,
        "g2_star_z": 0.5,
        "g3_bench_z": 0.5,
        "g4_pit_ks": 0.03,
        "g4_pit_ks_max": 0.05,
        "g4_iqr_ratio": 1.0,
        "g5_ece_debiased": 0.01,
        "g6_star_ci_hi": 0.90,
        "g6_star_ref": 0.94,
        "g6_recent_corr": 0.40,
        "ship": ship,
    }
    for col in gate_cols:
        row[col] = col not in fail_set
    return row


_TRAINING_ROWS = [
    _training_cell("NBA", "PTS", ship=True, n_fails=0),
    _training_cell("NBA", "AST", ship=False, n_fails=1),
]


def _training_lab(monkeypatch, tmp_path, rows: list[dict]) -> AppTest:
    """Lab Training over a model-stats file of ``rows``, not yet run.

    ``MODEL_STATS_PATH`` is imported directly into ``lab_training.py`` (not via
    ``dashboard.data``) — a third binding beyond ``helpers.io`` and ``dashboard.data``
    themselves, see the module docstring's fourth gap. ``LIVE_METRICS_PATH`` points at
    a nonexistent path; ``read_gate2`` tolerates that (empty frame, every cell
    ``in-test``) so only ``MODEL_STATS_PATH`` needs a real fixture.

    A fifth gap, hit only in full-suite ordering (not in isolation): if
    ``test_dashboard_no_archive_lock.py``'s import-every-dashboard-module sweep ran
    earlier in the same session, its manual ``sys.modules`` delete/restore dance
    (clearing every ``sportstradamus.dashboard*`` entry, walking + reimporting them
    all under a stubbed ``read_parquet_safe``, then restoring the pre-sweep entries)
    can leave ``sys.modules['sportstradamus.dashboard.data']`` transiently
    inconsistent with what a plain ``import sportstradamus.dashboard.data`` statement
    resolves to — pytest monkeypatch's dotted-string form (``resolve()``) reads
    ``sys.modules`` directly and can therefore patch a *different* module object than
    the one ``load_model_stats()`` ends up calling through, silently discarding the
    patch. Getting every module via ``importlib.import_module`` and patching the
    returned object directly (never the dotted-string form) sidesteps that
    ``sys.modules`` divergence entirely, for the same reason the ``lab_training``
    binding above needs it. This workaround is local to this test — it does not
    change ``test_dashboard_no_archive_lock.py``'s own dotted-string monkeypatch
    (its ``read_parquet_safe`` target isn't cleared/restored by its sweep, so it
    isn't known to hit this divergence today), so a future test whose patched
    symbol *is* cleared by that sweep could still hit the same class of bug and
    would need the same ``importlib.import_module`` treatment.
    """
    fixture = tmp_path / "model_stats.parquet"
    pd.DataFrame(rows).to_parquet(fixture)
    missing_live_metrics = tmp_path / "live_metrics_per_market.parquet"
    st.cache_data.clear()

    io_module = importlib.import_module("sportstradamus.helpers.io")
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(io_module, "MODEL_STATS_PATH", fixture)
    monkeypatch.setattr(data_module, "MODEL_STATS_PATH", fixture)
    # Sixth gap: ``import_module`` on the page EXECUTES its module-level
    # ``lifecycle_table(MODEL_STATS_PATH, ...)`` call — with the live parquet
    # absent (CI runner) that import itself raises read_gate1's UsageError
    # before any patch lands on the page module. Redirect ``read_gate1``
    # through the ``training.graduation`` module object first, so both the
    # import below and every AppTest re-execution of the page read the fixture
    # no matter which path binding they resolve.
    graduation_module = importlib.import_module("sportstradamus.training.graduation")
    real_read_gate1 = graduation_module.read_gate1
    monkeypatch.setattr(
        graduation_module,
        "read_gate1",
        lambda path, league=None: real_read_gate1(fixture, league),
    )
    # The tail and live-gap reads default to the real runtime files, which a checkout that
    # holds them would join onto the fixture's cells.
    monkeypatch.setattr(
        graduation_module,
        "lifecycle_table",
        functools.partial(
            graduation_module.lifecycle_table,
            tail_path=tmp_path / "tail_scorecard.parquet",
            live_gap_path=tmp_path / "live_gap_per_cell.parquet",
        ),
    )
    lab_training_module = importlib.import_module("sportstradamus.dashboard.surfaces.lab_training")
    monkeypatch.setattr(lab_training_module, "MODEL_STATS_PATH", fixture)
    monkeypatch.setattr(lab_training_module, "LIVE_METRICS_PATH", missing_live_metrics)

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_training.py")
    at._page_hash = calc_hash("lab-training")  # see module docstring
    return at


def test_lab_training_renders_gate_matrix_and_glance_strip(monkeypatch, tmp_path):
    """P8 Task B5 smoke: Lab Training navigates clean with the g6 Ship-gates columns,
    the run-at-a-glance strip, and the gate matrix."""
    at = _training_lab(monkeypatch, tmp_path, _TRAINING_ROWS)
    at.run()
    assert not at.exception
    assert _hero_kicker(at) == "TRAINING"
    tile_labels = _stat_cells(at)
    assert tile_labels.get("Cells trained") == "2"
    assert tile_labels.get("Shipping") == "1"
    assert tile_labels.get("One gate short") == "1"
    assert "fails or was never graded" in _section_hints(at)["Gate matrix"]


def test_lab_training_states_each_gates_own_pass_mark(monkeypatch, tmp_path):
    """The Ship gates reading put G1's pass at an interval under zero, where a tie within the
    margin also passes, and G4's on the IQR ratio, which is reported and not tested. G6's bound
    was marked lower-is-better, and a cell fails it for being too low. G4's own statistic and
    its bar, which the stats file holds, had no column."""
    at = _training_lab(monkeypatch, tmp_path, _TRAINING_ROWS)
    at.run()
    assert not at.exception
    reading = next(m.value for m in at.markdown if "Six offline ship gates" in m.value)
    reading = html.unescape(reading)
    assert f"ci_hi < {GATE1_NONINF_MARGIN}" in reading
    assert "G4 = PIT-KS" in reading
    gates = next(d for d in at.dataframe if "g6_star_ci_hi" in d.value.columns)
    columns = json.loads(gates.proto.columns)
    assert "higher is better" in columns["g6_star_ci_hi"]["help"]
    assert columns["g6_recent_corr"]["help"] == "informational"
    shown = gates.value.columns.tolist()
    assert shown[shown.index("g3_bench_z") + 1 :][:3] == [
        "g4_pit_ks",
        "g4_pit_ks_max",
        "g4_iqr_ratio",
    ]
    assert [columns[col]["label"] for col in shown if "pit" in col] == [
        "G4 PIT KS",
        "G4 PIT KS max",
    ]
    assert "lower is better" in columns["g4_pit_ks"]["help"]
    assert "G4 = PIT-KS (`g4_pit_ks`) under the cell's own bar (`g4_pit_ks_max`)" in reading


def test_lab_training_prints_a_blank_cell_as_a_dash(monkeypatch, tmp_path, printed_cells):
    """A cell no live window has read yet printed "None" under its tail and live gaps."""
    at = _training_lab(monkeypatch, tmp_path, _TRAINING_ROWS)
    at.run()
    assert not at.exception
    overview = printed_cells(next(d for d in at.dataframe if "live_gap" in d.value.columns))
    assert overview[["brier_skill_score", "live_gap"]].values.tolist() == [
        ["-0.020", "—"],
        ["0.100", "—"],
    ]


def test_lab_training_says_when_no_cell_passes_the_filters(monkeypatch, tmp_path):
    """A filter no trained cell matches drew a funnel of zeros, a bare Gate matrix heading and
    nine empty tables; the page now says so and stops."""
    at = _training_lab(monkeypatch, tmp_path, _TRAINING_ROWS)
    at.session_state["lab_filter_selection"] = {"shipped": ["withheld"], "dist": ["ZINB"]}
    at.run()
    assert not at.exception
    assert "No trained cell matches the current filters." in _empty_marks(at)
    assert not at.get("plotly_chart")
    assert not at.dataframe


@pytest.mark.slow
def test_a_cell_filter_follows_the_user_across_the_lab_pages(monkeypatch, tmp_path):
    """A filter chosen on Diagnostics is still chosen, and still named, on Training.

    Streamlit drops a widget's value when another page opens, whatever its key, so the chip
    strip named for one run a filter the page under it no longer applied, and the choice was
    gone on the way back. Correlations, whose parlays and market pairs are not cells, drew the
    same filters and applied none of them.
    """
    for module in ("sportstradamus.helpers.io", "sportstradamus.dashboard.data"):
        monkeypatch.setattr(f"{module}.HISTORY_PATH", tmp_path / "history.parquet")
        monkeypatch.setattr(f"{module}.PARLAY_HIST_PATH", tmp_path / "parlay_hist.parquet")
    monkeypatch.setattr("sportstradamus.helpers.io.PARLAY_HIST_DIR", tmp_path / "parlay_hist")
    at = _training_lab(monkeypatch, tmp_path, _TRAINING_ROWS)

    def open_page(page: str) -> list[str]:
        at.switch_page(f"surfaces/{page}.py")
        at._page_hash = calc_hash(page.replace("_", "-"))
        at.run()
        assert not at.exception
        return [box.key for box in at.multiselect if box.key.startswith("lab_filter_")]

    open_page("lab_diagnostics")
    family = at.multiselect(key="lab_filter_dist").options[0]
    at.multiselect(key="lab_filter_dist").set_value([family]).run()

    assert not open_page("lab_correlations")
    open_page("lab_training")
    assert at.multiselect(key="lab_filter_dist").value == [family]
    assert f"Distribution: {family}" in [caption.value for caption in at.caption]


def test_games_shows_the_forecast_before_either_app_posts_a_prop(monkeypatch, tmp_path):
    from tests.golden.sim_game_rows import sim_games

    forecast = tmp_path / "current_game_forecasts.parquet"
    sim_games().assign(**{"Game ID": "g1", "Sim Available": True}).to_parquet(forecast)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", tmp_path / "absent")
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_GAME_FORECASTS_PATH", forecast)
    context = tmp_path / "current_game_context.parquet"
    pd.DataFrame(
        [["NBA", "BOS/NYK", "2026-12-04", 228.5, 4.0, "NYK", "coinflip", 226.0]],
        columns=[
            "League",
            "Game",
            "Date",
            "game_total",
            "spread",
            "fav_team",
            "shape",
            "baseline_total",
        ],
    ).to_parquet(context)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_GAME_CONTEXT_PATH", context)
    st.cache_data.clear()
    at = AppTest.from_file(str(_APP), default_timeout=30).run()
    at.switch_page("surfaces/games.py").run()
    assert not at.exception
    assert at.selectbox(key="game_select").options == ["NBA · BOS vs NYK · 2026-12-04"]
    assert any("First half" in m.value and "19.9" in m.value for m in at.markdown)
    # The hero's glyph has no other text: its name is all a screen reader gets.
    assert any('role="img" aria-label="Coinflip: ' in m.value for m in at.markdown)
    # The hero reads the books' total and spread, and says nothing of either where no book
    # has posted one: a dash there sat over the forecast's own total and spread.
    hero = next(m.value for m in at.markdown if 'class="game-hero-glyph"' in m.value)
    assert [">Total<" in hero, "228.5" in hero, ">Spread<" in hero, "NYK -4.0" in hero] == [
        True
    ] * 4
    pd.read_parquet(context).assign(game_total=float("nan"), spread=float("nan")).to_parquet(
        context
    )
    st.cache_data.clear()
    at.run()
    hero = next(m.value for m in at.markdown if 'class="game-hero-glyph"' in m.value)
    assert ">Total<" not in hero and ">Spread<" not in hero and "—" not in hero


def test_games_lists_the_games_with_a_priced_leg(monkeypatch, tmp_path):
    """A game is a candidate when the fit priced one of its legs on the platform. NYK/SAS's
    leg is no slate pick and claims no Kelly, and it is listed; BOS/LAL's Kelly buys it no
    place without an EV."""
    rows = [
        {**_OFFER_ROWS[0], "Kelly": 0.0, "EV": 0.93, "Pick": False},
        {
            **_OFFER_ROWS[0],
            "Team": "BOS",
            "Opponent": "LAL",
            "Home": True,
            "Game": "BOS/LAL",
            "Player": "J. Tatum",
            "Kelly": 0.04,
            "EV": float("nan"),
            "Pick": False,
        },
    ]
    fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame(rows).to_parquet(fixture)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", fixture)
    monkeypatch.setattr(
        "sportstradamus.dashboard.data.CURRENT_GAME_FORECASTS_PATH", tmp_path / "absent"
    )
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/games.py")
    at.run()
    assert not at.exception
    assert at.selectbox(key="game_select").options == ["NBA · NYK vs SAS · 2026-07-04"]


def _modifiers_lab(monkeypatch, tmp_path, rows: list[dict], positions) -> tuple[AppTest, Path]:
    """Lab Modifiers over a rail slip of ``rows`` (board rows, ``positions`` their depth-chart
    labels), with the overlay it writes pointed at a temp file that is returned beside it."""
    offers_fixture = tmp_path / "current_offers.parquet"
    pd.DataFrame(rows).assign(Position=positions).to_parquet(offers_fixture)
    monkeypatch.setattr("sportstradamus.helpers.io.CURRENT_OFFERS_PATH", offers_fixture)
    monkeypatch.setattr("sportstradamus.dashboard.data.CURRENT_OFFERS_PATH", offers_fixture)
    monkeypatch.setattr(
        "sportstradamus.helpers.io.USER_SLIPS_PATH", tmp_path / "user_slips.parquet"
    )
    monkeypatch.setattr(
        "sportstradamus.helpers.io.USER_SLIPS_SETTLED_PATH", tmp_path / "user_slips_settled.parquet"
    )
    overlay_path = tmp_path / "modifier_overrides.json"
    monkeypatch.setattr("sportstradamus.helpers.io.MODIFIER_OVERRIDES_PATH", overlay_path)
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.session_state["slip_legs"] = [build_leg(row) for row in rows]
    at.session_state["slip_platform"] = "Underdog"
    at.switch_page("surfaces/lab_modifiers.py")
    at._page_hash = calc_hash("lab-modifiers")  # see module docstring
    return at, overlay_path


def _arm_save(at: AppTest, ratio: float) -> None:
    """Enter an actual quote of ``ratio`` times the expected one and press the first Save."""
    expected = float(_stat_cells(at)["Expected quote"].rstrip("x"))
    actual = next(n for n in at.number_input if n.label == "Actual quoted payout (x)")
    actual.set_value(round(expected * ratio, 2)).run()
    next(b for b in at.button if b.label == "Save corrected modifiers").click().run()


def test_lab_modifiers_two_click_save_writes_overlay(monkeypatch, tmp_path):
    """Save → leg-recheck confirmation → Confirm save solves the pair into the overlay.

    Exercises the two-step save guard: the first click only arms the
    quick-check prompt (a stale leg multiplier, not a modifier change, is the
    likeliest cause of a residual); the write happens on the second click.
    """
    rows = [
        _OFFER_ROWS[0],
        dict(_OFFER_ROWS[0], Player="M. Bridges", Market="AST", Line=5.5),
        _OFFER_ROWS[1],
    ]
    at, overlay_path = _modifiers_lab(monkeypatch, tmp_path, rows, "G")
    at.run()

    _arm_save(at, 0.9)
    assert not at.exception
    assert any("Quick check" in i.value for i in at.info)
    assert not overlay_path.exists()

    next(b for b in at.button if b.label == "Confirm save").click().run()
    assert not at.exception
    solved = json.loads(overlay_path.read_text())["modifiers"]["Underdog"]["NBA"]["team"]
    # The other direction was never quoted, and the record says so.
    assert list(solved.values()) == [[0.9, None]]


def test_lab_modifiers_rows_and_an_armed_save_belong_to_the_slip_they_were_entered_for(
    monkeypatch, tmp_path
):
    """A leg dropped from the rail leaves each row reading the leg now in it, with no save armed.

    The rows were keyed by their place in the slip, so the leg that moved up a place kept the
    pair key and multiplier of the leg it replaced, and the quick-check prompt of the old slip
    stood over the new one, one click from saving a modifier under the wrong pair.
    """
    rows = [
        _OFFER_ROWS[0],
        dict(_OFFER_ROWS[0], Player="M. Bridges", Market="AST", Stat="AST", Line=5.5, Boost=1.7),
        dict(_OFFER_ROWS[0], Player="K. Towns", Market="REB", Stat="REB", Line=11.5, Boost=1.6),
    ]
    at, _ = _modifiers_lab(monkeypatch, tmp_path, rows, ["G", "F", "C"])
    at.run()
    _arm_save(at, 0.9)
    assert any("Quick check" in i.value for i in at.info)

    at.session_state["slip_legs"] = at.session_state["slip_legs"][1:]
    at.run()

    assert not at.exception
    assert [t.value for t in at.text_input] == ["F.AST", "C.REB"]
    multipliers = [n.value for n in at.number_input if n.label.startswith("multiplier")]
    assert multipliers == [1.7, 1.6]
    assert not any("Quick check" in i.value for i in at.info)


def test_lab_modifiers_offers_every_locked_slip(monkeypatch, tmp_path):
    """A custom slip has no headline, so two locked on one day shared a label and the list
    held only the older one."""
    at, _ = _modifiers_lab(monkeypatch, tmp_path, _OFFER_ROWS[:2], "G")
    bridges = build_leg(dict(_OFFER_ROWS[0], Player="M. Bridges", Market="AST", Stat="AST"))
    legs = [build_leg(row) for row in _OFFER_ROWS[:2]]
    slips = [
        {
            "slip_id": slip_id,
            "headline": "",
            "saved_at": saved_at,
            "platform": "Underdog",
            "status": "pending",
            "legs": slip_legs,
        }
        for slip_id, saved_at, slip_legs in (
            ("early", "2026-07-04T09:30:00", [*legs, bridges]),
            ("late", "2026-07-04T18:05:00", legs),
        )
    ]
    pd.DataFrame(slips).to_parquet(tmp_path / "user_slips.parquet")
    at.run()
    next(r for r in at.radio if "Locked slip" in r.options).set_value("Locked slip").run()

    picker = next(s for s in at.selectbox if s.label == "Locked slip")
    assert picker.options == [
        "Custom slip (2026-07-04 18:05:00)",
        "Custom slip (2026-07-04 09:30:00)",
    ]
    assert len(at.text_input) == 2
    picker.set_value("early").run()
    assert not at.exception
    assert len(at.text_input) == 3


def test_lab_modifiers_names_the_leg_each_input_belongs_to(monkeypatch, tmp_path):
    at, _ = _modifiers_lab(monkeypatch, tmp_path, _OFFER_ROWS[:2], "G")
    at.run()
    labels = [box.label for box in (*at.text_input, *at.number_input)]
    for player in ("J. Brunson", "A. Wilson"):
        assert len([label for label in labels if player in label]) == 2
        assert [box for box in at.selectbox if player in box.label]


def test_games_loads_a_game_scripts_preset_into_the_slip(monkeypatch, tmp_path):
    """Choosing a game script leaves the slip alone; its load button seeds the constellation,
    a game line on the preset's own rung and side."""
    picks = [
        {**_OFFER_ROWS[0], "Fit Prob": 0.52, "EV": 0.96, "Pick": True},
        {
            **_OFFER_ROWS[0],
            "Player": "K. Towns",
            "Market": "REB",
            "Stat": "REB",
            "Fit Prob": 0.5,
            "EV": 0.93,
            "Pick": True,
        },
    ]
    total = {
        **_OFFER_ROWS[0],
        "Player": "SAS",
        "Team": "SAS",
        "Opponent": "NYK",
        "Market Level": "game",
        "Game Market": "total",
        "Game Window": "full",
        "Game Tie": "push",
        "Boost": 1.8,
        "Fit Prob": 0.53,
        "EV": 0.95,
        "Win Prob": None,
        "Model EV": None,
    }
    # A line keeps its raw label for both of its market names (``cli._stamp_markets``).
    rungs = [
        {**total, "Line": line, "Game Outcome": side}
        | dict.fromkeys(("Market", "Stat"), f"full total {side} push")
        | {"Game Option ID": f"{side}-{line}"}
        for line in (220.5, 221.5)
        for side in ("over", "under")
    ]
    row = {
        "platform": "Underdog",
        "League": "NBA",
        "Game": "NYK/SAS",
        "Date": "2026-07-04",
        "story_id": "NYK/SAS#0",
        "objective": "builder",
        "headline": "Brunson carries it",
        "legs": [build_leg(pick) for pick in [*picks, rungs[3]]],
        "bet_size": 3,
        "joint_p": 0.26,
        "model_ev": 1.3,
        "kelly_stake": 0.0,
        "lead": True,
        "lead_side": "Over",
        "ev": 0.91,
        "dek": "A close game keeps the starters on the floor.",
        "sim_joint": 0.31,
        "script": "tight",
        "script_joint": 0.42,
        "script_mark": 4.0,
        "script_team": "",
    }
    offers_fixture = tmp_path / "current_offers.parquet"
    stories_fixture = tmp_path / "current_game_stories.parquet"
    pd.DataFrame([*picks, *rungs]).to_parquet(offers_fixture)
    pd.DataFrame([row, {**row, "objective": "moon"}]).to_parquet(stories_fixture)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", offers_fixture)
    monkeypatch.setattr(data_module, "CURRENT_GAME_STORIES_PATH", stories_fixture)
    monkeypatch.setattr(data_module, "CURRENT_PARLAYS_PATH", tmp_path / "no_parlays.parquet")
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/games.py")
    at.run()
    assert not at.exception
    assert any(f"<p>{row['dek']}</p>" in m.value for m in at.markdown)
    # The prose carries no figure: the read behind it shows beside it.
    [read] = [m.value for m in at.markdown if "Land together" in m.value]
    assert "31%" in read and "If margin within 4" in read and "42%" in read
    assert at.selectbox(key="cascade_story").options == [row["headline"]]
    assert not at.session_state["slip_legs"]
    # A toggle's label is read out as typed, so it is the words and the lock stands beside it.
    assert at.toggle(key="games_hide_locked").label == "Hide locked player stats"
    next(b for b in at.button if b.label == "Load into constellation").click().run()
    assert not at.exception
    *players, line = at.session_state["slip_legs"]
    assert [leg["player"] for leg in players] == ["J. Brunson", "K. Towns"]
    assert (line["game_option_id"], line["line"]) == ("under-221.5", 221.5)
    # Over legs the slip holds, a load would replace them: the first press only arms it.
    at.session_state["slip_legs"] = [line]
    at.run()
    at.button(key="cascade_load").click().run()
    assert at.session_state["slip_legs"] == [line]
    assert at.button(key="cascade_load").label == "Press again to replace your slip"
    at.button(key="cascade_load").click().run()
    assert not at.exception
    assert len(at.session_state["slip_legs"]) == 3
    assert at.button(key="cascade_load").label == "Load into constellation"


@pytest.mark.slow
def test_lab_modifiers_pairwise_isolation_updates_stale_pair(monkeypatch, tmp_path):
    """All-known-pair residual opens pairwise isolation; a pair quote updates its modifier.

    Three same-game legs whose pair modifiers are all on record (seeded through the
    overlay) leave the residual with no unique attribution — confirming the save opens
    the per-pair payout inputs, and one entered pair quote re-solves just that modifier.
    """
    rows = [
        _OFFER_ROWS[0],
        dict(_OFFER_ROWS[0], Player="M. Bridges", Market="AST", Stat="AST", Line=5.5),
        dict(_OFFER_ROWS[0], Player="K. Towns", Market="REB", Stat="REB", Line=11.5),
    ]
    at, overlay_path = _modifiers_lab(monkeypatch, tmp_path, rows, "G")
    overlay_path.write_text(
        json.dumps(
            {
                "modifiers": {
                    "Underdog": {
                        "NBA": {
                            "team": {
                                "G.PTS & G.AST": [0.9, 1.0],
                                "G.PTS & G.REB": [0.95, 1.0],
                                "G.AST & G.REB": [0.92, 1.0],
                            }
                        }
                    }
                },
                "rake": {"Underdog": {"2": 0.98}},
            }
        )
    )
    at.run()

    _arm_save(at, 0.9)
    next(b for b in at.button if b.label == "Confirm save").click().run()
    assert any("Quote each pair alone" in i.value for i in at.info)

    # Pair 0 is PTS & AST (legs 0+1, 1.85 x 1.85); quote implies its modifier moved to 0.85.
    pair_quote = round(0.98 * 1.85 * 1.85 * 0.85, 3)
    next(n for n in at.number_input if n.label.startswith("Pair payout")).set_value(
        pair_quote
    ).run()
    next(b for b in at.button if b.label == "Update stale modifiers").click().run()
    assert not at.exception
    solved = json.loads(overlay_path.read_text())["modifiers"]["Underdog"]["NBA"]["team"]
    assert solved["G.PTS & G.AST"] == [0.85, 1.0]
    assert solved["G.PTS & G.REB"] == [0.95, 1.0]


@pytest.mark.slow
def test_the_phone_dock_shows_on_a_page_that_stops_early(monkeypatch, tmp_path):
    """The slip rides every surface. Tonight with offers draws to its end; without them, and
    Receipts without a history, call ``st.stop()``, which ends the script that draws the dock.
    A leg removed in the dock leaves the bar in the same press."""
    offers = tmp_path / "current_offers.parquet"
    pd.DataFrame(_OFFER_ROWS).to_parquet(offers)
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    monkeypatch.setattr(data_module, "HISTORY_PATH", tmp_path / "absent")
    legs = [build_leg({**row, "Fit Prob": 0.52, "EV": 0.96}) for row in _OFFER_ROWS]
    for page, snapshot in (
        ("tonight", offers),
        ("tonight", tmp_path / "absent"),
        ("receipts", offers),
    ):
        monkeypatch.setattr(data_module, "CURRENT_OFFERS_PATH", snapshot)
        st.cache_data.clear()
        at = AppTest.from_file(str(_APP), default_timeout=30)
        at.session_state["_force_mobile"] = True
        at.session_state["slip_legs"] = list(legs)
        at.session_state["slip_dock_open"] = True
        at.switch_page(f"surfaces/{page}.py").run()
        assert not at.exception, (page, snapshot)
        assert _dock_bar(at).startswith("2 legs · "), (page, snapshot)
        at.button(key="slip_dock_rm_0").click().run()
        assert not at.exception, (page, snapshot)
        assert _dock_bar(at) == "1 leg · add another to price", (page, snapshot)


_COMPONENT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src"
    / "sportstradamus"
    / "dashboard"
    / "components"
    / "profit_sim.py"
)


_FAKE_SUMMARY = {
    "mean_final": 1234.0,
    "roi": 0.234,
    "max_drawdown": 0.1,
    "sharpe": 1.5,
    "win_rate": 0.55,
}


def test_summary_table_block_builds_rows_via_summarize_runs() -> None:
    src = _COMPONENT.read_text(encoding="utf-8")
    start = src.rindex("\n", 0, src.index("summary_rows = []")) + 1
    end = src.index("\n", src.index("summary_df = pd.DataFrame(summary_rows)")) + 1
    block = textwrap.dedent(src[start:end])
    ns = {
        "pd": pd,
        "all_results": {"Moderate": pd.DataFrame({"run": [0], "bankroll": [1234.0]})},
        "initial_bankroll": 1000,
        "summarize_runs": lambda result, initial_bankroll: _FAKE_SUMMARY,
    }
    exec(compile(block, str(_COMPONENT), "exec"), ns)

    df = ns["summary_df"]
    assert list(df["Strategy"]) == ["Moderate"]
    assert list(df["Final Bankroll"]) == ["$1,234"]
    assert list(df["ROI"]) == ["+23.4%"]
    assert list(df["Max Drawdown"]) == ["10.0%"]
    assert list(df["Sharpe Ratio"]) == ["1.500"]
    assert list(df["Win% (daily)"]) == ["55.0%"]


def test_stat_strip_colors_a_delta_by_its_verdict_and_section_hovers_its_hint(monkeypatch):
    """A note with a verdict reads as a delta (arrow from its sign, green or red); a note
    without one stays gray context. The red is the one for small text: the strip is a panel.
    A section heading carries its long wording on hover."""
    from sportstradamus.dashboard.components import hero
    from sportstradamus.dashboard.theme import GRAY, GREEN, RED_TEXT

    drawn = []
    monkeypatch.setattr(hero.st, "markdown", lambda body, **_: drawn.append(body))
    hero.stat_strip(
        [
            hero.Stat("Brier", "0.2210", "-0.2% vs book", good=False),
            hero.Stat("ROI", "+4.0%", "+12.0u", good=True),
            hero.Stat("CLV beat rate", "38.4%", "290,816 legs"),
        ]
    )
    worse, better, context = drawn.pop().split('<span class="stat"')[1:]
    assert f'color:{RED_TEXT}">▼ -0.2% vs book' in worse
    assert f'color:{GREEN}">▲ +12.0u' in better
    assert f'color:{GRAY}">290,816 legs' in context

    hero.section("By side", hint="Realized by side at platform payouts")
    assert drawn == [
        '<div class="section-kicker" role="heading" aria-level="2" tabindex="0" '
        'title="Realized by side at platform payouts">◈ By side</div>'
    ]


def test_a_hover_note_opens_on_a_tap_or_a_tab_too(monkeypatch):
    """A title shows on hover alone, which a phone and a keyboard never do. Every mark of the
    page chrome that carries one takes focus, and the stylesheet prints the title under the
    mark that holds it; a mark with no note is no tab stop."""
    from sportstradamus.dashboard import theme
    from sportstradamus.dashboard.components import hero

    drawn = []
    monkeypatch.setattr(hero.st, "markdown", lambda body, **_: drawn.append(body))
    hero.section("By side", hint="Realized by side at platform payouts")
    hero.section("Slips")
    hero.empty_mark("No slips yet")
    hero.reading("Dots on the line are fair", hero.legend_mark("●", hero.GRAY, "Standard line"))
    hero.stat_strip(
        [hero.Stat("ROI", "+4.0%", title="Units won per unit staked"), hero.Stat("Legs", "12")]
    )
    hinted, plain, empty, reading, strip = drawn
    assert 'tabindex="0"' in hinted
    assert "tabindex" not in plain
    assert 'tabindex="0"' in empty
    assert reading.count('tabindex="0"') == 2
    titled, bare = strip.split('<span class="stat"')[1:]
    assert 'tabindex="0"' in titled
    assert "tabindex" not in bare

    shown = re.search(r"([^{}]*)\{content:attr\(title\);", theme.APP_CSS).group(1)
    assert {" ".join(selector.split()) for selector in shown.split(",")} == {
        ".section-kicker[tabindex]:focus::before",
        ".stat[tabindex]:focus::after",
        ".empty-mark:focus::after",
        ".reading:focus::after",
        ".reading span[tabindex]:focus::after",
        ".receipts-rule:focus::after",
    }


def test_marks_that_speak_only_through_a_hover_title_carry_an_accessible_name(monkeypatch):
    """A hover title on a plain ``<div>`` names nothing for a screen reader, and these marks
    have no other text: the empty state's eclipse, a chart's seal and its legend glyphs."""
    from sportstradamus.dashboard.components import hero

    drawn = []
    monkeypatch.setattr(hero.st, "markdown", lambda body, **_: drawn.append(body))
    hero.empty_mark("No slips yet")
    hero.reading("Dots on the line are fair", hero.legend_mark("●", hero.GRAY, "Standard line"))
    empty, reading = drawn
    assert 'role="img" aria-label="No slips yet"' in empty
    assert 'role="img" aria-label="Dots on the line are fair"' in reading
    assert 'role="img" aria-label="Standard line"' in reading
