"""AppTest for Lab Diagnostics' Simulation health panel: tonight's verdict, the night's checks,
the posted-bias trend and the settings each refit chose.

The checks and settings reach the page through their loaders, from parquet files written here.
History and the pillar scores are pointed at missing files, so every chart, grid and banner on
the page is the panel's: it must need neither. Lab pages need ``AppTest._page_hash`` set after
``switch_page`` (see ``test_dashboard_render_smoke.py``'s module docstring).
"""

from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from sportstradamus.dashboard import theme
from sportstradamus.simulation.health import COLUMNS

_APP = Path("src/sportstradamus/dashboard/app.py").resolve()
_TABS = ["Tonight's checks", "Posted bias", "Settings by refit"]
_NOW = pd.Timestamp.now(tz="UTC").tz_localize(None)
_TONIGHT = _NOW - pd.Timedelta(hours=2)
_NOT_YET = "No simulation health check yet: reflect writes one nightly."
_STOPPED = "reflect has stopped or failed"
_REFITS = [pd.Timestamp(f"2026-{day} 12:00") for day in ("11-18", "11-25", "12-02")]


def _check(
    check,
    scope="",
    status="ok",
    *,
    league="NFL",
    at=_TONIGHT,
    family="drift",
    value=0.01,
    limit=0.04,
    z=0.5,
    n=200,
    detail="",
) -> dict:
    return {
        "checked_at": at,
        "league": league,
        "family": family,
        "check": check,
        "scope": scope,
        "value": value,
        "limit": limit,
        "z": z,
        "n": n,
        "status": status,
        "detail": detail or f"{check} {scope} said.",
    }


def _night(at=_TONIGHT, league="NFL") -> list[dict]:
    """A night with a developer check of each family, one on watch and each status below them."""
    stamp = {"at": at, "league": league}
    plumbing = {**stamp, "family": "plumbing", "z": np.nan}
    return [
        _check("posted bias", "receptions", value=0.036, n=573, **stamp),
        _check(
            "posted bias",
            "carries",
            "developer",
            value=0.1066,
            z=3.4,
            n=245,
            detail="Carries went over less often than said, as it was a week ago.",
            **stamp,
        ),
        _check("posted bias", "tds", "waiting", value=-0.09, n=79, **stamp),
        _check("posted mean error", "carries", "info", value=0.37, limit=np.nan, z=np.nan, **stamp),
        _check(
            "team rate",
            "sack rate",
            "watch",
            value=-0.105,
            limit=0.05,
            z=3.1,
            n=64,
            detail="Sacks run low.",
            **stamp,
        ),
        _check(
            "offers priced",
            status="developer",
            value=0.0,
            limit=0.1,
            n=2693,
            detail="0% of the 2693 current player offers carry a Sim Prob.",
            **plumbing,
        ),
        _check("table age", value=2.710818, limit=9.0, n=0, **plumbing),
    ]


def _setting(setting, group, value, at_bound, refit, league="NFL") -> dict:
    return {
        "time": _REFITS[refit],
        "league": league,
        "through": f"{_REFITS[refit]:%Y-%m-%d}",
        "git_sha": "abc1234",
        "layout": 1,
        "setting": setting,
        "group": group,
        "value": value,
        "at_bound": at_bound,
    }


def _fits() -> pd.DataFrame:
    """Three refits: the book weight ran to an end of its range in the last, a prior in the
    first, and ``recency``, a setting a later stage added, is recorded by the last alone.
    """
    return pd.DataFrame(
        [
            _setting("half_life", "usage", 5.0, False, 0),
            _setting("book_weight", "", 0.6, False, 0),
            _setting("prior", "interception_rate", 4999.97, True, 0),
            _setting("half_life", "usage", 5.0, False, 1),
            _setting("book_weight", "", 0.8, False, 1),
            _setting("prior", "interception_rate", 900.0, False, 1),
            _setting("half_life", "usage", 8.0, False, 2),
            _setting("book_weight", "", 0.999994, True, 2),
            _setting("prior", "interception_rate", 300.0, False, 2),
            _setting("recency", "team plays", 12.0, False, 2),
        ]
    )


def _page(monkeypatch, tmp_path, health, fits=None, *, sport: str = "All") -> AppTest:
    data_module = importlib.import_module("sportstradamus.dashboard.data")
    io_module = importlib.import_module("sportstradamus.helpers.io")
    for name, frame in (("SIM_HEALTH_PATH", health), ("SIM_FITS_PATH", fits)):
        path = tmp_path / f"{name}.parquet"
        if frame is not None:
            frame.to_parquet(path)
        monkeypatch.setattr(data_module, name, path)
    for name in ("PILLAR_SCORES_PATH", "PILLAR_CALIBRATION_PATH", "HISTORY_PATH"):
        monkeypatch.setattr(data_module, name, tmp_path / f"{name}.parquet")
    monkeypatch.setattr(io_module, "HISTORY_PATH", tmp_path / "HISTORY_PATH.parquet")
    st.cache_data.clear()

    at = AppTest.from_file(str(_APP), default_timeout=30)
    at.run()
    at.switch_page("surfaces/lab_diagnostics.py")
    at._page_hash = calc_hash("lab-diagnostics")
    at.run()
    if sport != "All":
        at.segmented_control(key="_sport_widget").set_value(sport).run()
    assert not at.exception
    return at


def _warnings(at: AppTest) -> list[str]:
    """The panel's warnings: the page below stops on a warning of its own."""
    return [w.value for w in at.warning if "No prediction history" not in w.value]


def _grid(at: AppTest):
    (grid,) = [c for c in at.get("component_instance") if c.proto.id.endswith("sim_health_checks")]
    return grid


def _table(at: AppTest) -> pd.DataFrame:
    rows = next(arg for arg in _grid(at).proto.special_args if arg.key == "data")
    table = pa.ipc.open_stream(rows.arrow_dataframe.data.data).read_all().to_pandas()
    return table.drop(columns="::auto_unique_id::")


def _figure(tab) -> dict:
    (chart,) = tab.get("plotly_chart")
    return json.loads(chart.proto.spec)


def _leagues(table: pd.DataFrame) -> set[str]:
    return {check.split(" · ")[0] for check in table["Check"]}


def _y(trace: dict) -> list[float]:
    """A trace's values: plotly sends a numeric array as base64 bytes."""
    values = trace["y"]
    return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).tolist()


def _titles(figure: dict) -> list[str]:
    return [note["text"] for note in figure["layout"]["annotations"]]


def _bounds(figure: dict, trace: dict) -> list[float]:
    axis = trace.get("yaxis", "y")
    return sorted(shape["y0"] for shape in figure["layout"]["shapes"] if shape["yref"] == axis)


def test_the_panel_leads_the_page_with_its_three_tabs(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits())
    assert [header.value for header in at.header][:2] == ["Simulation health", "Pillars"]
    assert [tab.label for tab in at.tabs] == _TABS


def test_a_developer_check_turns_the_banner_red_and_names_each_one(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()))
    (banner,) = at.error
    assert banner.icon == ":material/error:"
    assert banner.value.startswith("**Needs a developer**")
    # A drift check's sentence holds its value and limit; a plumbing one's does not.
    assert (
        "- **NFL · posted bias (carries)**: Carries went over less often than said, as it was "
        "a week ago."
    ) in banner.value
    assert (
        "- **NFL · offers priced**: 0 against a limit of 0.1. "
        "0% of the 2693 current player offers carry a Sim Prob."
    ) in banner.value
    # Only the checks at the banner's level are named; the one on watch stays in the table.
    assert "sack rate" not in banner.value
    assert not at.success
    assert not _warnings(at)


def test_a_watch_is_the_banner_when_nothing_needs_a_developer(monkeypatch, tmp_path):
    rows = [row for row in _night() if row["status"] != "developer"]
    at = _page(monkeypatch, tmp_path, pd.DataFrame(rows))
    (banner,) = _warnings(at)
    assert banner.startswith("**Watch**")
    assert "- **NFL · team rate (sack rate)**: Sacks run low." in banner
    assert "receptions" not in banner
    assert not at.error
    assert not at.success


def test_waiting_and_info_never_lower_an_ok_banner(monkeypatch, tmp_path):
    rows = [row for row in _night() if row["status"] not in ("developer", "watch")]
    assert {row["status"] for row in rows} == {"ok", "waiting", "info"}
    at = _page(monkeypatch, tmp_path, pd.DataFrame(rows))
    (banner,) = at.success
    assert banner.value == "**OK**: nothing needs you."
    assert banner.icon == ":material/check_circle:"
    assert not at.error
    assert not _warnings(at)


def test_a_check_with_no_value_is_named_by_its_sentence_alone(monkeypatch, tmp_path):
    sentence = "There is no weekly table, and games within a week: 2."
    row = _check(
        "table age",
        status="developer",
        family="plumbing",
        value=np.nan,
        limit=np.nan,
        z=np.nan,
        detail=sentence,
    )
    at = _page(monkeypatch, tmp_path, pd.DataFrame([row]))
    assert f"- **NFL · table age**: {sentence}" in at.error[0].value


def test_a_failure_message_is_read_as_text_not_markdown(monkeypatch, tmp_path):
    row = _check(
        "failures",
        "refit",
        "developer",
        family="plumbing",
        value=1,
        limit=0,
        z=np.nan,
        detail="The last ValueError: $x_1$ is *not* [a] <frame>\n- of this | shape",
    )
    at = _page(monkeypatch, tmp_path, pd.DataFrame([row]))
    assert at.error[0].value.endswith(
        "- **NFL · failures (refit)**: 1 against a limit of 0. The last ValueError: "
        r"\$x\_1\$ is \*not\* \[a\] \<frame\> - of this \| shape"
    )


def test_a_leagues_tonight_is_its_newest_check_alone(monkeypatch, tmp_path):
    earlier = _night(at=_TONIGHT - pd.Timedelta(days=1))
    tonight = [row for row in _night() if row["status"] == "ok"]
    at = _page(monkeypatch, tmp_path, pd.DataFrame([*earlier, *tonight]))
    assert len(at.success) == 1
    assert not at.error
    assert _table(at)["Check"].tolist() == ["NFL · posted bias (receptions)", "NFL · table age"]


@pytest.mark.parametrize(("hours", "stale"), [(35, False), (37, True)])
def test_a_check_older_than_36_hours_says_reflect_has_stopped(monkeypatch, tmp_path, hours, stale):
    health = pd.DataFrame(_night(at=_NOW - pd.Timedelta(hours=hours)))
    at = _page(monkeypatch, tmp_path, health)
    warned = [warning for warning in _warnings(at) if _STOPPED in warning]
    assert len(warned) == stale
    if stale:
        assert warned[0].startswith("NFL's newest check ran ")
        assert "more than 36 hours ago" in warned[0]


def test_the_stale_warning_names_only_the_league_that_stopped(monkeypatch, tmp_path):
    rows = [*_night(), *_night(at=_NOW - pd.Timedelta(days=3), league="NBA")]
    at = _page(monkeypatch, tmp_path, pd.DataFrame(rows))
    (warned,) = [warning for warning in _warnings(at) if _STOPPED in warning]
    assert warned.startswith("NBA's newest check ran ")


def test_all_shows_every_simulated_league_and_the_switch_narrows(monkeypatch, tmp_path):
    nba = [
        _check("posted bias", "PTS", "developer", league="NBA", value=-0.08, z=-3.2),
        _check("posted bias", "REB", league="NBA"),
    ]
    health = pd.DataFrame([*_night(), *nba])
    at = _page(monkeypatch, tmp_path, health)
    banner = at.error[0].value
    assert "NFL · posted bias (carries)" in banner
    assert "NBA · posted bias (PTS)" in banner
    assert _leagues(_table(at)) == {"NFL", "NBA"}
    assert _titles(_figure(at.tabs[1])) == [
        "NFL Carries",
        "NBA Points",
        "NFL Receptions",
        "NBA Rebounds",
        "NFL Rush + Rec TDs",
    ]

    at.segmented_control(key="_sport_widget").set_value("NBA").run()
    assert "NFL" not in at.error[0].value
    assert _leagues(_table(at)) == {"NBA"}
    assert _titles(_figure(at.tabs[1])) == ["Points", "Rebounds"]


def test_a_sport_without_a_simulation_says_so_in_one_caption(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits(), sport="WNBA")
    assert not at.tabs
    assert not at.error
    assert not at.success
    assert not at.get("component_instance")
    assert [c.value for c in at.caption if "WNBA" in c.value and "simulation" in c.value] == [
        "WNBA has no game simulation: the checks cover NFL."
    ]


@pytest.mark.parametrize(
    "health", [None, pd.DataFrame(columns=COLUMNS)], ids=["no file", "an empty file"]
)
def test_before_the_first_check_one_caption_says_reflect_writes_it(monkeypatch, tmp_path, health):
    at = _page(monkeypatch, tmp_path, health, _fits())
    assert _NOT_YET in [caption.value for caption in at.caption]
    assert not at.tabs
    assert not at.error
    assert not at.success


def test_the_table_lists_tonights_checks_worst_first(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()))
    table = _table(at)
    assert table.columns.tolist() == [
        "Status",
        "Check",
        "Value",
        "Limit",
        "z",
        "Rows",
        "Detail",
    ]
    # Each check is named as the banner names it, so a bullet there is found here.
    assert list(zip(table["Status"], table["Check"], strict=True)) == [
        ("Needs a developer", "NFL · posted bias (carries)"),
        ("Needs a developer", "NFL · offers priced"),
        ("Watch", "NFL · team rate (sack rate)"),
        ("OK", "NFL · posted bias (receptions)"),
        ("OK", "NFL · table age"),
        ("Waiting", "NFL · posted bias (tds)"),
        ("Info", "NFL · posted mean error (carries)"),
    ]
    assert table["Value"].iloc[[0, 4]].tolist() == pytest.approx([0.107, 2.711])
    assert pd.isna(table["Limit"].iloc[6])


def test_the_table_rails_the_alarms_and_cuts_no_words_off(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()))
    options = json.loads(_grid(at).proto.json_args)["gridOptions"]
    columns = {column["field"]: column for column in options["columnDefs"]}
    for name in ("Status", "Check", "Detail"):
        assert columns[name]["wrapText"]
        assert columns[name]["autoHeight"]
    # The grid shares its width out by these, so the sentence's column takes the most.
    widths = {name: columns[name]["width"] for name in _table(at).columns}
    assert max(widths, key=widths.get) == "Detail"
    rail = options["getRowStyle"]
    assert f"'Needs a developer' ? {{boxShadow: 'inset 3px 0 0 {theme.RED}'}}" in rail
    assert f"'Watch' ? {{boxShadow: 'inset 3px 0 0 {theme.ORANGE}'}}" in rail


def _three_nights() -> pd.DataFrame:
    """Carries' bias climbing past its limit over three nights, beside two quieter markets."""
    rows = _night()
    for days, carries, status in ((2, 0.02, "ok"), (1, 0.06, "watch")):
        at = _TONIGHT - pd.Timedelta(days=days)
        rows += [
            _check("posted bias", "carries", status, at=at, value=carries),
            _check("posted bias", "receptions", at=at, value=0.03),
        ]
    return pd.DataFrame(rows)


def test_the_trend_draws_each_markets_bias_night_by_night_between_its_limits(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, _three_nights())
    figure = _figure(at.tabs[1])
    # Tonight's worst leads; each is named as the Board names it.
    assert _titles(figure) == ["Carries", "Receptions", "Rush + Rec TDs"]
    carries, receptions, tds = figure["data"]
    assert _y(carries) == pytest.approx([0.02, 0.06, 0.1066])
    assert carries["x"] == sorted(carries["x"])
    assert len(_y(receptions)) == 3
    assert len(_y(tds)) == 1
    for trace in figure["data"]:
        assert _bounds(figure, trace) == [-0.04, 0.04]
    assert {shape["line"]["dash"] for shape in figure["layout"]["shapes"]} == {"dash"}


def test_the_trend_marks_each_night_by_its_status(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, _three_nights())
    carries, _, tds = _figure(at.tabs[1])["data"]
    assert carries["marker"]["color"] == [theme.GREEN, theme.ORANGE, theme.RED]
    assert carries["marker"]["symbol"] == ["circle", "triangle-up", "diamond"]
    assert (tds["marker"]["color"], tds["marker"]["symbol"]) == ([theme.GRAY], ["circle-open"])


def test_the_trend_without_a_replayed_posted_line_says_so(monkeypatch, tmp_path):
    rows = [row for row in _night() if row["check"] != "posted bias"]
    at = _page(monkeypatch, tmp_path, pd.DataFrame(rows))
    trend = at.tabs[1]
    assert not trend.get("plotly_chart")
    assert "No posted line has been replayed yet." in [caption.value for caption in trend.caption]


def test_each_setting_is_drawn_by_refit_with_its_range_ends_marked(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits())
    figure = _figure(at.tabs[2])
    # A setting the last refit left at an end of its range leads; one a later stage added shows.
    assert _titles(figure) == [
        "book_weight (at an end)",
        "half_life · usage",
        "prior · interception_rate",
        "recency · team plays",
    ]
    book, half_life, prior, recency = figure["data"]
    assert _y(book) == pytest.approx([0.6, 0.8, 0.999994])
    assert book["marker"]["symbol"] == ["circle", "circle", "diamond"]
    assert book["marker"]["color"] == [theme.GRAY, theme.GRAY, theme.ORANGE]
    assert prior["marker"]["symbol"] == ["diamond", "circle", "circle"]
    assert _y(half_life) == pytest.approx([5.0, 5.0, 8.0])
    assert _y(recency) == pytest.approx([12.0])


def test_a_chart_of_one_night_or_refit_still_spans_days(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), _fits())
    # Over a shorter span plotly ticks by the hour, and every tick reads as the same day.
    for tab, newest in ((at.tabs[1], _TONIGHT), (at.tabs[2], _REFITS[-1])):
        include = _figure(tab)["layout"]["xaxis"]["autorangeoptions"]["include"]
        # Six days back, and a day past the newest point so that it is not cut in half.
        assert [pd.Timestamp(end) - newest for end in include] == [
            pd.Timedelta(days=-6),
            pd.Timedelta(days=1),
        ]


@pytest.mark.parametrize(
    "fits",
    [None, _fits().assign(league="NBA")],
    ids=["no file", "none of the league's"],
)
def test_no_recorded_setting_says_so_plainly(monkeypatch, tmp_path, fits):
    at = _page(monkeypatch, tmp_path, pd.DataFrame(_night()), fits, sport="NFL")
    settings = at.tabs[2]
    assert not settings.get("plotly_chart")
    assert "No refit has recorded its settings yet." in [c.value for c in settings.caption]


def test_no_mark_on_the_panel_is_gold(monkeypatch, tmp_path):
    at = _page(monkeypatch, tmp_path, _three_nights(), _fits())
    figures = [_figure(at.tabs[1]), _figure(at.tabs[2])]
    assert theme.GOLD.lower() not in json.dumps(figures).lower()
