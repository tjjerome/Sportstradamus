"""The app level: the launch command and the CSS injection block (fonts, classes, starfield)."""

import ast
import re
import subprocess
from pathlib import Path

from click.testing import CliRunner

from sportstradamus.cli import cli
from sportstradamus.dashboard import theme

APP = Path("src/sportstradamus/dashboard/app.py").read_text()


def test_starfield_respects_ambient_rules():
    assert "prefers-reduced-motion" in theme.APP_CSS
    # DESIGN §3: every static dust/wash alpha in the .starfield rule stays at or under
    # the 0.20 ambient ceiling. The animated twinkle accents are the sanctioned
    # exception (owner decision) and are bounded separately below.
    starfield_rule = re.search(r"\.starfield\{(.*?)\}", theme.APP_CSS, re.DOTALL)
    assert starfield_rule is not None
    for m in re.finditer(
        r"rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*(\.?[\d.]+)\s*\)", starfield_rule.group(1)
    ):
        assert float(m.group(1)) <= 0.20
    # Twinkle @keyframes peak stays <= 0.70 (exempt from the static ceiling, still bounded).
    keyframes = re.search(r"@keyframes tw\{.*?\}\}", theme.APP_CSS)
    assert keyframes is not None
    peaks = [float(x) for x in re.findall(r"opacity:\s*(\.?[\d.]+)", keyframes.group(0))]
    assert peaks and max(peaks) <= 0.70


def test_the_starfield_is_shut_out_behind_the_games_forecast():
    """DESIGN §3: never behind a stat grid. The forecast panel is a bordered container on the
    open page, so dust and twinkles showed through its scores; its keyed block takes the
    page's own ground."""
    forecast = re.search(r'\[class\*="st-key-game_forecast"\]\{([^}]*)\}', theme.APP_CSS)
    assert forecast is not None
    assert forecast.group(1) == f"background:{theme.BACKGROUND}"


def test_an_icon_only_buttons_word_is_kept_for_a_screen_reader_and_hidden_from_sight():
    """These carry a word as their label and show an icon. An armed shelf button, keyed
    shelf_confirm_*, shows its words, and the Lab's ``corr_heatmap_*`` controls theirs."""
    hidden = re.search(
        r"([^{}/]*)\{position:absolute;width:1px;\s*height:1px;overflow:hidden", theme.APP_CSS
    ).group(1)
    keys = set(re.findall(r'(?:st-key-|class\*=")([a-z_]+?)_?(?:"\]| )', hidden))
    assert keys == {
        *("offer_card_detail", "offer_card_add", "shelf_view", "shelf_edit", "shelf_del"),
        *("_rm", "detail_back", "corr_same", "corr_opp", "board_snapshot"),
    }
    assert hidden.count('button [data-testid="stMarkdownContainer"]') == len(keys)


def test_app_injects_css_once_via_markdown():
    # The global <style> block must be injected via st.markdown(unsafe_allow_html=True),
    # NOT st.html: st.html's DOMPurify (USE_PROFILES {html:true}) strips <style> outright,
    # so APP_CSS silently no-ops and the whole celestial layer renders flat. Pin the
    # working mechanism so a revert to st.html is caught here, not in the browser.
    assert APP.count("unsafe_allow_html=True") == 1
    assert "st.html(" not in APP


def test_dashboard_command_exits_with_streamlits_status(monkeypatch):
    """systemd restarts the dashboard on a non-zero exit, so a Streamlit that fails to start
    must not leave the launch command exiting 0."""
    launched = []

    def fake_run(command, **_):
        launched.append(command)
        return subprocess.CompletedProcess(command, returncode=3)

    monkeypatch.setattr("sportstradamus.dashboard.subprocess.run", fake_run)
    result = CliRunner().invoke(cli, ["dashboard"])
    assert result.exit_code == 3
    assert launched[0][1:4] == ["-m", "streamlit", "run"]
    assert Path(launched[0][4]) == Path("src/sportstradamus/dashboard/app.py").resolve()


def test_the_default_page_declares_no_route_of_its_own():
    """Streamlit serves the default page at the root and ignores its ``url_path``, so one
    declared there names a route (``/tonight``) that answers "Page not found"."""
    pages = [
        {keyword.arg: keyword.value for keyword in node.keywords}
        for node in ast.walk(ast.parse(APP))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "st.Page"
    ]
    default = [page for page in pages if "default" in page]
    assert len(default) == 1
    assert "url_path" not in default[0]
    assert all("url_path" in page for page in pages if "default" not in page)
