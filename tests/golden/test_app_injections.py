"""The app level: the launch command and the CSS injection block (fonts, classes, starfield)."""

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
