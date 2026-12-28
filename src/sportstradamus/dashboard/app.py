"""Sportstradamus Dashboard — main Streamlit app.

Single entry point for st.navigation. All surfaces register here;
pages are script-style files under surfaces/ loaded via st.Page.
"""

import sys
from pathlib import Path

# Ensure `src/` is on sys.path so `import sportstradamus` resolves to the
# installed package when Streamlit runs this file directly.
_src_dir = str(Path(__file__).parent.parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import streamlit as st

st.set_page_config(
    page_title="Sportstradamus Dashboard",
    page_icon=str(Path(__file__).parent / "static/favicon.svg"),
    layout="wide",
)

# helpers.config reads its git-ignored config and credential files as it is imported, and
# every page imports it. On a machine without them no page can run, so the app says which
# file is missing once, here, in place of the import's traceback on every page.
try:
    from sportstradamus.dashboard import theme
    from sportstradamus.dashboard.components.deep_dive import drop_detail_on_page_change
    from sportstradamus.dashboard.components.locked_shelf import render_locked_shelf
    from sportstradamus.dashboard.components.slip_dock import render_slip_dock
    from sportstradamus.dashboard.components.slip_state import init_slip_state
    from sportstradamus.dashboard.viewport import is_mobile
except FileNotFoundError as missing:
    st.error(
        f"Sportstradamus is not set up on this machine: `{missing.filename}` is missing. "
        'Create the credential and config stubs (CONTRIBUTING.md, "Credential and config '
        'stubs"), then run `sportstradamus confer`, `meditate` and `prophecize` once '
        "(README.md) to write the snapshots these pages read."
    )
    st.stop()

# Reserved commissioned-logo slot (docs/art_briefs/logo_guru.md): neither file is
# committed today, so this renders nothing and the sidebar keeps its plain text
# title — dropping the two PNGs in place makes the logo appear with zero code change.
_LOGO = Path(__file__).parent / "static/logo_wordmark.png"
_MARK = Path(__file__).parent / "static/logo_mark.png"
if _LOGO.exists():
    st.logo(str(_LOGO), icon_image=str(_MARK) if _MARK.exists() else None)

# APP_CSS is a <style> block: it must go through st.markdown with unsafe HTML,
# NOT st.html — st.html's DOMPurify (USE_PROFILES {html:true}) strips <style>/<svg>
# outright, so the whole celestial CSS layer silently no-ops (renders flat).
st.markdown(theme.APP_CSS + theme.STARFIELD_HTML, unsafe_allow_html=True)
theme.register_plotly_template()

# Slip state is shared across surfaces; seed it before any surface renders.
init_slip_state()

_mobile = is_mobile()

# Global sport switch: copied each run into a plain key, so surfaces read it without the
# widget-key indirection.
_SPORT_OPTIONS = ["All", "WNBA", "MLB", "NBA", "NFL", "NHL"]
st.session_state["sport"] = st.segmented_control(
    "Sport",
    _SPORT_OPTIONS,
    default="All",
    required=True,
    key="_sport_widget",
    label_visibility="collapsed",
)

_surfaces = Path(__file__).parent / "surfaces"

# Four surfaces live top-level (unnamed section renders headerless);
# only Model Lab gets a group header.
pg = st.navigation(
    {
        "": [
            # The default page serves at the root: Streamlit ignores a url_path on it, so
            # there is no /tonight to link to.
            st.Page(
                str(_surfaces / "tonight.py"),
                title="Tonight",
                icon=":material/dark_mode:",
                default=True,
            ),
            st.Page(
                str(_surfaces / "board.py"),
                title="Board",
                icon=":material/storefront:",
                url_path="board",
            ),
            st.Page(
                str(_surfaces / "games.py"),
                title="Games",
                icon=":material/sports_basketball:",
                url_path="games",
            ),
            st.Page(
                str(_surfaces / "receipts.py"),
                title="Receipts",
                icon=":material/verified:",
                url_path="receipts",
            ),
        ],
        "Model Lab": [
            st.Page(
                str(_surfaces / "lab_diagnostics.py"),
                title="Diagnostics",
                icon=":material/science:",
                url_path="lab-diagnostics",
            ),
            st.Page(
                str(_surfaces / "lab_ev_fit.py"),
                title="EV Fit",
                icon=":material/balance:",
                url_path="lab-ev-fit",
            ),
            st.Page(
                str(_surfaces / "lab_correlations.py"),
                title="Correlations",
                icon=":material/hub:",
                url_path="lab-correlations",
            ),
            st.Page(
                str(_surfaces / "lab_training.py"),
                title="Training",
                icon=":material/model_training:",
                url_path="lab-training",
            ),
            st.Page(
                str(_surfaces / "lab_modifiers.py"),
                title="Modifiers",
                icon=":material/tune:",
                url_path="lab-modifiers",
            ),
        ],
    },
    position="top" if _mobile else "sidebar",
)

with st.sidebar:
    render_locked_shelf()

# Close any offer-detail dialog left open on a previous surface (detail_stack is
# global session state and would otherwise re-open on the next dialog-owning page).
drop_detail_on_page_change(st.session_state, pg.url_path)

if _mobile:
    page = st.container()
    # Drawn before the page runs: a page may call st.stop(), which ends this script too.
    render_slip_dock()
    with page:
        pg.run()
else:
    pg.run()
