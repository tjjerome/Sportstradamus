"""Pin the DESIGN.md design system: committed visual identity, no AI-generated tells.

The dashboard's visual identity is FIXED in ``.streamlit/config.toml`` and documented in
``DESIGN.md``. This gate fails if the tokens drift back toward the Streamlit defaults that read
as "AI-generated" — the default red ``#FF4B4B``, an overused font (Inter/Roboto/Arial/...), a
purple/violet gradient, ``st.balloons``/``st.snow``, or emoji used as iconography in the
dashboard sources. The live, non-blocking counterpart is ``.claude/hooks/design-lint.py``.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "sportstradamus"
_CONFIG = _REPO / ".streamlit" / "config.toml"

# Kept in lockstep with .claude/hooks/design-lint.py. Excludes arrows (U+2190-21FF),
# technical (U+2300-23FF) and CJK punctuation (U+3000-303F): ↑ ↓ → ⇒ are legitimate
# stat-direction glyphs, not the emoji-as-icon tell.
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U00002b00-\U00002bff"
    "\U0000fe00-\U0000fe0f\U0001f1e6-\U0001f1ff]"
)
_BANNED_FONT = re.compile(r"\b(Inter|Roboto|Arial|Helvetica|Open Sans|Lato)\b")
_DEFAULT_RED = re.compile(r"#ff4b4b", re.IGNORECASE)
_PURPLE_GRADIENT = re.compile(
    r"(?:linear|radial|conic)-gradient[^;)]*?(?:purple|violet|"
    r"#(?:6366f1|8b5cf6|7c3aed|a855f7|635bff|9333ea|6d28d9))",
    re.IGNORECASE,
)
_PARTY = re.compile(r"st\.(balloons|snow)\s*\(")


def _theme() -> dict:
    with _CONFIG.open("rb") as fh:
        return tomllib.load(fh)["theme"]


def _stylesheets() -> dict[str, str]:
    """Every stylesheet the dashboard ships: ``theme.APP_CSS`` and each JS component's own."""
    from sportstradamus.dashboard import theme

    sheets = {"theme.APP_CSS": theme.APP_CSS}
    for page in sorted((_SRC / "dashboard/components").glob("*_component/build/index.html")):
        style = re.search(r"<style>(.*?)</style>", page.read_text(encoding="utf-8"), re.S)
        assert style is not None, page
        sheets[page.parent.parent.name] = style.group(1)
    return sheets


def _css_rules(css: str, media: str = "") -> Iterator[tuple[str, str, str]]:
    """``(media query, selector, declarations)`` per style rule; ``@keyframes`` are skipped."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    pos = 0
    while (opened := css.find("{", pos)) != -1:
        # An @import ahead of the first rule ends in ";" and is no part of its selector.
        prelude = css[pos:opened].rsplit(";", 1)[-1].strip()
        depth, end = 1, opened + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(css[end], 0)
            end += 1
        body = css[opened + 1 : end - 1]
        if prelude.startswith("@media"):
            yield from _css_rules(body, prelude)
        elif not prelude.startswith("@"):
            yield media, " ".join(prelude.split()), body
        pos = end


def _dashboard_files() -> list[Path]:
    files = sorted((_SRC / "dashboard").rglob("*.py"))
    return [f for f in files if f.name != "__init__.py"]


def test_config_toml_carries_fixed_identity() -> None:
    t = _theme()
    assert t["base"] == "dark"
    assert t["primaryColor"] == "#2E6BE6"
    assert _DEFAULT_RED.search(t["primaryColor"]) is None, "primary reverted to Streamlit red"
    assert "Spectral" in t["font"]
    assert len(t["chartSequentialColors"]) == 10, "sequential ramp must be exactly 10 colors"
    for key in ("font", "headingFont", "codeFont"):
        assert _BANNED_FONT.search(t[key]) is None, f"{key} uses an overused font"


def test_the_toolbar_is_the_viewers() -> None:
    """Streamlit's developer toolbar put a "Deploy" button on every page of a dashboard that
    deploys by a git push."""
    with _CONFIG.open("rb") as fh:
        assert tomllib.load(fh)["client"]["toolbarMode"] == "viewer"


def test_diverging_ramp_mirrors_config() -> None:
    """theme.DIVERGING_COLORS is the non-Streamlit mirror of config.toml chartDivergingColors.

    Runtime grid code (components/grid.py) bakes the diverging heatmap ramp from
    theme.DIVERGING_COLORS without a TOML read, so it must stay byte-equal to the config.
    """
    from sportstradamus.dashboard.theme import DIVERGING_COLORS

    assert _theme()["chartDivergingColors"] == DIVERGING_COLORS, (
        "dashboard/theme.DIVERGING_COLORS drifted from config.toml chartDivergingColors"
    )


# DESIGN.md §6: the sanctioned faces and nothing else, so no named system font as a fallback.
_SANCTIONED_FACES = {"Spectral", "Cinzel", "Cormorant Garamond", "IBM Plex Mono"}
_GENERIC_FACES = {"serif", "monospace", "inherit"}


def test_stylesheets_and_component_pages_name_only_the_sanctioned_faces() -> None:
    """The constellation's hover card was set in IBM Plex Sans over a system-ui fallback: a
    face outside the set, in an iframe the config.toml fonts never reach."""
    pages = sorted((_SRC / "dashboard/components").glob("*_component/build/index.html"))
    sources = _stylesheets() | {
        f"{page.parent.parent.name} page": page.read_text(encoding="utf-8") for page in pages
    }
    for name, text in sources.items():
        values = re.findall(r"font-family\s*:\s*([^;}]+)", text)
        values += re.findall(r'font-family="([^"]+)"', text)
        named = {
            face.strip(" '\"\n")
            for value in values
            for face in value.replace("!important", "").split(",")
        }
        loaded = {
            family.split(":")[0].replace("+", " ")
            for family in re.findall(r"family=([^&'\"]+)", text)
        }
        assert named <= _SANCTIONED_FACES | _GENERIC_FACES, f"{name}: {sorted(named)}"
        assert loaded <= _SANCTIONED_FACES, f"{name}: {sorted(loaded)}"


# DESIGN.md §2: a custom gap stays on a 4 / 8 / 12 / 16 / 24 step.
_SPACING_STEPS = {0, 4, 8, 12, 16, 24}
_SPACED = re.compile(
    r"(?<![\w-])(?:(?:margin|padding)(?:-\w+)?|(?:row-|column-)?gap)\s*:\s*([^;}\"]+)"
)


def test_custom_gaps_stay_on_the_spacing_scale() -> None:
    """Margins, paddings and gaps ran off the scale all over the theme and the components
    (15px 17px on a Tonight card, a 34px gap in the stat strip, 1 to 3px nudges)."""
    from sportstradamus.dashboard.components import hero

    spaced = {
        f"{name}: {selector}": body
        for name, css in _stylesheets().items()
        for _, selector, body in _css_rules(css)
    }
    spaced["hero.script_stats"] = hero.script_stats("Chance", 0.6, "", "", 0.0, 0.0)
    for where, text in spaced.items():
        for value in _SPACED.findall(text):
            for step in re.findall(r"([\d.]+)px", value):
                assert float(step) in _SPACING_STEPS, f"{where} {value}"


# The smallest a Cinzel label is set: small caps on wide tracking stop reading under it.
_CINZEL_FLOOR_PX = 11


def test_no_cinzel_label_is_set_under_eleven_pixels() -> None:
    """Kickers, stat labels and the components' dial labels ran from 9 to 10.5px. A selector
    set in Cinzel holds the floor in every rule that sizes it, the phone block's included."""
    from sportstradamus.dashboard.components import hero

    sizes = r"font-size\s*:\s*([\d.]+)px"
    for name, css in _stylesheets().items():
        rules = list(_css_rules(css))
        cinzel = {selector for _, selector, body in rules if "Cinzel" in body}
        for _, selector, body in rules:
            if selector in cinzel:
                for size in re.findall(sizes, body):
                    assert float(size) >= _CINZEL_FLOOR_PX, f"{name}: {selector} at {size}px"
    label = hero.kicker_stat("Total", "231.6").split("</div>")[0]
    assert "Cinzel" in label
    assert [float(size) for size in re.findall(sizes, label)] == [_CINZEL_FLOOR_PX]


def test_design_md_present_with_rules() -> None:
    text = (_REPO / "DESIGN.md").read_text(encoding="utf-8")
    for needle in ("Design tokens (FIXED", "## 6. NEVER", "FIXED vs FLEXIBLE"):
        assert needle in text, f"DESIGN.md missing section: {needle!r}"


def test_design_md_celestial_layer() -> None:
    """The approved celestial amendment: gold token, display-only faces, ambient-art rules."""
    text = (_REPO / "DESIGN.md").read_text(encoding="utf-8")
    for needle in (
        "#C9A227",
        "Cinzel",
        "Cormorant Garamond",
        "Never for data, numerals",
        "no AI-generated images",
        "constellation",
    ):
        assert needle in text, f"DESIGN.md missing celestial-layer rule: {needle!r}"
    theme_py = _SRC / "dashboard" / "theme.py"
    assert "#C9A227" in theme_py.read_text(encoding="utf-8"), (
        "dashboard/theme.py gold constant drifted from DESIGN.md #C9A227"
    )


def test_no_emoji_in_dashboard_sources() -> None:
    offenders = []
    for path in _dashboard_files():
        if _EMOJI.search(path.name):
            offenders.append(f"{path.name} (filename)")
        if _EMOJI.search(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.name} (contents)")
    assert not offenders, (
        "Emoji used as iconography in dashboard sources — use Material Symbols "
        f"(:material/icon:) or semantic colored text instead. Offenders: {offenders}"
    )


def test_no_default_red_or_party_effects() -> None:
    offenders = []
    for path in [*_dashboard_files(), _CONFIG]:
        text = path.read_text(encoding="utf-8")
        if _DEFAULT_RED.search(text):
            offenders.append(f"{path.name}: default red #FF4B4B")
        if _PARTY.search(text):
            offenders.append(f"{path.name}: st.balloons/st.snow")
        if _PURPLE_GRADIENT.search(text):
            offenders.append(f"{path.name}: purple/violet gradient")
    assert not offenders, f"DESIGN.md NEVER rules violated: {offenders}"


def test_design_lint_hook_registered() -> None:
    settings = json.loads((_REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    commands = [
        h.get("command", "")
        for block in settings["hooks"]["PostToolUse"]
        for h in block.get("hooks", [])
    ]
    assert any("design-lint.py" in c for c in commands), (
        "design-lint.py hook is not registered in .claude/settings.json PostToolUse"
    )


# Off-token chart hexes: the pre-token-system placeholder colors (plain Bootstrap-ish
# green/red/orange) and Plotly's built-in RdYlGn diverging scale — both bypass
# theme.GREEN/RED/ORANGE/DIVERGING_COLORS and drift from config.toml on a palette change.
_BANNED_CHART_COLORS = ("#2ecc71", "#e74c3c", "#f39c12", "RdYlGn")


def test_no_off_token_chart_colors() -> None:
    offenders = [
        f"{path.name}: {banned}"
        for path in _dashboard_files()
        for banned in _BANNED_CHART_COLORS
        if banned.lower() in path.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, f"Off-token chart colors bypass theme.py: {offenders}"


def test_semantic_colors_mirror_config() -> None:
    """theme.GREEN/RED/ORANGE are the non-Streamlit mirror of config.toml's semantic palette.

    Runtime chart code (lab_diagnostics_charts.py etc.) bakes these from theme.py without a
    TOML read, so they must stay byte-equal to the config — same pattern as
    test_diverging_ramp_mirrors_config above.
    """
    from sportstradamus.dashboard import theme

    t = _theme()
    assert t["greenColor"] == theme.GREEN, "theme.GREEN drifted from config.toml greenColor"
    assert t["redColor"] == theme.RED, "theme.RED drifted from config.toml redColor"
    assert t["orangeColor"] == theme.ORANGE, "theme.ORANGE drifted from config.toml orangeColor"


def _tokens() -> dict[str, str]:
    """The colour tokens by the short names the JS components' CSS variables use."""
    from sportstradamus.dashboard import theme

    t = _theme()
    return {
        "bg": t["backgroundColor"],
        "surface": t["secondaryBackgroundColor"],
        "border": t["borderColor"],
        "text": t["textColor"],
        "gray": t["grayColor"],
        "primary": t["primaryColor"],
        "green": t["greenColor"],
        "red": t["redColor"],
        "orange": t["orangeColor"],
        "gold": theme.GOLD,
        "redtext": theme.RED_TEXT,
    }


def test_neutral_colors_mirror_config() -> None:
    """theme's background, surface, primary, text, border and gray are config.toml's, like the semantic
    three above: glyphs and chart code reach them from theme.py without a TOML read."""
    from sportstradamus.dashboard import theme

    tokens = _tokens()
    mirrored = {
        "bg": theme.BACKGROUND,
        "surface": theme.SURFACE,
        "primary": theme.PRIMARY,
        "text": theme.TEXT,
        "border": theme.BORDER,
        "gray": theme.GRAY,
    }
    assert mirrored == {name: tokens[name] for name in mirrored}


def test_glyphs_and_component_pages_reach_tokens_by_name() -> None:
    """A token's hex is spelled once: in theme.py for Python, and in a component page's
    ``:root`` block (an iframe can't read config.toml), which must mirror the token it names."""
    tokens = _tokens()
    glyphs = (_SRC / "dashboard/components/glyphs.py").read_text(encoding="utf-8")
    for name, value in tokens.items():
        assert value.lower() not in glyphs.lower(), f"glyphs.py spells {name} as {value}"
    for page in sorted((_SRC / "dashboard/components").glob("*_component/build/index.html")):
        markup = page.read_text(encoding="utf-8")
        root = re.search(r":root\s*\{(.*?)\}", markup, re.S)
        assert root is not None, page
        for name, value in re.findall(r"--(\w+):\s*(#[0-9a-fA-F]{6})", root.group(1)):
            assert value.upper() == tokens[name], f"{page}: --{name} drifted from the token"
        rest = markup.replace(root.group(0), "").lower()
        for name, value in tokens.items():
            assert value.lower() not in rest, f"{page} spells {name} as {value}"


def test_the_line_slider_draws_its_marks_in_the_text_token() -> None:
    """The offer's Model tab drew the app line, its knob and label, the projection and the
    boost notch in pure white, brighter than any text beside them and no token."""
    sheet = _stylesheets()["line_slider_component"]
    assert not re.search(r"#fff(?:fff)?\b", sheet, re.I)
    rules = {selector: body for _, selector, body in _css_rules(sheet)}
    for selector, paint in (
        ("#chart .app-line", "stroke"),
        ("#chart .knob", "fill"),
        ("#chart .knob-label", "fill"),
        ("#chart .proj", "fill"),
        (".gauge .notch", "stroke"),
    ):
        assert f"{paint}: var(--text);" in rules[selector], selector


# WCAG 2.2 AA: body text, and a mark or control edge that has to be told from its ground.
_TEXT_CONTRAST = 4.5
_MARK_CONTRAST = 3.0
# Every (foreground, ground, floor) token pair the dashboard draws that clears its floor. Two it
# draws do not, and the tokens are FIXED: a face disc's gray initials on the border token, and
# the border token as a control's edge. Red on the surface clears only the mark floor, so small
# red text on a panel is set in the lighter ``RED_TEXT`` token.
_CONTRAST_PAIRS = (
    *(
        (ink, ground, _TEXT_CONTRAST)
        for ink in ("text", "gray", "gold", "green", "orange", "link", "redtext")
        for ground in ("bg", "surface")
    ),
    ("red", "bg", _TEXT_CONTRAST),
    ("red", "surface", _MARK_CONTRAST),
    ("button", "primary", _TEXT_CONTRAST),
    # A selected segment or tag: gold on its own 13% wash (theme.APP_CSS).
    ("gold", "gold wash on bg", _TEXT_CONTRAST),
    ("gold", "gold wash on surface", _TEXT_CONTRAST),
    ("primary", "bg", _MARK_CONTRAST),
    ("primary", "surface", _MARK_CONTRAST),
)
_SELECTED_WASH = 0.13


def _rgb(color: str) -> list[float]:
    return [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def _contrast(ink: list[float], ground: list[float]) -> float:
    """The WCAG contrast ratio of two sRGB colours."""

    def luminance(rgb: list[float]) -> float:
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    dark, light = sorted((luminance(ink), luminance(ground)))
    return (light + 0.05) / (dark + 0.05)


def test_token_pairs_in_use_clear_wcag_aa() -> None:
    """DESIGN.md §8: the dark tokens clear AA, computed here so a palette edit can't lose it."""
    from sportstradamus.dashboard import theme

    assert f"background:rgba(201,162,39,{_SELECTED_WASH:.2f}".replace("0.", ".") in theme.APP_CSS
    colors = {name: _rgb(value) for name, value in _tokens().items()}
    colors["link"] = _rgb(_theme()["linkColor"])
    colors["button"] = _rgb("#FFFFFF")  # Streamlit's primary-button text, and .cst-btn's
    for ground in ("bg", "surface"):
        colors[f"gold wash on {ground}"] = [
            gold * _SELECTED_WASH + under * (1 - _SELECTED_WASH)
            for gold, under in zip(colors["gold"], colors[ground], strict=True)
        ]
    for ink, ground, floor in _CONTRAST_PAIRS:
        ratio = _contrast(colors[ink], colors[ground])
        assert ratio >= floor, f"{ink} on {ground} is {ratio:.2f}:1, under {floor}:1"


def test_small_red_text_on_a_panel_is_the_red_text_token() -> None:
    """Red on the surface is 4.31:1, under AA for text: the Tonight card's ten-pixel "locks
    soon" kicker sits on the card's panel, so it takes the lighter red."""
    from sportstradamus.dashboard import theme

    urgent = [body for _, selector, body in _css_rules(theme.APP_CSS) if "tc-urgent" in selector]
    assert urgent == [f"color:{theme.RED_TEXT}"]
    # The floating slip is a surface panel, and its Under letter shrinks with the window.
    floated = (_SRC / "dashboard/components/slip_float_component/build/main.js").read_text()
    assert 'token(leg.side === "O" ? "--green" : "--redtext")' in floated


def test_card_edges_are_the_border_token() -> None:
    """Tonight's cards and the phone Board's wore the mockup's purple ``#3a3450``, a colour
    DESIGN.md §2 does not hold. A bordered container takes ``borderColor`` from config.toml on
    its own, so the Board's cards need no rule for it."""
    from sportstradamus.dashboard import theme

    rules = {selector: body for media, selector, body in _css_rules(theme.APP_CSS) if not media}
    assert f"border:1px solid {theme.BORDER};" in rules[".tonight-card"]
    tiles = '[class*="st-key-offer_tile_"],[class*="st-key-offer_card_corr_"]'
    assert "border" not in rules[tiles]
    assert "#3a3450" not in theme.APP_CSS.lower()


def test_sequential_ramp_mirrors_config() -> None:
    """theme.SEQUENTIAL_COLORS is the non-Streamlit mirror of config.toml chartSequentialColors."""
    from sportstradamus.dashboard.theme import SEQUENTIAL_COLORS

    assert _theme()["chartSequentialColors"] == SEQUENTIAL_COLORS, (
        "dashboard/theme.SEQUENTIAL_COLORS drifted from config.toml chartSequentialColors"
    )


def test_plotly_template_registered_with_categorical_colorway() -> None:
    """register_plotly_template() must set the default template with config's categorical colorway."""
    from sportstradamus.dashboard import theme

    theme.register_plotly_template()

    import plotly.io as pio

    assert pio.templates.default == "sportstradamus"
    template = pio.templates["sportstradamus"]
    assert list(template.layout.colorway) == _theme()["chartCategoricalColors"]


def test_mobile_media_block_present_and_resolved() -> None:
    """Phase M: theme.APP_CSS carries exactly one mobile media block, keyed to
    MOBILE_MAX_PX, with every template sentinel resolved."""
    from sportstradamus.dashboard import theme

    assert theme.MOBILE_MAX_PX == 767
    assert f"@media (max-width: {theme.MOBILE_MAX_PX}px)" in theme.APP_CSS
    assert "__MOBILE_MAX__" not in theme.APP_CSS
    assert "__STARFIELD_DUST__" not in theme.APP_CSS


_MOVES = re.compile(r"(?<![\w-])(transition|animation(?:-name)?)\s*:\s*(?!none)")


def test_every_transition_and_animation_waits_on_reduced_motion() -> None:
    """A transition or animation is declared for a reader who has not asked for less motion,
    or the sheet switches that property off for one who has (the astrolabe's blanket rule)."""
    for name, css in _stylesheets().items():
        rules = list(_css_rules(css))
        switched_off = {
            prop
            for media, selector, body in rules
            if "prefers-reduced-motion: reduce" in media and selector == "*"
            for prop in re.findall(r"(transition|animation)\s*:\s*none", body)
        }
        for media, selector, body in rules:
            moving = _MOVES.search(body)
            if moving is None or "prefers-reduced-motion: no-preference" in media:
                continue
            assert moving.group(1).split("-")[0] in switched_off, f"{name}: {selector}"


# DESIGN.md §3: a twinkle accent may pass the 0.20 static ceiling, up to this peak.
_TWINKLE_PEAK = 0.70


def test_no_twinkle_peaks_above_the_ambient_cap() -> None:
    """The astrolabe's four sparkles carry the starfield's twinkle and peaked at 0.8."""
    twinkles = {
        name: re.search(r"@keyframes tw\s*\{(.*?\})\s*\}", css, re.S)
        for name, css in _stylesheets().items()
    }
    assert {name for name, frames in twinkles.items() if frames} == {
        "theme.APP_CSS",
        "astrolabe_component",
    }
    for name, frames in twinkles.items():
        if frames:
            peaks = [float(peak) for peak in re.findall(r"opacity:\s*([\d.]+)", frames.group(1))]
            assert max(peaks) <= _TWINKLE_PEAK, name


# Focusable controls whose frame clips at its own edge (an iframe body or a container with
# overflow hidden), so a ring drawn outside the control would be cut off.
_CLIPPED_CONTROLS = {
    "constellation_component": "#chart:focus-visible",
    "line_slider_component": ".rung:focus-visible",
    "slip_float_component": ".app:focus-visible",
}


def test_no_stylesheet_hides_keyboard_focus() -> None:
    """``outline: none`` stands only where the sheet marks focus on a part of that element
    instead, and a control in a clipping frame draws its ring inside its own box."""
    sheets = {name: list(_css_rules(css)) for name, css in _stylesheets().items()}
    for name, rules in sheets.items():
        selectors = [selector for _, selector, _ in rules]
        for _, selector, body in rules:
            if re.search(r"outline\s*:\s*none", body):
                assert any(other.startswith(selector + " ") for other in selectors), (
                    f"{name}: {selector} hides focus and marks it nowhere"
                )
    for name, control in _CLIPPED_CONTROLS.items():
        (body,) = [body for _, selector, body in sheets[name] if selector == control]
        assert re.search(r"outline\s*:\s*\d+px solid var\(--\w+\)", body), control
        assert re.search(r"outline-offset\s*:\s*-\d+px", body), control


# The Streamlit call that renders each widget theme.APP_CSS styles by its data-testid. A hook
# with no entry is one every page has (the app container, a layout wrapper).
_WIDGET_CALLS = {
    "stMetric": (".metric(",),
    "stDataFrame": (".dataframe(",),
    "stDialog": ("st.dialog(",),
    "stTab": (".tabs(",),
    "stRadioOption": (".radio(",),
    "stCheckbox": (".checkbox(", ".toggle("),
    "stMultiSelectTagsContainer": (".multiselect(",),
    "stNumberInput": (".number_input(",),
}


def test_app_css_styles_no_widget_the_dashboard_never_renders() -> None:
    """A rule for a widget no page calls is dead: the ``st.metric`` type rules outlived the
    last metric row, which ``hero.stat_strip`` replaced."""
    from sportstradamus.dashboard import theme

    source = "".join(path.read_text(encoding="utf-8") for path in _dashboard_files())
    for hook in sorted(set(re.findall(r'data-testid="(\w+)"', theme.APP_CSS))):
        for widget, calls in _WIDGET_CALLS.items():
            if hook.startswith(widget):
                assert any(call in source for call in calls), f"{hook}: no page renders it"


def test_number_inputs_type_in_plex_mono() -> None:
    """DESIGN.md §6: a numeral is never set in the body serif, which config.toml's one body
    font gives every widget; the bankroll and the quote fields are numerals alone."""
    import streamlit

    from sportstradamus.dashboard import theme

    hook = 'input[data-testid="stNumberInputField"]'
    bodies = [body for _, selector, body in _css_rules(theme.APP_CSS) if selector == hook]
    assert bodies == ["font-family:'IBM Plex Mono',monospace"]
    scripts = (Path(streamlit.__file__).parent / "static").rglob("*.js")
    assert any("stNumberInputField" in path.read_text(encoding="utf-8") for path in scripts)


def test_component_pages_declare_no_token_they_never_read() -> None:
    """Each JS component restates the tokens it needs as CSS variables (its iframe can't read
    config.toml); one that nothing reads is a mirror kept for nothing."""
    for page in sorted((_SRC / "dashboard/components").glob("*_component/build/index.html")):
        markup = page.read_text(encoding="utf-8")
        script = (page.parent / "main.js").read_text(encoding="utf-8")
        root = re.search(r":root\s*\{(.*?)\}", markup, re.S)
        assert root is not None, page
        for token in re.findall(r"(--[\w-]+)\s*:", root.group(1)):
            assert f"var({token})" in markup or f'"{token}"' in script, f"{page}: {token}"


# The gold selected-state rules in theme.APP_CSS ride Streamlit-internal hooks (testids,
# react-aria classes and data attributes). A Streamlit bump that renames one leaves its rule
# dead with no error -- the 1.58 segmented_controlActive testid vanished that way and every
# selected segment went blue -- so each hook must exist in the installed frontend bundle.
_SELECTED_STATE_HOOKS = (
    "stMultiSelectTagsContainer",
    "react-aria-SelectionIndicator",
    "stRadioOption",
    "stCheckbox",
    "data-variant",
    "segmented_control",
    "data-tag",
)


def test_selected_state_selectors_exist_in_streamlit_bundle() -> None:
    import streamlit

    from sportstradamus.dashboard import theme

    bundle = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in (Path(streamlit.__file__).parent / "static").rglob("*.js")
    )
    for hook in _SELECTED_STATE_HOOKS:
        assert hook in theme.APP_CSS, hook
        assert hook in bundle, f"Streamlit no longer emits {hook}: re-probe the gold rule"
