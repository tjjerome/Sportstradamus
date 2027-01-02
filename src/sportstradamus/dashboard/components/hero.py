"""Shared page chrome: the page hero, section kickers, stat strips and the eclipse empty mark."""

import html
from dataclasses import dataclass

import streamlit as st

from sportstradamus.dashboard.components.glyphs import ECLIPSE
from sportstradamus.dashboard.narrative import script_label
from sportstradamus.dashboard.theme import GRAY, GREEN, RED_TEXT
from sportstradamus.dashboard.viewport import is_mobile

# A hover title never shows on a phone or to a keyboard, so a mark that carries one is a tab
# stop: theme.APP_CSS prints the title under the mark that holds focus.
_NOTED = 'tabindex="0"'


def page_hero(kicker: str, updated: str | None = None) -> None:
    """Render a surface header: the gold Cinzel page name with a bare timestamp beside it.

    The nav already names the page, so the hero carries only its oracle name (DESIGN §3, show,
    don't label). ``updated`` is a bare timestamp with no label text (the timestamp-line rule).
    """
    updated_html = f'<span class="hero-updated">{updated}</span>' if updated else ""
    st.html(
        f'<div class="page-hero"><h1 class="hero-kicker">◈ {html.escape(kicker)}</h1>'
        f"{updated_html}</div>"
    )


def oracle_scroll(prose: str) -> str:
    """The oracle's prose on a gold rail, set apart from the broadcast numbers."""
    return (
        '<div class="oracle-scroll"><span class="oracle-mark">◈</span>'
        f"<p>{html.escape(prose)}</p></div>"
    )


def section(text: str, hint: str | None = None) -> None:
    """Render a section heading as a gold Cinzel kicker trailed by a fading gold rule.

    ``hint`` carries the longer wording (what the section used to say in a caption) as the
    heading's hover title, which a tap or a Tab onto the heading prints under it.
    """
    title = f' {_NOTED} title="{html.escape(hint, quote=True)}"' if hint else ""
    st.markdown(
        f'<div class="section-kicker" role="heading" aria-level="2"{title}>'
        f"◈ {html.escape(text)}</div>",
        unsafe_allow_html=True,
    )


def empty_mark(title: str) -> None:
    """A faint eclipse in place of an empty-state sentence; the sentence rides its hover title."""
    name = html.escape(title, quote=True)
    st.markdown(
        f'<div class="empty-mark" title="{name}" role="img" aria-label="{name}" {_NOTED}>'
        f"{ECLIPSE}</div>",
        unsafe_allow_html=True,
    )


def reading(text: str, marks: str = "") -> None:
    """A faint seal whose hover carries ``text``, a chart's reading, in place of a caption.

    ``marks`` is legend glyph HTML set beside the seal, each glyph titled with what it means.
    """
    name = html.escape(text, quote=True)
    st.markdown(
        f'<div class="reading" title="{name}" {_NOTED}>'
        f'<span class="reading-seal" role="img" aria-label="{name}">◈</span>{marks}</div>',
        unsafe_allow_html=True,
    )


def legend_mark(glyph: str, color: str, name: str) -> str:
    """One legend glyph for :func:`reading`, in ``color``, naming itself on hover."""
    named = html.escape(name, quote=True)
    return (
        f'<span style="color:{color}" title="{named}" role="img" aria-label="{named}" {_NOTED}>'
        f"{glyph}</span>"
    )


def tap_note(face: str, note: str) -> str:
    """``face`` as a disclosure that opens ``note`` under it, both HTML: the route to a mark's
    hover title by a tap, or by Enter on it. The browser's own marker is the cue.
    """
    return f"<details><summary>{face}</summary><div>{note}</div></details>"


@dataclass(frozen=True)
class Stat:
    """One cell of a :func:`stat_strip`.

    ``note`` is the small line under the value. With a ``good`` verdict it reads as a delta:
    green when ``good`` is true, red when false, with an arrow from the note's sign; without
    one it stays gray context. ``color`` tints the value itself.
    """

    label: str
    value: str
    note: str = ""
    good: bool | None = None
    title: str = ""
    color: str = ""


def _stat_html(stat: Stat) -> str:
    title = f' title="{html.escape(stat.title, quote=True)}" {_NOTED}' if stat.title else ""
    value_style = f' style="color:{stat.color}"' if stat.color else ""
    note = ""
    if stat.note:
        arrow, tone = "", GRAY
        if stat.good is not None:
            arrow = "▼ " if stat.note.lstrip().startswith(("-", "−")) else "▲ "
            tone = GREEN if stat.good else RED_TEXT
        note = f'<div class="stat-note" style="color:{tone}">{arrow}{html.escape(stat.note)}</div>'
    return (
        f'<span class="stat"{title}><div class="stat-label">{html.escape(stat.label)}</div>'
        f'<div class="stat-value"{value_style}>{html.escape(stat.value)}</div>{note}</span>'
    )


def stat_strip(stats: list[Stat]) -> None:
    """One row of kicker-labelled mono numerals: the sanctioned stand-in for st.metric rows."""
    cells = "".join(_stat_html(stat) for stat in stats)
    st.markdown(f'<div class="stat-strip">{cells}</div>', unsafe_allow_html=True)


def desk_only_notice() -> None:
    """Caption for a surface that keeps its desktop layout on phone (Phase M spec §2.3).

    Call right after :func:`page_hero` on the Lab pages and Receipts — the surfaces
    Phase M left desktop-only (Board, Games, Tonight adapt instead, so they don't call
    this).
    """
    if is_mobile():
        st.caption("Best on desktop.")


def kicker_stat(label: str, value: str) -> str:
    """One Cinzel-kicker stat span: a small-caps label over its Plex Mono value."""
    return (
        f"<span><div style=\"font-family:'Cinzel',serif;font-size:11px;"
        f'letter-spacing:.14em;text-transform:uppercase;color:{GRAY}">{label}</div>'
        f"<div style=\"font-family:'IBM Plex Mono',monospace;font-size:16px;"
        f'font-weight:600">{html.escape(value)}</div></span>'
    )


def script_stats(
    label: str, chance: float, script: str, team: str, mark: float, inside: float
) -> str:
    """The stat row beside a story: a simulated chance, and the same inside its best script.

    ``label`` names ``chance``; ``script``, ``team`` and ``mark`` are a script read's
    (``narrative.script_label``) and ``inside`` the chance within it. A read that names no
    script (``""``) shows the chance alone.
    """
    stats = kicker_stat(label, f"{chance:.0%}")
    if script:
        stats += kicker_stat(f"If {script_label(script, team, mark)}", f"{inside:.0%}")
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px 24px;margin:4px 0 8px">{stats}</div>'
