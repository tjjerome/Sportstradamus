"""The page-hero header: the mockups' `.head` block (celestial kicker + title + timestamp)."""

import html

import streamlit as st

from sportstradamus.dashboard.narrative import script_label
from sportstradamus.dashboard.theme import GRAY
from sportstradamus.dashboard.viewport import is_mobile


def page_hero(kicker: str, title: str, updated: str | None = None) -> None:
    """Render a surface header: gold Cinzel kicker, plain display title, quiet updated line.

    The kicker is the only celestial (gold) element; the title stays broadcast-sober sans
    (the Cormorant `.celestial-headline` is reserved for prophecy lines). ``updated`` is a
    bare timestamp with no label text (the dashboard timestamp-line rule).
    """
    updated_html = f'<div class="hero-updated">{updated}</div>' if updated else ""
    st.html(
        '<div class="page-hero">'
        f'<div class="celestial-kicker">◈ {kicker}</div>'
        f'<h1 class="hero-title">{title}</h1>'
        f"{updated_html}</div>"
    )


def desk_only_notice() -> None:
    """Caption for a surface that keeps its desktop layout on phone (Phase M spec §2.3).

    Call right after :func:`page_hero` on the Lab pages and Receipts — the surfaces
    Phase M left desktop-only (Board, Games, Tonight adapt instead, so they don't call
    this).
    """
    if is_mobile():
        st.caption("Best at a desk — this page keeps its desktop layout.")


def kicker_stat(label: str, value: str, *, title: str = "", mono: bool = True) -> str:
    """One Cinzel-kicker stat span: a small-caps label over its value.

    Numeric values stay Plex Mono; ``mono=False`` rides the Spectral body serif instead, for a
    word value like the game shape that reads as prose, not a figure.
    """
    attr = f' title="{title}"' if title else ""
    value_font = "'IBM Plex Mono',monospace" if mono else "'Spectral',Georgia,serif"
    return (
        f"<span{attr}><div style=\"font-family:'Cinzel',serif;font-size:9px;"
        f'letter-spacing:.14em;text-transform:uppercase;color:{GRAY}">{label}</div>'
        f'<div style="font-family:{value_font};font-size:16px;'
        f'font-weight:600;margin-top:1px">{html.escape(value)}</div></span>'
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
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px 22px;margin:6px 0 8px">{stats}</div>'
