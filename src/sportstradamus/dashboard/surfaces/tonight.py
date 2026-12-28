"""Tonight — game-card slate showing today's offers grouped by game."""

import html

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from sportstradamus.dashboard.components.deep_dive import omen_ring
from sportstradamus.dashboard.components.glyphs import countdown_mark, game_shape_glyph
from sportstradamus.dashboard.components.hero import empty_mark, page_hero
from sportstradamus.dashboard.data import (
    format_ts,
    load_current_game_context,
    load_current_game_stories,
    load_current_meta,
    load_current_offers,
    load_current_parlays,
    sport_filtered,
)
from sportstradamus.dashboard.lenses import price_board
from sportstradamus.dashboard.narrative import (
    SHAPE_DISPLAY,
    SHAPE_HELP,
    context_strip,
    game_headline,
    game_label,
    home_away,
)
from sportstradamus.dashboard.theme import GOLD, TONIGHT_CARD_HAS_ART

# Card-side glyph is the largest mark on the card; it carries the game shape alone, its name
# on hover.
_CARD_GLYPH_SIZE = 58
# The best-EV ring in a card's foot, sized to sit on the mono numeral's line.
_EV_RING_PX = 22

# A game tipping off within this many minutes is "urgent" — it rises to the top of the
# slate and its kicker turns red. Needs the Commence tip-off timestamp on the offers;
# absent it (older snapshots, Sleeper), every game reads as non-urgent.
_URGENT_MINUTES = 60

# A card is a keyed container holding its markup and one real button stretched over it, so a
# click opens Games in the running session (a markup link reloads the page and starts a new
# one, losing the slip). The button is transparent; the card under it keeps the hover look
# theme.py gives a hovered card, restated here because the pointer now rests on the button, and
# shows keyboard focus as a ring. The 12px inset is the card's own margin.
# theme.py exports no constant for the primary token (config.toml's primaryColor), the colour
# every other button's focus ring takes from the theme.
_FOCUS_RING = "#2E6BE6"
_CARD_CSS = f"""
<style>
[class*="st-key-tonight_card_"]{{position:relative}}
[class*="st-key-tonight_go_"]{{position:absolute !important;inset:12px 0;width:auto !important;
  z-index:1}}
[class*="st-key-tonight_go_"] button{{position:absolute;inset:0;width:100%;height:100%;opacity:0}}
[class*="st-key-tonight_card_"]:has(button:hover) .tonight-card:not(.muted){{border-color:{GOLD}}}
[class*="st-key-tonight_card_"]:has(button:hover) .tc-viewcue{{transform:translateX(3px)}}
[class*="st-key-tonight_card_"]:has(button:focus-visible) .tonight-card{{
  outline:2px solid {_FOCUS_RING};outline-offset:2px}}
</style>
"""

# Each card shows the next horizontal slice of the ambient_tonight image: theme.py scales
# it to the column width and tiles it downward, and this script shifts every card's image
# layer up by the heights of the cards above it, so the slices abut and the sky loops once
# the column outruns the image. Card heights depend on wrapped prose and the viewport, so
# the offsets are measured in the browser rather than computed here. The observers are
# created in the parent window so they outlive this iframe across Streamlit reruns; a
# reload disconnects the previous pair first.
_SLICE_SCRIPT = """
<script>
(() => {
  const top = window.parent;
  const doc = top.document;
  const cards = () => doc.querySelectorAll(".tonight-card");
  const layout = () => {
    let offset = 0;
    for (const card of cards()) {
      card.style.backgroundPosition = `0 0, 0 ${-offset}px`;
      offset += card.clientHeight;
    }
  };
  const sizes = new top.ResizeObserver(layout);
  const watch = () => {
    cards().forEach((card) => sizes.observe(card));
    layout();
  };
  (top.__tonightSlice || []).forEach((observer) => observer.disconnect());
  const churn = new top.MutationObserver(watch);
  churn.observe(doc.body, { childList: true, subtree: true });
  top.__tonightSlice = [sizes, churn];
  watch();
})();
</script>
"""


meta = load_current_meta()
generated = format_ts(meta.get("generated_at", "no run on record"))
page_hero("TONIGHT'S SLATE", generated)

offers = sport_filtered(load_current_offers())
parlays = load_current_parlays()
stories = load_current_game_stories()
game_context = load_current_game_context()

if offers.empty:
    empty_mark("No offers yet")
    st.stop()

# A card reads its game's main lines, priced as the Board prices them.
offers = price_board(offers.loc[offers["Main Line"]])

# A game card reads the board's picks in its game. Their Star prominence is read against
# the league's own slate max, so a league with no depth term (MLB tops out at 2.0) competes
# on equal footing with one that has it.
picked = offers["Pick"]
league_star_max = offers.loc[picked].groupby("League")["Star"].max()

now = pd.Timestamp.now(tz="UTC")
cards = []
# Grouped on the canonical Game key (not Team/Opponent) so a matchup's two per-team orderings
# collapse to one card.
for (league, date_raw, game), group in offers.groupby(["League", "Date", "Game"], sort=False):
    home, away = home_away(group)

    # Picks dedupe to distinct Player/Market/Bet across books and alt-lines.
    picks = group.loc[picked[group.index]]
    n_picks = picks.drop_duplicates(["Player", "Market", "Bet"]).shape[0]
    star = picks["Star"].max() / league_star_max[league] if not picks.empty else 0.0
    strip = context_strip(game_context, league=league, game=game, date=date_raw)
    # Commence is the full tip-off timestamp threaded from the scrapers; absent it (older
    # snapshots, Sleeper offers) minutes-to-tip is inf, so the game reads as non-urgent.
    commence = pd.to_datetime(group["Commence"].iloc[0], utc=True, errors="coerce")
    minutes = (commence - now).total_seconds() / 60 if pd.notna(commence) else float("inf")
    best = group["EV"].idxmax() if group["EV"].notna().any() else None
    cards.append(
        {
            "league": league,
            "home": home,
            "away": away,
            "date": date_raw,
            "picks": n_picks,
            "star": star,
            "offer_count": len(group),
            "top_ev": group["EV"].max(),
            "top_win": group.at[best, "Fit Prob"] if best is not None else float("nan"),
            "headline": game_headline(stories, parlays, league=league, game=game, date=date_raw),
            "shape": strip["shape"] if strip else "",
            "minutes": minutes,
            "urgent": 0 < minutes < _URGENT_MINUTES,
        }
    )

# Games tipping off within the hour rise to the top; within a tier the brightest star
# leads, then the most picks, soonest tip-off as the tiebreak.
cards.sort(key=lambda c: (0 if c["urgent"] else 1, -c["star"], -c["picks"], c["minutes"]))

st.html(_CARD_CSS)
for c in cards:
    league, home, away = c["league"], c["home"], c["away"]
    n_picks, offer_count, top_ev = c["picks"], c["offer_count"], c["top_ev"]
    shape, minutes = c["shape"], c["minutes"]
    # A game with no context row has no shape at all, which is the clouded reading too.
    shape_name = SHAPE_DISPLAY.get(shape, SHAPE_DISPLAY["even"])

    # A pick lights the card; a game without one drops to the muted state. The prophecy is
    # the oracle voice, the story headline; a game with none shows no line at all.
    card_class = "tonight-card" if n_picks else "tonight-card muted"
    ev_text = f"{top_ev:.2f}" if pd.notna(top_ev) else "—"
    ev_mark = (
        f'<span class="tc-ev" title="Best EV in the game">'
        f"{omen_ring(top_ev, c['top_win'], _EV_RING_PX)}{ev_text}</span>"
    )
    prophecy = (
        f'<div class="tc-prophecy">“{html.escape(c["headline"])}”</div>' if c["headline"] else ""
    )
    countdown = countdown_mark(minutes) if minutes != float("inf") else ""
    league_esc = html.escape(league)
    kicker = f"{league_esc} &nbsp;·&nbsp; {countdown}" if countdown else league_esc
    kicker_cls = "tc-kicker tc-urgent" if c["urgent"] else "tc-kicker"
    shape_title = html.escape(f"{shape_name}: {SHAPE_HELP}", quote=True)
    home_esc, away_esc = html.escape(home), html.escape(away)
    card = (
        f'<div class="{card_class}">'
        f'<div class="tc-main"><div class="{kicker_cls}">{kicker}</div>'
        f'<div class="tc-matchup">{home_esc} <span class="tc-vs">vs</span> {away_esc}</div>'
        f"{prophecy}"
        f'<div class="tc-foot">{ev_mark}'
        f'<span class="tc-meta" title="{n_picks} picks · {offer_count} offers">'
        f"◈ <b>{n_picks}</b></span>"
        f'<span class="tc-viewcue">→</span></div></div>'
        f'<div class="tc-side" title="{shape_title}" role="img" aria-label="{shape_title}">'
        f"{game_shape_glyph(shape, size=_CARD_GLYPH_SIZE)}</div></div>"
    )
    # The Games page selects a game by its picker label, which also keys the card: a click
    # stays with its game when a new snapshot reorders the slate.
    game = game_label(league, home, away, c["date"])
    with st.container(key=f"tonight_card_{game}"):
        st.markdown(card, unsafe_allow_html=True)
        if st.button(f"View {home} vs {away}", key=f"tonight_go_{game}"):
            st.session_state["nav_game"] = game
            st.switch_page("surfaces/games.py")

if TONIGHT_CARD_HAS_ART:
    components.html(_SLICE_SCRIPT, height=0)
