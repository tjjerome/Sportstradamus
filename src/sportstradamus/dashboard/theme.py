"""Non-Streamlit mirror of the dashboard design tokens (DESIGN.md §2)."""

import importlib.resources as pkg_resources
import json
import random
from functools import cache

import plotly.graph_objects as go
import plotly.io as pio

from sportstradamus import data
from sportstradamus.dashboard.assets import ambient_css

# Celestial gold accent — oracle decoration (kickers, prophecy, constellation) and
# interactive-highlight (active/selected/hovered UI states); never a data mark except
# the constellation correlation edge (DESIGN §4a) and the Receipts reliability
# diagram's alt-line/ladder series marker (series identity, not a value encoding).
GOLD = "#C9A227"

# Neutral gray (DESIGN.md §2 grayColor) — context/secondary marks, e.g. the
# constellation's non-slip legs against the gold thesis stars.
GRAY = "#8A91A0"

# Fallback secondary for an unmapped team_colors() code — darker neutral than GRAY
# so the (primary, secondary) fallback pair still reads as two distinct tones. Also the
# star map's fill for a lens star the fit did not price.
GRAY_SECONDARY = "#5A6070"

# The page ground, the card surface and the button blue (DESIGN.md §2 backgroundColor,
# secondaryBackgroundColor and primaryColor), for marks drawn outside Streamlit's own theming.
BACKGROUND = "#0E1117"
SURFACE = "#1A1D24"
PRIMARY = "#2E6BE6"

# Body text (DESIGN.md §2 textColor) — a neutral mark that must read at full contrast.
TEXT = "#E6E9EF"

# Hairline separator — chart gridlines, card edges, and the sparkline's reference rule.
# Reads as structure against the dark ground without competing with a data mark.
BORDER = "#2A2E37"

# Diverging heatmap ramp (red ↔ neutral ↔ blue) for above/below-centre table cells
# — mirrors config.toml chartDivergingColors so runtime grid code reaches it without a
# TOML read; tests/golden/test_design_tokens.py pins this equal to the config ramp.
DIVERGING_COLORS = [
    "#9A2B2B",
    "#C0453E",
    "#D97A6C",
    "#E8B4A8",
    "#EEE3DC",
    "#CBDDF7",
    "#7FAAE8",
    "#3D72D6",
    "#2351B4",
    "#142C66",
]

# Semantic chart colors — mirror config.toml greenColor/redColor/orangeColor so ad-hoc
# Plotly figures reach the same good/bad/warn hues Streamlit widgets use, instead of the
# off-token placeholder hexes tests/golden/test_design_tokens.py bans.
GREEN = "#1F9D55"
RED = "#E5484D"
ORANGE = "#F5A524"

# Red for small text on a panel, where RED is 4.31:1 and WCAG AA asks 4.5 of text under 24px
# (18.66px bold): this one is 4.69:1 on SURFACE and 5.26:1 on BACKGROUND. RED stays for marks,
# fills and large text.
RED_TEXT = "#E7555A"

# Sequential heatmap ramp — mirrors config.toml chartSequentialColors verbatim.
SEQUENTIAL_COLORS = [
    "#EAF1FC",
    "#CBDDF7",
    "#A6C5F0",
    "#7FAAE8",
    "#5B8DE0",
    "#3D72D6",
    "#2E6BE6",
    "#2351B4",
    "#183A82",
    "#0E2350",
]

# One hue per pricing pillar (blend.pillar_scores.PILLARS): the first four of config.toml
# chartCategoricalColors once its green and red, which mean win and loss on this dashboard,
# are skipped.
PILLAR_COLORS = {
    "Books": "#2E6BE6",
    "Model": "#E69F00",
    "Simulation": "#56B4E9",
    "Fit": "#CC79A7",
}


@cache
def _team_assets() -> dict:
    with (pkg_resources.files(data) / "config/team_assets.json").open() as f:
        return json.load(f)


def team_colors(league: str, code: str) -> tuple[str, str]:
    """(primary, secondary) for a team; unknown codes get the neutral gray pair.

    A past incident had the same WNBA Portland franchise recorded as ``PDX`` on
    one book and ``POR`` on another, producing duplicate slate cards — this must
    never KeyError on an unrecognized code.
    """
    entry = _team_assets().get(league, {}).get(code)
    if not entry:
        return (GRAY, GRAY_SECONDARY)
    return (entry["primary"], entry["secondary"])


def team_name(league: str, code: str) -> str:
    """Full team name for a code (``("NBA", "GSW") -> "Golden State Warriors"``).

    Falls back to the code itself when the team or its ``name`` is unmapped, so a new
    or unknown team degrades to its abbreviation rather than KeyError-ing (same
    unknown-code contract as :func:`team_colors`).
    """
    entry = _team_assets().get(league, {}).get(code)
    if not entry or not entry.get("name"):
        return code
    return entry["name"]


def register_plotly_template() -> None:
    """Register + default the token template so ad-hoc Plotly figures inherit DESIGN.md.

    Mirrors config.toml chartCategoricalColors as the colorway; Streamlit's own theming
    covers st.plotly_chart when a figure's own template/colors aren't set, but ad-hoc
    go.Figure() traces (e.g. profit_sim's per-strategy lines) need an explicit default.
    """
    pio.templates["sportstradamus"] = go.layout.Template(
        layout={
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "IBM Plex Mono", "color": TEXT, "size": 12},
            "colorway": [
                "#2E6BE6",
                "#1F9D55",
                "#E69F00",
                "#E5484D",
                "#56B4E9",
                "#CC79A7",
                "#0072B2",
                "#F0E442",
            ],
            "xaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER},
            "yaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER},
        }
    )
    pio.templates.default = "sportstradamus"


# Starfield dust is built from a seeded PRNG (below) rather than hand-listed so ~80
# dots stay readable under layout="wide" without an 80-line literal.
_STARFIELD_SEED = 20260705  # fixed so dust positions are identical across reruns/deploys
_STARFIELD_DUST_COUNT = 80  # ~30 was too sparse to read in a wide layout's whitespace
_STARFIELD_MAX_ALPHA = 0.20  # DESIGN §3 static-ambient ceiling (twinkles exempt, see @keyframes)

# Phase M breakpoint — the CSS twin of viewport.is_mobile()'s UA branch. Style-only
# rules reshape below this width; render-level differences go through is_mobile().
MOBILE_MAX_PX = 767

# Tonight card nebula wash (mockup p8-tonight.html .card) — the ambient_tonight manifest
# slot's fallback, rendered as-is until a file lands (DESIGN §3 scar contract via
# assets.ambient_css).
_TONIGHT_CARD_BG_FALLBACK = (
    "radial-gradient(ellipse at 16% -45%, rgba(46,107,230,.16), transparent 55%),\n"
    "    radial-gradient(ellipse at 93% 8%, rgba(201,162,39,.10), transparent 46%), "
    "rgba(26,29,36,.84)"
)
# The no-edge card drops the wash for a flat surface; with art in the slot it shows its
# slice like every other card, so the sky stays continuous down the column.
_TONIGHT_CARD_MUTED_BG_FALLBACK = "rgba(26,29,36,.82)"
_TONIGHT_CARD_BG = ambient_css("ambient_tonight", _TONIGHT_CARD_BG_FALLBACK)
_TONIGHT_CARD_MUTED_BG = ambient_css("ambient_tonight", _TONIGHT_CARD_MUTED_BG_FALLBACK)
# surfaces/tonight.py injects the per-card slice offsets only when there is art to slice —
# on the gradient fallback the offsets would shift its second radial stop instead.
TONIGHT_CARD_HAS_ART = _TONIGHT_CARD_BG != _TONIGHT_CARD_BG_FALLBACK


def _starfield_background() -> str:
    """CSS ``background`` layers for ``.starfield``: dust dots + nebula washes + base.

    Positions come from a seeded PRNG so the field is deterministic (no import-time
    randomness); every static dust/wash alpha stays <= the DESIGN §3 0.20 ceiling.
    """
    rng = random.Random(_STARFIELD_SEED)
    dot_template = (
        "radial-gradient(circle at {x}% {y}%, rgba(230,233,239,{a}) 0 {r}px, transparent {r}px)"
    )
    dots = [
        dot_template.format(
            x=round(rng.uniform(1, 99), 2),
            y=round(rng.uniform(2, 97), 2),
            a=round(rng.uniform(0.06, _STARFIELD_MAX_ALPHA), 2),
            r=round(rng.uniform(1.5, 2.5), 1),
        )
        for _ in range(_STARFIELD_DUST_COUNT)
    ]
    washes = [
        "radial-gradient(ellipse at 18% 4%, rgba(46,107,230,.10), transparent 46%)",
        "radial-gradient(ellipse at 86% 22%, rgba(201,162,39,.05), transparent 42%)",
        "radial-gradient(ellipse at 50% 96%, rgba(46,107,230,.06), transparent 55%)",
    ]
    return ",\n    ".join([*dots, *washes]) + f",\n    {BACKGROUND}"


# The one sanctioned CSS injection site for the whole dashboard (DESIGN.md §3):
# display-only celestial fonts (.celestial-kicker / .celestial-headline), the
# page-hero, section-kicker and stat-strip chrome, the gold selected-state accents, and the
# ambient starfield layer.
# app.py injects this once, right after st.set_page_config; the __STARFIELD_DUST__
# sentinel below is filled by _starfield_background() when APP_CSS is built.
_APP_CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;600&family=Cormorant+Garamond:ital,wght@1,600&family=Spectral:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap');
.celestial-kicker{font-family:'Cinzel',serif;font-weight:600;font-size:11px;
  letter-spacing:.26em;text-transform:uppercase;color:#C9A227}
.shot{flex:0 0 auto;width:44px;height:44px;border-radius:50%;object-fit:cover;background:#2A2E37;
  color:#8A91A0;display:inline-flex;align-items:center;justify-content:center;font-weight:600;
  font-size:14px;float:left;margin:0 8px 0 0}
.game-hero-glyph{flex:0 0 auto;width:74px;height:74px;margin:-8px -4px 0 0;opacity:.9}
.game-hero-glyph svg{width:100%;height:100%}
.celestial-headline{font-family:'Cormorant Garamond',serif;font-style:italic;
  font-weight:600;color:#C9A227}
/* Page-hero header: the page's gold Cinzel oracle name with its bare timestamp on the same
   baseline, on a faint two-stop nebula wash (blue + gold <= 12%, DESIGN §3). The nav names the
   page, so no plain title repeats it. */
.page-hero{position:relative;overflow:hidden;display:flex;flex-wrap:wrap;align-items:baseline;
  justify-content:space-between;gap:0 16px;border-radius:4px;padding:12px 16px 8px;margin-bottom:4px;
  background:radial-gradient(ellipse at 12% -40%, rgba(46,107,230,.10), transparent 52%),
    radial-gradient(ellipse at 90% 0%, rgba(201,162,39,.05), transparent 44%)}
.page-hero .hero-kicker{font-family:'Cinzel',serif;font-weight:600;font-size:15px;
  letter-spacing:.24em;text-transform:uppercase;color:#C9A227;margin:0;padding:0;line-height:1.3}
.hero-updated{font-family:'IBM Plex Mono',monospace;color:#8A91A0;font-size:12px}
/* Section heading: the Games page's gold kicker, trailed by a fading gold rule. Its hover title
   carries the longer wording a caption used to spell out. */
.section-kicker{display:flex;align-items:center;gap:8px;margin:24px 0 8px;font-family:'Cinzel',serif;
  font-weight:600;font-size:12px;letter-spacing:.24em;text-transform:uppercase;color:#C9A227}
.section-kicker[title]{cursor:help}
.section-kicker::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,rgba(201,162,39,.45),transparent)}
/* Stat strip: kicker-labelled mono numerals in one row, the stand-in for st.metric rows, set on a
   small obsidian tablet (the grid skin's surface-to-background slab inside a gold hairline). */
.stat-strip{display:flex;flex-wrap:wrap;gap:8px 24px;margin:4px 0 12px;padding:12px 16px;
  border:1px solid rgba(201,162,39,.28);border-radius:4px;
  background:linear-gradient(158deg,#1A1D24 0%,#0E1117 100%);
  box-shadow:inset 0 0 14px rgba(201,162,39,.05), inset 0 1px 0 rgba(255,255,255,.03)}
.stat-strip .stat[title]{cursor:help}
.stat-strip .stat-label{font-family:'Cinzel',serif;font-size:11px;letter-spacing:.14em;
  text-transform:uppercase;color:#8A91A0}
.stat-strip .stat-value{font-family:'IBM Plex Mono',monospace;font-size:24px;font-weight:600;
  line-height:1.15;color:#E6E9EF}
.stat-strip .stat-note{font-family:'IBM Plex Mono',monospace;font-size:11.5px}
.empty-mark{text-align:center;padding:16px 0;opacity:.8;cursor:help}
.empty-mark svg{display:inline-block}
/* Reading: a faint seal whose hover carries a chart's reading (what a caption used to spell
   out), with any legend glyphs beside it, each naming itself on hover. */
.reading{display:flex;align-items:center;gap:8px;margin:0 0 4px;font-size:13px;color:#8A91A0;cursor:help}
.reading .reading-seal{color:#C9A227;opacity:.65}
.reading span[title]{cursor:help}
/* A hover title never shows on a phone or to a keyboard. The page chrome's marks that carry
   one (a section kicker, a stat, the empty eclipse, a chart's seal and its legend glyphs) are
   tab stops (hero.py), and the one that holds focus, by a tap or a Tab, prints its title
   under itself: on a line of its own in the kicker's and the seal's rows, beside a legend
   glyph. The Receipts hero's rule kicker (receipts_hero.py) does the same. */
.section-kicker[tabindex]:focus,.reading:focus{flex-wrap:wrap}
.section-kicker[tabindex]:focus::before,.stat[tabindex]:focus::after,.empty-mark:focus::after,
.reading:focus::after,.reading span[tabindex]:focus::after,
.receipts-rule:focus::after{content:attr(title);display:block;
  order:1;flex-basis:100%;padding-top:4px;font-family:'Spectral',serif;font-size:13px;
  font-weight:400;letter-spacing:normal;text-transform:none;line-height:1.4;color:#E6E9EF}
.stat[tabindex]:focus::after{max-width:240px}
.reading span[tabindex]:focus::after{display:inline;padding:0 0 0 4px}
.section-kicker[tabindex]:focus-visible,.stat[tabindex]:focus-visible,.empty-mark:focus-visible,
.reading:focus-visible,.reading span[tabindex]:focus-visible,
.receipts-rule:focus-visible{outline:2px solid __TEXT__;outline-offset:2px}
/* Tonight prophecy cards (mockup p8-tonight.html .card): matchup-first in sober Plex,
   the oracle voice demoted to a gold Cormorant subline (DESIGN §1 broadcast-fact +
   mystic-chrome split). Two-stop nebula wash over the surface so stars glow through
   faintly — or, with art in the ambient_tonight slot, the image scaled to the column and
   tiled down it, each card offset to its own slice by tonight.py's script; the game-shape
   glyph rides the right rail, its name on hover. .muted is the no-edge state. */
.tonight-card{position:relative;overflow:hidden;display:flex;gap:12px;border:1px solid #2A2E37;
  border-radius:4px;padding:16px;margin:12px 0;background:__TONIGHT_CARD_BG__}
/* tonight.py puts each card in a keyed container with one real button stretched over it, so a
   click opens Games in the running session (a markup link reloads the page and starts a new
   one, losing the slip). The button is transparent, inset by the card's own margin less the
   -1rem Streamlit hangs under a markdown block; the card under it shows the button's hover as
   a gold border and its keyboard focus as a ring. */
[class*="st-key-tonight_card_"]{position:relative}
[class*="st-key-tonight_go_"]{position:absolute !important;inset:12px 0 calc(12px - 1rem);
  width:auto !important;z-index:1}
[class*="st-key-tonight_go_"] button{position:absolute;inset:0;width:100%;height:100%;opacity:0}
[class*="st-key-tonight_card_"]:has(button:hover) .tonight-card:not(.muted){border-color:#C9A227}
[class*="st-key-tonight_card_"]:has(button:focus-visible) .tonight-card{
  outline:2px solid __TEXT__;outline-offset:2px}
.tonight-card.muted{background:__TONIGHT_CARD_MUTED_BG__}
.tonight-card .tc-main{flex:1;min-width:0}
.tonight-card .tc-side{flex:0 0 72px;display:flex;flex-direction:column;align-items:center;
  justify-content:center;gap:4px}
.tc-kicker{font-family:'Cinzel',serif;font-weight:600;font-size:11px;letter-spacing:.2em;
  text-transform:uppercase;color:#8A91A0}
/* A game tipping off soon turns its kicker red as a "time running out" cue. */
.tc-kicker.tc-urgent{color:__RED_TEXT__}
.tc-matchup{font-size:22px;font-weight:700;line-height:1.12;margin:4px 0 0;color:#E6E9EF}
.tc-matchup .tc-vs{color:#8A91A0;font-weight:500}
.tc-prophecy{font-family:'Cormorant Garamond',serif;font-style:italic;font-weight:600;
  font-size:16px;color:#C9A227;margin:0}
.tc-foot{display:flex;align-items:center;gap:12px;margin-top:12px;flex-wrap:wrap}
/* The foot's marks open their words under themselves (hero.tap_note): the summary rises over the
   card's button, the one part of the card a press does not open the game from. */
.tc-foot details{flex:1;font-family:'IBM Plex Mono',monospace;font-size:12.5px;color:#E6E9EF}
.tc-foot summary{position:relative;z-index:2;width:fit-content;padding:4px 0}
.tc-foot summary > span{vertical-align:middle;margin-right:12px}
.tc-ev{display:inline-flex;align-items:center;gap:4px;font-family:'IBM Plex Mono',monospace;
  font-size:14px;font-weight:600;color:#E6E9EF}
.tc-ev svg{display:block}
.tc-meta{font-family:'IBM Plex Mono',monospace;font-size:12px;color:#8A91A0}
.tc-meta b{color:#E6E9EF;font-weight:500}
/* The view-game arrow pushed to the right edge of the foot; it slides on hover. */
.tc-viewcue{margin-left:auto;color:#C9A227;font-size:16px}
[class*="st-key-tonight_card_"]:has(button:hover) .tc-viewcue{transform:translateX(3px)}
/* glyphs.countdown_mark: a game under way is a gold four-point star that breathes, its words on
   hover; one still to start reads its countdown behind a drawn hourglass, the time in mono
   inside the Cinzel kicker around it. */
.live-star{display:inline-block;vertical-align:-1px;filter:drop-shadow(0 0 3px rgba(201,162,39,.6))}
@media (prefers-reduced-motion: no-preference){.live-star{animation:live-star 2.4s ease-in-out infinite}}
@keyframes live-star{50%{opacity:.4;transform:scale(.7)}}
.hourglass{display:inline-block;vertical-align:-1px;margin-right:4px}
.countdown{font-family:'IBM Plex Mono',monospace}
/* A little transparency + a soft gold outer glow so the glyphs read as embedded in the
   night sky rather than pasted on. Applied to every game-shape glyph (cards, hero). */
.glyph{opacity:.9;filter:drop-shadow(0 0 5px rgba(201,162,39,.35))}
/* Games slip rail: the fixed-height selected-legs panel (slip_builder._LEG_PANEL_HEIGHT) framed as
   a gold celestial tablet -- a hairline gold border, a faint outer ring + inset glow, and a top-lit
   nebula wash (gold well under the §3 12% ceiling) so it reads as an inscribed plate, not a plain
   scroll box. The two-column read-only leg list flows inside it. */
.st-key-constellation_legpanel{border:1px solid rgba(201,162,39,.42);border-radius:4px;padding:8px 12px;
  background:radial-gradient(ellipse at 50% -30%, rgba(201,162,39,.07), transparent 62%), rgba(26,29,36,.5);
  box-shadow:0 0 0 3px rgba(201,162,39,.05), inset 0 0 12px rgba(201,162,39,.05), 0 2px 14px rgba(0,0,0,.35)}
/* Offer-detail dialog (DESIGN §3 named exception): the slip tablet's gold hairline and glow on
   the dialog frame, with the nebula wash held to the header band (the gradients stop at 220px) so
   its charts and tables sit on the plain surface. The title is the lone gold diamond. */
[data-testid="stDialog"] [role="dialog"]{border:1px solid rgba(201,162,39,.42);border-radius:4px;
  background:radial-gradient(ellipse at 14% 0%, rgba(46,107,230,.14), transparent 70%) top/100% 220px no-repeat,
    radial-gradient(ellipse at 88% 0%, rgba(201,162,39,.08), transparent 66%) top/100% 220px no-repeat,
    #0E1117;
  box-shadow:0 0 0 3px rgba(201,162,39,.05), inset 0 0 18px rgba(201,162,39,.05), 0 18px 60px rgba(0,0,0,.5)}
[data-testid="stDialog"] [role="dialog"] h2{font-family:'Cinzel',serif;color:#C9A227;font-size:16px}
[data-testid="stDialog"] [data-testid="stTab"] span[role="img"]{font-size:21px}
.detail-head{display:flex;align-items:center;gap:12px}
.detail-rule{height:1px;margin:8px 0 4px;background:linear-gradient(90deg,#C9A227,transparent)}
.detail-id{flex:1;min-width:0}
.detail-title{font-size:20px;font-weight:700;line-height:1.15;margin:0;color:#E6E9EF}
.detail-sub{display:flex;align-items:center;gap:8px;font-size:14px;color:#E6E9EF}
.detail-matchup{display:flex;align-items:center;gap:4px;margin-top:4px;
  font-family:'IBM Plex Mono',monospace;font-size:12px;color:#8A91A0}
.team-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;
  box-shadow:0 0 0 1px rgba(230,233,239,.25)}
.shot-ring .shot{box-shadow:0 0 0 2px var(--ring), 0 0 10px rgba(201,162,39,.25);margin-right:0}
.detail-chip{display:inline-flex;align-items:center;gap:4px;padding:0 8px;border:1px solid #2A2E37;
  border-radius:4px;font-family:'IBM Plex Mono',monospace;font-size:13px;color:#E6E9EF;white-space:nowrap}
.omen-seal{flex:0 0 auto;filter:drop-shadow(0 0 6px rgba(201,162,39,.25))}
.omen-seal .seal-ev{font-family:'IBM Plex Mono',monospace;font-size:15px;font-weight:600;fill:#E6E9EF}
.omen-seal .seal-win{font-family:'IBM Plex Mono',monospace;font-size:10.5px;fill:#8A91A0}
/* The case: the oracle's prose on a gold rail, set apart from the broadcast numbers. */
.oracle-scroll{display:flex;gap:8px;margin:8px 0 4px;padding:8px 12px;background:#0E1117;
  border:1px solid #2A2E37;border-left:3px solid #C9A227;border-radius:4px}
.oracle-scroll .oracle-mark{color:#C9A227;font-size:13px;line-height:1.6}
.oracle-scroll p{margin:0;font-style:italic;font-size:14px;line-height:1.55;color:#E6E9EF}
.detail-strip{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px;margin:4px 0 8px;
  font-family:'IBM Plex Mono',monospace;font-size:12.5px;color:#E6E9EF}
.detail-strip > span,.detail-strip summary > span{display:inline-flex;align-items:center;gap:4px;
  vertical-align:middle;cursor:help}
.detail-strip svg{display:block}
/* The dialog's list rows (comps, supporting stats, correlated partners): a name, a graphic, a
   numeral, on 1px rules (DESIGN §4). */
.detail-rows{display:flex;flex-direction:column}
.detail-row{display:grid;align-items:center;gap:8px;padding:4px 0;border-bottom:1px solid #2A2E37;
  font-size:13px}
.detail-row .num{font-family:'IBM Plex Mono',monospace;text-align:right;white-space:nowrap}
.detail-row .dim{color:#8A91A0}
.detail-row .stat-name{font-family:'Cinzel',serif;font-size:11px;letter-spacing:.1em;
  text-transform:uppercase;color:#8A91A0}
.detail-row svg{display:block}
.stat-row{grid-template-columns:1fr 64px 110px 78px}
.detail-readout{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:12px;
  font-family:'IBM Plex Mono',monospace;margin:0 0 4px}
.detail-readout > div{display:flex;align-items:center;gap:4px}
.detail-readout .over{justify-content:flex-end}
.detail-readout .mid{flex-direction:column;gap:0}
.detail-readout .win{font-size:22px;font-weight:600}
.detail-readout .lv{font-size:17px;font-weight:600}
.detail-readout .dim{font-size:12px;color:#8A91A0}
/* Board phone cards (offer_cards): face, name and the market's side-and-line chip over one
   symbol strip; the EV ring's numeral bold, its Win % dim beside it. Each card wears a faint
   top-lit wash inside the border Streamlit draws in the border token. */
[class*="st-key-offer_tile_"],[class*="st-key-offer_card_corr_"]{
  background:radial-gradient(ellipse at 12% -30%, rgba(46,107,230,.10), transparent 60%)}
.oc-head{display:flex;align-items:center;gap:8px}
.oc-head .shot{margin:0}
.oc-title{font-size:15px;font-weight:700;line-height:1.2;color:#E6E9EF}
.oc-sub{display:flex;align-items:center;flex-wrap:wrap;gap:4px;font-size:13px;color:#E6E9EF}
.oc-alt{font-family:'Cinzel',serif;font-size:11px;letter-spacing:.14em;text-transform:uppercase;
  color:#8A91A0;margin-left:4px}
.oc-price{display:inline-flex;align-items:center;gap:4px;color:#8A91A0}
.oc-price b{color:#E6E9EF;font-weight:600}
.oc-price svg{display:block}
.oc-corr{color:#C9A227}
/* Icon-only buttons (a phone Board card's Detail and Add, the shelf's View, Edit and Delete,
   every list's remove-leg, the offer dialog's Back and its partners' Open and Add, the Board's
   snapshot popover): the label is the button's name for a screen reader and only its icon
   shows. An armed shelf button is keyed shelf_confirm_*, so its words show. */
[class*="st-key-offer_card_detail_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-offer_card_add_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-shelf_view_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-shelf_edit_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-shelf_del_"] button [data-testid="stMarkdownContainer"],
[class*="_rm_"] button [data-testid="stMarkdownContainer"],
.st-key-detail_back button [data-testid="stMarkdownContainer"],
[class*="st-key-corr_same_"] button [data-testid="stMarkdownContainer"],
[class*="st-key-corr_opp_"] button [data-testid="stMarkdownContainer"],
.st-key-board_snapshot button [data-testid="stMarkdownContainer"]{position:absolute;width:1px;
  height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
/* Board phone cards that pair with the slip (offer_cards, keyed offer_card_corr_<row>): a faint
   gold halo, gold marking correlation strength (DESIGN §2); the card's own "∿ +0.18" mark
   carries the same cue for anyone who can't see the glow. */
[class*="st-key-offer_card_corr_"]{border-color:rgba(201,162,39,.42)!important;
  box-shadow:0 0 0 1px rgba(201,162,39,.12), 0 0 12px rgba(201,162,39,.16)}
/* The Games map and astrolabe paint their own pending state -- a clicked star lights in the
   frame it was clicked, the dials sweep toward each new price -- so Streamlit's stale-element
   fade while a rerun is out would only dim a picture that is already current. The card-asset
   carrier (constellation_component) is a data-only script block and must take no rail space,
   so the rule hides its layout wrapper: hiding only the keyed block leaves that wrapper behind
   as an empty flex item, which still takes the column's gap. */
.st-key-cb_constellation[data-stale="true"],.st-key-cb_astrolabe[data-stale="true"]{
  opacity:1!important;transition:none!important}
[data-testid="stLayoutWrapper"]:has(> .st-key-cb_constellation_cards){display:none}
/* DESIGN §2: gold marks every selected state -- the selected segment of a segmented_control,
   a multiselect's chosen tags, the checked radio dot, a toggle or checkbox that is on, and the
   active tab's underline. Streamlit has no token slot for any of them (primaryColor blue would
   paint them), so reach the gold token on their react-aria attributes. These are Streamlit 1.66
   internals (the 1.58 segmented_controlActive testid vanished silently): reconfirm in-browser
   after any Streamlit bump; tests/golden/test_design_tokens.py pins the selectors. */
button[data-variant="segmented_control"][aria-checked="true"]{
  color:#C9A227 !important;border-color:#C9A227 !important;background:rgba(201,162,39,.13) !important}
[data-testid="stMultiSelectTagsContainer"] [data-tag]{background:rgba(201,162,39,.13) !important;
  color:#C9A227 !important;box-shadow:inset 0 0 0 1px rgba(201,162,39,.55)}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type{
  background-color:#C9A227 !important;border-color:#C9A227 !important}
[data-testid="stTab"] .react-aria-SelectionIndicator{background-color:#C9A227 !important}
[data-testid="stTab"][aria-selected="true"]{color:#C9A227 !important}
/* A number typed into a field is a numeral like any other: config.toml's one body font would set
   it in Spectral (DESIGN §2). The element name outranks Streamlit's own one-class rule. */
input[data-testid="stNumberInputField"]{font-family:'IBM Plex Mono',monospace}
/* A tertiary button is as narrow as its icon, 14px: an unseen margin on each side makes the
   target 26px, past WCAG 2.5.8's 24, and stops short of a neighbour 14px away. */
[data-testid="stBaseButton-tertiary"]{position:relative}
[data-testid="stBaseButton-tertiary"]::after{content:"";position:absolute;inset:0 -6px}
.starfield{position:fixed;inset:0;z-index:-1;pointer-events:none;
  background:
    __STARFIELD_DUST__}
/* Streamlit paints backgroundColor (#0E1117) as an opaque fill on its own root
   containers, which sits above this fixed z-index:-1 layer and hides it outright.
   Dropping just these two containers to transparent reveals the starfield (which
   now carries that same #0E1117 base itself) in the gutters; every card/table/
   metric widget keeps its own secondaryBackgroundColor fill untouched, so stars
   still don't bleed into content. !important because Streamlit's own theme CSS
   mounts via its frontend bundle after this injected <style> tag and otherwise
   wins the same-specificity tiebreak on source order. */
.stApp, [data-testid="stAppViewContainer"]{background:transparent !important}
/* Selective occlusion: the field shines through page whitespace and cards everywhere,
   occluded only behind a dense data table so its numbers stay readable (owner: "shine
   through everything except the data tables"). The AG Grid host is already an opaque
   iframe; st.dataframe is the one that needs a solid fill (DESIGN §3 "never behind dense
   tables or stat grids"). */
[data-testid="stDataFrame"]{background:#12151C}
/* The Games forecast panel (game_lines, keyed game_forecast_*) is a stat grid too: scores,
   win chances, a total and a spread. It sits on the open page, so it takes the page's own
   ground and the dust and twinkles stop at its border. */
[class*="st-key-game_forecast"]{background:#0E1117}
/* app.py injects this via st.markdown(unsafe_allow_html=True) -- its DOMPurify allows
   <style>/<script> (ADD_TAGS) but still strips <svg> outright, so the original
   SVG-based starfield rendered an empty .starfield with zero children. (st.html is
   worse: USE_PROFILES:{html:true} drops <style> too, which is why this can't inject
   through st.html.) The dust above is plain radial-gradient layers for exactly that
   reason; these 11 twinkle accents are plain divs shaped with clip-path instead of
   <svg><use>, since both survive that sanitizer. */
.tw{position:absolute;width:1.4vmin;height:1.4vmin;background:#E6E9EF;
  clip-path:polygon(50% 3%,60.5% 39.5%,97% 50%,60.5% 60.5%,50% 97%,39.5% 60.5%,3% 50%,39.5% 39.5%)}
.tw.gold{width:1.7vmin;height:1.7vmin;background:#C9A227}
.sp1{left:7.35%;top:37.35%;animation-duration:3.8s;animation-delay:.1s}
.sp2{left:42.35%;top:43.35%;animation-duration:5.1s;animation-delay:1.3s}
.sp3{left:48.35%;top:23.35%;animation-duration:4.4s;animation-delay:.7s}
.sp4{left:62.35%;top:64.35%;animation-duration:5.6s;animation-delay:2.1s}
.sp5{left:93.35%;top:26.35%;animation-duration:3.3s;animation-delay:1.8s}
.sp6{left:34.35%;top:85.35%;animation-duration:4.7s;animation-delay:.4s}
.sp7{left:24.2%;top:51.2%;animation-duration:4.9s;animation-delay:.9s}
.sp8{left:51.2%;top:54.2%;animation-duration:3.6s;animation-delay:2.4s}
.sp9{left:67.2%;top:46.2%;animation-duration:5.3s;animation-delay:.2s}
.sp10{left:92.2%;top:51.2%;animation-duration:4.1s;animation-delay:1.5s}
.sp11{left:87.2%;top:6.2%;animation-duration:4.5s;animation-delay:3s}
@keyframes tw{0%,100%{opacity:.2}50%{opacity:.64}}
/* Longhands only, no animation-duration -- the .spN rules above set that per
   star. The old SVG version stashed per-star timing in an inline style=
   attribute (highest specificity, order-proof); as a class rule it collides
   with any later same-specificity animation shorthand, which resets every
   longhand it doesn't restate. Splitting this one keeps the two rule sets on
   disjoint properties so declaration order stops mattering. */
@media (prefers-reduced-motion: no-preference){.tw{animation-name:tw;animation-timing-function:ease-in-out;animation-iteration-count:infinite}}
@media (prefers-reduced-motion: reduce){.tw{animation:none;opacity:.15}}
/* The Tonight card's border fade and its arrow's glide on hover are motion too: declared only
   for a reader who has not asked for less of it. */
@media (prefers-reduced-motion: no-preference){
  .tonight-card{transition:border-color .15s ease}
  .tc-viewcue{transition:transform .15s ease}
}
/* Phase M (spec §2.3): style-only phone reshaping. Render-level differences (nav,
   dock, Board cards, constellation touch) branch on viewport.is_mobile() instead. */
@media (max-width: __MOBILE_MAX__px){
  .page-hero{padding:8px 12px 4px}
  .page-hero .hero-kicker{font-size:13px;letter-spacing:.2em}
  .celestial-kicker{letter-spacing:.2em}
  .game-hero-glyph{width:44px;height:44px;margin:0}
  .tonight-card{gap:8px;padding:12px}
  .tonight-card .tc-side{flex:0 0 44px}
  .tonight-card .tc-side svg{width:44px;height:44px}
  .tc-matchup{font-size:19px}
  .tc-foot{gap:8px;margin-top:8px}
  .st-key-constellation_legpanel{padding:4px 8px}
  .detail-title{font-size:17px}
  .omen-seal svg{width:64px;height:64px}
  .stat-row{grid-template-columns:1fr 52px 72px}
  .stat-row .trend{display:none}
}
</style>
"""

APP_CSS = (
    _APP_CSS_TEMPLATE.replace("__STARFIELD_DUST__", _starfield_background())
    .replace("__MOBILE_MAX__", str(MOBILE_MAX_PX))
    .replace("__TONIGHT_CARD_BG__", _TONIGHT_CARD_BG)
    .replace("__TONIGHT_CARD_MUTED_BG__", _TONIGHT_CARD_MUTED_BG)
    .replace("__TEXT__", TEXT)
    .replace("__RED_TEXT__", RED_TEXT)
)

# Dust + wash render via .starfield's own CSS background above; these 11 divs are
# just the twinkling accents (see the .tw comment in APP_CSS for why plain divs
# instead of <svg>). Position/timing per star lives in the .sp1..sp11 rules above.
STARFIELD_HTML = """
<div class="starfield" aria-hidden="true">
  <div class="tw sp1"></div>
  <div class="tw sp2"></div>
  <div class="tw sp3"></div>
  <div class="tw sp4"></div>
  <div class="tw sp5"></div>
  <div class="tw sp6"></div>
  <div class="tw gold sp7"></div>
  <div class="tw gold sp8"></div>
  <div class="tw gold sp9"></div>
  <div class="tw gold sp10"></div>
  <div class="tw gold sp11"></div>
</div>
"""
