# DESIGN.md — Sportstradamus dashboard design system

The rules that keep the Streamlit dashboard looking *designed*, not AI-generated. Read this before
any dashboard/UI work. The FIXED tokens below are inviolable; `.streamlit/config.toml` is their
machine-enforced mirror and the single source of truth — edit the two together. **Do not supplement
these constraints with your own defaults.** When a case isn't covered, pick from the defined scale or
ask — do not invent new values.

Enforcement: the `design-lint` hook nudges live on banned patterns; `tests/golden/test_design_tokens.py`
is the hard gate. The UX redesign (surfaces, slip rail, celestial layer) is specified in
[docs/dashboard_ux_redesign.md](docs/dashboard_ux_redesign.md); it absorbed the old Stage 2/3 parking
doc (now in `docs/archive/`). The vendored
[frontend-design skill](.claude/skills/frontend-design/SKILL.md) carries the same bans at the agent
level.

## 1. Brand & tone

A multi-sport fantasy/props tool used daily, often on mobile, under time pressure (lineups lock).
The feel: **credible sports-broadcast with a celestial-oracle layer** — fast, data-dense but
scannable, trustworthy with numbers; the name promises Nostradamus, so the chrome leans
mystic-meets-sports (prophecy voice, gold accents, constellation motifs) while every number stays
broadcast-sober. The differentiation is *table craft and transparency*, not decoration: normalized
stats, documented definitions, consistent layout. Dark by default (late-night lineup setting,
reduced eye strain — the Sleeper precedent; the night sky is also the oracle's canvas). The
prophecy-voice naming map (stories→prophecies, etc.) lives in
[docs/dashboard_ux_redesign.md](docs/dashboard_ux_redesign.md) — one home, don't restate it here.

## 2. Design tokens (FIXED — mirrored in `.streamlit/config.toml` + `dashboard/theme.py`)

**Color**

| Role | Token | Hex |
|---|---|---|
| Primary (buttons, links) | `primaryColor` | `#2E6BE6` electric blue |
| Background (main) | `backgroundColor` | `#0E1117` |
| Surface (cards, widgets, code) | `secondaryBackgroundColor` | `#1A1D24` |
| Text | `textColor` | `#E6E9EF` |
| Border | `borderColor` | `#2A2E37` |
| Link | `linkColor` | `#5B8DEF` (no underline) |
| Good / positive | `greenColor` | `#1F9D55` |
| Bad / negative | `redColor` | `#E5484D` |
| Bad / negative, small text on a surface | `theme.RED_TEXT` | `#E7555A` |
| Warning | `orangeColor` | `#F5A524` |
| Neutral | `grayColor` | `#8A91A0` |
| Prophecy / celestial accent | `goldColor` | `#C9A227` |

Semantic colors are used **only by intent** in tables/badges/sparklines. Red is reserved for
negative/bad values — never a brand accent. `redColor` is 4.31:1 on the surface, under AA for
text, so small red text on a surface (under 24px, or 18.66px bold) takes `theme.RED_TEXT`
(4.69:1 there, 5.26:1 on the background); `redColor` stays for marks, fills and large text.
Gold is the *oracle's* color and marks
**active/selected/hovered** states: table row hover, active lens, active filter chip (a
multiselect's chosen tags), active tab underline, active segmented-control segment, the checked
radio dot, and a toggle or checkbox that is on. Gold also highlights kickers, prophecy headlines,
constellation highlights, and correlation strength. Primary blue `#2E6BE6` is reserved for
primary buttons and links only — it is no longer used as a generic "active/selected" accent.
Gold is **never a data mark** — never a bar, heatmap cell, plotted line/point encoding a value,
or team-color star — never body text, never primary button fill, never a substitute for
green/red semantics. Two sanctioned exceptions: the gold correlation edge in the constellation
(DESIGN §4a); and the Receipts reliability diagram's alt-line/ladder series marker, where gold
identifies *which population* a point belongs to (standard line vs. alt/ladder), not the point's
own value — the same role as a legend swatch. Both mark identity/strength, never a plotted
value on their own axis; don't generalize either into license to use gold on other charts.

Streamlit's `[theme]` block has no free-form keys, so `config.toml` mirrors only the tokens
Streamlit understands; `goldColor`, `RED_TEXT`, the display fonts, and the ambient-image rules are
mirrored in `sportstradamus/dashboard/theme.py` instead. The two mirrors together are the machine-readable
token set — edit DESIGN.md and the relevant mirror in the same commit.

**Type** — the *manuscript* treatment. `Spectral` (a screen-tuned serif) sets body + prose;
`IBM Plex Mono` sets **all data numerals** — metric values, table/grid cells, any tabular figure —
so stat columns align by place value; the celestial faces carry the chrome: `Cinzel` for kickers,
small-caps labels, and metric/table headers, `Cormorant Garamond` for prophecy/story headlines. Base
14px. Hierarchy comes from size + weight + color, never size alone. Spectral is the `config.toml`
base font; `Cinzel` + `Cormorant Garamond` load once in `dashboard/app.py`, reaching elements through
the `.celestial-kicker` / `.celestial-headline` classes plus a few key-scoped label rules. The
display faces are chrome only — Never for data, numerals, tables, or anything a user scans for a
number — and a numeral is always Plex Mono, never the serif body face.

**Spacing** — Streamlit's native scale; when adding custom gaps, stay on a 4 / 8 / 12 / 16 / 24 step.

**Radius** — `small` (4px) base and button. Nothing rounder.

**Charts** — `chartCategoricalColors` (brand-led, colorblind-safe), `chartSequentialColors` (10-step
blue ramp, heatmaps), `chartDivergingColors` (red ↔ neutral ↔ blue, above/below average). Plotly /
Altair / Vega-Lite inherit these automatically.

## 3. Component guidelines

- **Show, don't label**: graphics and symbols carry information over text whenever possible. A
  symbol *replaces* its word and never decorates it: an arrow, not "▲ Over"; an icon tab, not an
  icon beside "History". Words stay only for what no symbol can say (names, markets, numerals);
  the word a symbol stands for moves into its hover `title`. Label a chart's marks directly rather
  than keying them in a caption, and cut a caption that restates the chart. Supplement with a
  graphic where it adds information. §8 still binds: color never stands alone, so pair it with
  shape or position.
- **Theming**: always via `config.toml`. Reserve `st.html` / `unsafe_allow_html` CSS for targeted
  *structural* gaps only, scoped through a widget's `key=`-generated `.st-key-…` class — never for
  colors/fonts/backgrounds that a token already covers. Named exceptions, all in `theme.APP_CSS`
  (injected once by `dashboard/app.py`): the display-font CSS (`.celestial-kicker` /
  `.celestial-headline`, §2), the ambient-image layer (below), every selected state named in §2
  (the active `segmented_control` segment, the Games lenses among them, multiselect tags, the
  checked radio, an on toggle, the active tab underline), reached on Streamlit's react-aria hooks —
  `config.toml`'s `[theme]` has no gold slot, so a widget that must read celestial-gold when active
  reaches the token the same narrow way the other two do; `tests/golden/test_design_tokens.py`
  fails when a Streamlit bump drops a hook — and two structural rules for the Games
  map (§4a): the map and its astrolabe skip Streamlit's stale-rerun fade
  (`.st-key-cb_constellation` / `.st-key-cb_astrolabe`), since both already paint their pending
  state, and the hidden card-asset carrier takes no space (`.st-key-cb_constellation_cards`).
  The offer-detail dialog's frame (`[data-testid="stDialog"] [role="dialog"]`) wears the slip
  tablet's gold hairline and glow, with the nebula wash confined to its header band; its charts
  and tables sit on the plain surface.
- **Nebula wash**: a faint radial gradient inside the surface palette (blue-family stops drawn from
  `chartSequentialColors`, gold highlights ≤ 12% opacity) is permitted on **hero/prophecy cards
  only**. The purple/violet gradient ban (§6) stands untouched.
- **Ambient imagery**: semi-transparent background art blending mystic + sports (night-sky fields,
  hourglass/sand motifs, celestial sports equipment). Slots and files are declared in
  `data/assets/ambient/ambient_manifest.json` (slot → file, opacity, placement, attribution notes)
  and read by `dashboard/assets.py:ambient_css`, which renders a slot only when its entry names
  a file on disk; slots without art render token-palette gradients. `placement` picks the
  geometry: heroes crop to cover, the Tonight card deck tiles the image down the column with
  each card showing the next slice. The slot catalog is [docs/art_assets.md](docs/art_assets.md). Rules: opacity ≤ 20% over `backgroundColor`,
  body text on top must keep WCAG AA contrast, **never behind dense tables or stat grids**, and art
  is stock or commissioned only — no AI-generated images; the owner clears the license before a
  file lands (nothing in code checks it).
  The ambient **starfield** layer (`theme.APP_CSS`, wide layout) obeys these rules: static dust and
  nebula washes stay ≤ 20% alpha and are occluded behind grids, dataframes, the Games forecast
  panel, dialogs, and the sidebar.
  One sanctioned exception: the animated twinkle accents (`.tw`) may exceed the 0.20 static ceiling,
  capped at **0.70 peak** alpha and **≤ 12 instances**; static ambient layers remain ≤ 0.20.
- **Tables**: `streamlit-aggrid` (already a dependency), themed to these tokens, for the main stat
  grids; native `st.dataframe` + `column_config` / `ProgressColumn` for simpler ones. See §4.
- **Page chrome** (`components/hero.py`): `page_hero` sets only the page's gold oracle name and
  its timestamp, since the nav already names the page; `section` is every section heading (gold
  Cinzel kicker and fading rule, its longer wording in the hover `title`), never a stock
  `st.subheader`; `empty_mark` (a faint eclipse glyph) replaces an empty-state sentence that asks nothing of
  the user; `reading` (a faint gold seal, legend glyphs beside it) carries a chart's caption in its
  hover `title`, where no section sits close enough to hold it. A hover title never shows on a
  phone or to a keyboard, so each of these marks that carries one (a hinted `section`, a titled
  stat, `empty_mark`, `reading` and its legend glyphs) is a tab stop, and prints its title
  under itself while it holds focus, by a tap or a Tab (`theme.APP_CSS`). A mark inside a card
  or a strip (a phone Board card's ring, a Tonight card's foot, the offer dialog's context strip)
  is a `tap_note` instead: a disclosure that opens the words under it.
- **Metrics**: establish hierarchy — one hero number + smaller supporting metrics with context
  (deltas, sparklines, vs-projection). Not a uniform row of bare `st.metric` cards: a row of
  figures is a `hero.stat_strip` (Cinzel labels over Plex Mono values, a delta colored by its
  verdict).
- **Charts**: Plotly/Altair themed to `chart*Colors`; explicit axis titles; drop redundant
  legends/colorbars; no pie >4 slices, no 3D.
- **Icons**: Google Material Symbols via `:material/icon_name:` (see §5).

## 4. Table & data rules

- **Right-align numbers, left-align text. Never center numeric columns** (centering causes visual
  wobble and slows digit comparison).
- Sticky/frozen headers on tall tables; on small screens **reduce columns** rather than freezing
  everything.
- 1px light separators or zebra striping — not heavy gridlines. Consistent number formatting
  (thousands separators, fixed decimals, % where due), tabular numerals.
- Conditional formatting / heatmaps (use `chartSequentialColors`) and inline bars to surface
  outliers; sortable + filterable columns. A **diverging** heatmap (correlation, above/below
  average) centers its neutral midpoint on `backgroundColor` with `chartDivergingColors` ends — never
  a light/cream center, which reads as a bright block punched into the dark theme. Tint the outliers,
  not every cell: absolute thresholds, a padded cell, the majority left unpainted.
- Group row actions under a single kebab/dropdown — not a billboard of per-row icons.
- Progressive disclosure: expandable rows, pagination, column hiding. Lead with the primary KPI
  (top-left, F-pattern), push detail into drill-downs.

## 4a. Signature element — the constellation

Correlation rendered as a star map, and the slip editor's primary control. The legs the fit
priced (the ones carrying an `EV`) are a game's stars — the rest wait behind the *deeper* lens — each
**filled with its team's color** (the two sides of the matchup read at a glance) and **sized by
its `EV`** between the lowest and the highest drawn (the strongest legs read biggest). The map
is **static per game** — its stars are the top `DEFAULT_STARS` priced legs by `EV`, with both teams
represented and at most `MAX_PER_PLAYER` per player, fixed in place; a slip leg beyond that
cut still burns as a star, in the place the deeper lens would give it; selecting a leg never re-deals the map — the mains
hold and every other star keeps the main it orbits, and only the picked star's own glyph, grown
to full size, can nudge whoever it touches. A leg in the slip burns at **full color and
opacity**; a candidate is the same color
**desaturated toward gray and dimmed** — selection is alpha + saturation, never an outline (a
gold ring read as a team color). Every star also carries a thin **border for the model's own
Over/Under call** — green for Over, red for Under (`theme.GREEN`/`theme.RED`) — a second,
independent channel from selection above, and never gold. A star the platform **won't pair** with
a slip leg in its game wears an orange **×** (`theme.ORANGE`, the warning intent) on an inert
overlay that keeps its star's opacity and fades in with its lens; its card names the slip leg it
conflicts with. Pairwise correlation |ρ| is the edge weight (gold,
a faint hairline when weak and a bold bright line when strong, dashed when ρ < 0 — "fights the
thesis"); an edge stays hidden until both its stars are in the slip, so the clutter scales with the
slip, not the game. Hovering a star previews the edges that help it, never the ones that fight. A tie draws a line from `MIN_LINE_RHO` up, the same floor in every game. Captions stay
sparse — the slip's stars and the few biggest candidates; every other star's read lives in its hover card. Stars keep a minimum screen distance from one another: a
star that would overlap slides along the drawing to the nearest clear spot on its own side, so
the shape survives at the cost of a few pixels.
Layout is **template-guided and team-anchored**: a game is classified by the shape of its own
correlation graph and dealt one of the bank's sports-object templates, distinct across the whole
night whatever league it belongs to and drawn only from the general library plus that league's own
equipment — never another league's — and its stars take that template's vertices, seated so the gold
ties, always straight lines, run along the drawing as far as they can, the strongest first, each
team held to its own side, a player's tightly-tied legs collapsing to one vertex and exploding back as a knot. Every star sits on the drawing behind it: the vertices and the
line-work joining them follow its silhouette or its own strokes, and a side with more legs than
vertices seats the rest along its half of the drawing's lines, each in the emptiest stretch left. A
game too thin to fill a template keeps the older
**force-directed** layout: each team's most-connected leg pinned to its side, the correlation edges
placing the rest. Either way a cross-matchup leg floats toward the centre and an
unrepresented side leaves its half empty (the both-teams parlay rule, made visual). Legs from
*other* games are never part of the constellation; under the *wider* lens they appear as smaller
stars in the open sky around it — clustered by game, team-coloured, never inside the
constellation's own footprint — and tapping one adds it as a satellite. The *deeper* lens fades
in the game's remaining legs as smaller stars inside the constellation, each beside the main star
it correlates with (or in its team's open space), with its ties drawn; main stars never move for
the deeper lens, and the wider lens only recedes the whole map a little to make room. Within a
lens tier, size and opacity both scale with `EV` (a leg the fit did not price sits at the
floor); every lens star stays under the main-star floor, and a slip leg still burns at full opacity above any
lens star. Both lenses scatter by seeded draw, never a grid and never a ring. Stars are main
lines: an alternate rung of a ladder is drawn only under the deeper lens (or while it is in the
slip), clustered on its main rung, highest `EV` nearest, and sized and lit on its main's own
scale, so a rung of a main star may read as large as a main star of its `EV`. When a deep game's
rungs would crowd the frame, the figure grows taller at the same scale rather than overlapping a
star or cropping one.
In the editor the map is interactive — click a star to add or remove its leg, and hover a star for a card (its
read plus a **Full detail** link into the offer dialog, slip preserved) — with the modebar and
zoom/pan off (it's a map, not a chart). A clicked star lights or dims in the frame it was clicked,
its ties with it, before the server has answered, and its card closes. The card sits beside its
star and lets presses through to any star beneath it until the pointer has rested on that star,
so a quick run of clicks never lands on a card. Switching lenses animates both ways: *deeper*
fades its stars and ties in, and back out; *wider* glides the map into its receded pose, or back
out to full size, while the other games' sky fades in or out. Only a lens change animates, and
`prefers-reduced-motion` turns all of it off. Beneath the stars sits the one **decoration layer** that is
*not* data: the dealt template's art (licence-cleared clip art filtered to a faint, blurred
light-blue drawing, at the §3 ambient ceiling), its engraved outline, and faint filler stars on the
vertices no leg claimed; a template with no art yet draws the outline alone. The gold ties draw
above it and under every star. It goes
**uncaptioned** — a shape that has to be told to you isn't reading, so the drawing carries its own
name or it doesn't earn one; the licence credit under the map names artists, never the shape. It is engraving, never gold —
gold stays the correlation-edge color alone, so no engraved stroke can be misread as a ρ tie — it
carries no `customdata` and is inert to click and hover, and a game with no template draws none of it. Everything else here *is* data: use the map on the slip
editor, Game pages, and parlay detail, keep it on `backgroundColor`, never let it crowd a table. It
is the brand's signature; treat its grammar — star = leg, **fill = team**, **size = EV**,
**brightness = in the slip**, **border = over/under**, **× = won't pair**, edge = correlation — as FIXED. Team fills come from
`team_assets.json` via `theme.team_colors(league, code)`; an unmapped code gets the neutral
gray fallback. Team fills are never gold — gold is the correlation-edge color. A game line's
star keeps the grammar (owner-locked, [dfs-products §4](docs/handoffs/dfs-products.md)): a team
or matchup line fills with the team it backs; a game total, which backs no team, fills with a
gradient of both teams' primary colors and sits centre-anchored between the two sides; line
stars stay outside the per-player and per-team caps, one to a question (a window's winner, its
spread, its total: the highest-`EV` side is the star and the others wait behind *deeper*), draw no edge until a pair model prices
them, and draw no border until a model calls their side. A line's star is plotly's four-point
`star-diamond` where a player's is the five-point `star` (owner, 12-19), so the two kinds read
apart at a glance.

## 4b. Table skin — the Obsidian Tablet, and the AG-Grid iframe

The themed `streamlit-aggrid` stat grids (everything through `dashboard/components/grid.py`) wear the
**Obsidian Tablet** skin (owner-selected): a polished dark-glass slab — a
`secondaryBackgroundColor → backgroundColor` gradient — inside a gold hairline frame with corner
brackets, under engraved small-caps headers, over 1px gold-etched row separators, with a faint top
sheen. It introduces **no new colors**: the slab is the surface/background tokens; the frame, rules,
and row hover are the gold token as *chrome* (never a data mark, §2); the header ink is the neutral
gray token. The skin is a FLEXIBLE table treatment (§7): the Board, the Receipts record grid, Lab
Diagnostics and the gate matrix wear it; the Games leg tables, Lab Correlations/Training, the
deep-dive tabs and the strategy simulator stay on `st.dataframe`. The FIXED tokens above bind inside
it either way.

**AG-Grid renders in an iframe**, which drives the theming constraints below. The `grid.py` comments
are the canonical detail; a designer needs the shape:
- The skin is injected through st-aggrid's `custom_css` on `.ag-root-wrapper`, not a page-level
  wrapper — CSS on the parent document can't reach inside the iframe, so the frame lives on the
  grid's own DOM.
- The page's fonts **do not cross into the iframe**, so the skin's sheet loads its own: `Cinzel`
  headers, `Spectral` text, `IBM Plex Mono` numerals, right-aligned (§4). Until they land the
  header is a generic serif that small-caps, tracking and the engrave text-shadow carry.
- An SVG cellRenderer must be a **class exposing `getGui()`** — a plain-function renderer's SVG
  renders as escaped text in AG-Grid 34. Row hover drives AG-Grid's own `--ag-row-hover-color`
  variable (plus a gold first-cell rail), not `.ag-row-hover { background }` (v34's `::before`
  overlay covers it).
- A passing golden on the emitted `custom_css` / `gridOptions` is **necessary but not sufficient** —
  the same dict can pass the test and still render wrong in the iframe. Every grid change needs a
  live browser check.

## 5. Iconography

Material Symbols only, via the `:material/icon_name:` shortcode (works in Markdown, labels, and many
widget `icon=` params). **Emoji are banned as functional iconography** — section headers, nav, button
glyphs, status badges. For status that needs color, use Streamlit semantic colored text
(`:red[Strong]` / `:orange[Moderate]` / `:gray[Mild]`) — color **and** text, never color alone. Real
team/sport marks: inline SVG recolored via `currentColor`.

## 6. NEVER (these are the "AI slop" tells)

- **NEVER** use Inter, Roboto, Arial, Open Sans, Lato, or bare system fonts. (The sanctioned set is
  Spectral body, Cinzel labels, Cormorant Garamond headlines, IBM Plex Mono numerals — nothing else.)
- **NEVER** use purple/violet gradients (on light or dark).
- **NEVER** use the default Streamlit red `#FF4B4B` as primary.
- **NEVER** use emoji as icons or section headers.
- **NEVER** use `st.balloons()` / `st.snow()`.
- **NEVER** render a uniform row of default `st.metric` cards as the hero.
- **NEVER** center-align numeric columns.
- **NEVER** invent off-scale spacing, radii, or colors — use the tokens.
- **NEVER** theme via inline CSS when `config.toml` can do it.
- **NEVER** set numeric/data content in a text face — not the Spectral body serif, not the
  Cinzel/Cormorant display faces. Numerals are always Plex Mono.
- **NEVER** ship an AI-generated image; ambient art is stock/commissioned, license cleared by the
  owner before the file lands.

## 7. FIXED vs FLEXIBLE

**FIXED** (never alter): the color palette (gold included), the fonts (Spectral body + Plex Mono
numerals; Cinzel labels + Cormorant Garamond headlines as the celestial chrome), spacing scale, radius,
chart palettes, the constellation grammar (§4a), the ambient-imagery rules (§3), and every NEVER
rule in §6.

**FLEXIBLE** (experiment freely): layout composition, which chart type fits the data, micro-
interactions, information density *within* the spacing scale, and whether a view leans on cards vs
tables. Experiment in the FLEXIBLE zone; never touch a FIXED token. If a case isn't covered, pick
from the defined scale or ask — do not invent.

## 8. Accessibility

- Colorblind-safe palette (≈1 in 12 men have a color-vision deficiency). Never rely on color alone —
  pair with text, icon, or position.
- Contrast: WCAG AA (4.5:1 for text). The dark tokens above clear it; keep it that way for any new
  surface.
- Keep to the 2–3 semantic colors + neutral gray scale. Preserve visible focus states.

## 8a. Mobile (Phase M)

The money loop (Tonight → Games → slip → stakes) renders a phone experience behind
`viewport.is_mobile()` (User-Agent; `?m=1` override) plus one `@media (max-width: 767px)`
block in `theme.APP_CSS` — `theme.MOBILE_MAX_PX` is the single breakpoint. Mobile chrome:
top nav (Streamlit natively collapses it into the sidebar drawer on phone-portrait widths),
the slip dock (fixed bottom bar + sheet, gold hairline, surface tokens), Board offer cards
in place of the AG-Grid, and the constellation touch flow (tap → docked card, second tap /
card button toggles — selection stays alpha + saturation, §4a grammar unchanged; the touch
size floor scales stars, never reorders them). A Board card and the offer-detail header lead
with the player's headshot disc (`assets.headshot_disc`: the cached face, else initials; a line
has none). Receipts/Lab keep desktop layouts, but Simulation health's checks
table shows Status, Check and Detail alone on a phone. Desktop
rendering is pixel-unchanged; every mobile difference gates on `is_mobile()` or the media
block.

## 9. References

- [docs/dashboard_ux_redesign.md](docs/dashboard_ux_redesign.md) — the UX redesign spec (surfaces,
  slip rail, deep-dive v2, naming map, ambient-imagery slot map + artist brief).
- [.claude/skills/frontend-design/SKILL.md](.claude/skills/frontend-design/SKILL.md) — Anthropic's
  frontend-design skill (the named bans, at the agent level).
- Streamlit theming reference (bundled): `streamlit/.agents/skills/developing-with-streamlit/references/theme.md`.
- Refactoring UI (design in grayscale first, hierarchy via size+weight+color); USWDS design tokens.
