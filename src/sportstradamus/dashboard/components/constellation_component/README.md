# constellation_component

A bidirectional Streamlit component for the slip-editor constellation. It exists because
`st.plotly_chart` exposes no hover event and `st.components.v1.html` can't return a value, but
the constellation answers the pointer **client-side** — faint-on-hover edges, a rich hover card,
a star that lights the moment it's clicked, animated lenses — *and* reports clicks and
`Full detail` to Python.

## No build step

`build/` is **hand-authored static files**, committed as-is — there is no npm / node / bundler
in this repo or on the production box:

- `build/index.html` — loads plotly.js, Cinzel, Spectral and IBM Plex Mono from CDN, holds
  the stacked map layers and the hover-card markup with token-mirrored CSS, and pulls in `main.js`.
  If the plotly download fails, `main.js` shows one line in the frame saying so (`#failed`)
  in place of a blank map.
- `build/main.js` — vanilla ES6. Speaks the Streamlit `postMessage` protocol directly
  (`streamlit:componentReady` / `streamlit:render` / `streamlit:setComponentValue` /
  `streamlit:setFrameHeight`), draws the layers, and handles hover, clicks and lens motion.

To change behavior, edit those files and reload the dashboard — there is nothing to compile,
and no JS test runner either: `tests/golden/test_constellation.py` only catches calls
to functions that don't exist, so check everything else live in a browser. `__init__.py`
declares the component against `build/` and exposes
`render_constellation(fig, *, key, ack, sparks, moves, shots, bans, on_change, mobile=False)`.

## Contract

### Figure

- Python passes the plotly figure as `figure_json` (`fig.to_json()`). The star traces —
  `candidate`, `active`, `game`, `deep` and `wider` — carry `customdata`
  `[key, player, market, bet, line, win, boost, ev, model_win, model_ev, in_slip]`: `win` and
  `ev` are the fitted win chance and EV (`null` on a leg the fit did not price), `model_win` and
  `model_ev` the model's own (`null` on a leg no model prices: every line). A team, matchup or
  game line's star goes on past `in_slip` with `[level, book, sim, codes]`: its Market Level,
  its book and simulation chances (`null` where absent), and the team codes its card shows
  (both, away first, for a game line). Its `player` is its label, e.g. `NYK +4.5 Spread`.
- A game line's stars ride the `game` trace, which can hold slip stars and candidates side by
  side, so its opacity and caption colour are per point. Each wears a horizontal
  `marker.gradient` from the left team's colour (`marker.color`) to the right one's
  (`marker.gradient.color`); a `deep` or `wider` trace holding a game line wears one per point.
- All but `wider` also carry a per-point `meta`: the colour each star wears while a click flips
  it (the team colour for `candidate`, `deep` and an unlit `game` star, the desaturated one for
  `active` and a lit `game` star) as a list, or as `{color, gradient}` with both ends on a
  trace that wears a gradient. A star the platform won't pair with the slip wears an × from an
  overlay trace named `<host>_banned`, which has no `customdata`.
- `layout.meta` (absent from an empty figure) is `{edges, dim_alpha, focus_scale}`.
  Each edge is `{a, b, x, y, width, dash, opacity, base, lit, lens}`: its stars' keys, its data
  coordinates, its stroke width, `"dot"` or `"solid"`, the server's opacity, the opacity outside
  the slip, the one when both stars are in it, and whether the "look deeper" lens owns it. List order is draw
  order.

### Layers

`main.js` draws the figure as three stacked layers:

1. **Engraving** — a `staticPlot` graph of the `decoration` traces, `layout.images` and
   `layout.shapes`. It re-plots only when those, the height or the axis ranges change.
2. **Edges** — an SVG `<line>` per edge record, the lens ties in their own group beneath.
3. **Stars** — the interactive graph of every other trace, with `layout.annotations`. Its
   trace names are unique, and `main.js` sets `uid = name` on each (plotly.py strips `uid`
   from `to_json`) so a trace keeps its `<g class="trace<uid>">` across reacts.

Both graphs share the height, margins and axis ranges. Edges, the click resolver, the desktop
card and the wider glide read plotly's private axis maths (`_fullLayout.xaxis._offset +
xaxis.l2p(x)`), and the glide also reads plotly's SVG (each marker's `transform`, each
caption's bound datum). Both hold only because `index.html` pins plotly.js at 2.27.0: re-check
edge alignment, clicks and the wider glide live before bumping it.

### Intents and ack

- A click paints its star and ties at once and records an intent. The component then sends
  `{seq, lit, detail}`. `seq` rises on every send (`max(seq + 1, Date.now())`, so it keeps
  rising across an iframe remount); `lit` maps every unacknowledged intent's star key to lit or
  not; `detail` is the star whose **Full detail** was pressed, else null.
- Python applies the value idempotently and passes the last `seq` it applied back as `ack` (0
  before any click). Each render drops the intents at or below `ack` and repaints the rest, so a
  render that predates a click never flickers its star, and a value Streamlit drops lands with
  the next one.
- Paint rule: a star is lit by its pending intent, else by `in_slip`. A star whose intent
  contradicts `in_slip` wears its `meta` look (both gradient ends where it has them) at
  `dim_alpha` when it is in the slip, else at opacity 1 (`candidate`, `deep`, `game`), or
  hides until Python redraws it (`wider`). An edge touching an intent
  shows `lit` when both its stars are lit, else its `base`; every other edge keeps its
  `opacity`. Hover lifts a star's solid edges to at least 0.45 of their `lit`; a dotted one
  never previews.
- A click finds its star from its own coordinates, by plotly's closest-point rule (within
  20 px of a marker's edge), not from `plotly_click`, whose hover data plotly refreshes at most
  once per 50 ms, so a quick second click named the first star again. Presses never reach
  plotly's drag handler (the map never drags), which adds a click of its own to every press.

### Card carrier and the other args

- `sparks`, `moves` and `shots` are not component args. `render_constellation` writes them into
  a hidden `st.html` carrier as `window.__cstCards` (its docstring says why), and `main.js`
  reads `window.parent.__cstCards` when a card opens. `sparks` and `moves` map a star's key to
  its card's last-five and line-movement SVG; `shots` maps a player's name to a headshot data
  URI. A key with no `sparks` entry keeps the scar, one with no `moves` entry draws no row, and
  a player with no `shots` entry gets the initials disc. A line's card shows its team codes in
  that disc, names the line by its label, and reads `Fit · Book · Sim` where a player's reads
  `Model win · Model EV`; a `null` chance reads "—".
- `bans` maps a star's key to its "won't pair" row text; no entry, no row.
- `mobile` switches to the touch flow: the first tap docks the card and previews the star's
  solid edges, a second tap on that star or the card's button toggles it, a tap on empty sky
  dismisses the card, and the frame grows so the card clears the map. On desktop the card sits
  beside its star, never over it, and a click on a star hides it. A fresh card lets presses
  through to the stars beneath it; it takes the pointer, for hover-to-stay and **Full detail**,
  only once the pointer has rested on its star for 350 ms.

### Keyboard

- The map takes focus, its ring drawn inside the stage. The arrows walk the stars left to
  right, each showing its card and its ties; Enter or Space toggles the star, whose card stays
  open across the rerun; Tab goes on to the card's buttons; Escape closes the card. `#said`, a
  visually hidden status line, reads each star's leg, EV and slip state to a screen reader. A
  press or a hover hands the map back to the pointer.

### Motion and height

- A lens change animates with WAAPI opacity and CSS transforms, never `Plotly.restyle`:
  "look deeper" fades its stars and ties in, and out before the redraw; "look wider" fades the
  other games' sky and glides the map between its full and receded poses (`focus_scale`).
  Python scales the engraving by `focus_scale` but lays the stars out afresh at their own
  sizes, so the engraving recedes as one piece while each star, caption, × and tie end travels
  on its own, translate only, from where the old figure drew it. A render that arrives while
  lens motion plays waits for it to settle, and only the latest such render is drawn. A click
  never animates, and `prefers-reduced-motion` turns all motion off.
- A render whose `figure_json`, `ack`, `mobile` and `bans` all equal the last render's does
  nothing: Streamlit re-sends unchanged args after a frame-height change, and drawing them again
  would redraw the map for nothing and close a docked card.
- Every other render first posts a frame height of `layout.height` + 8, plus the phone's card
  pads, and only ever grows it there; the exact height follows once the last render's motion
  settles.
