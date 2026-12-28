# line_slider_component

A read-only Streamlit component for the offer-detail dialog's Model tab: the player-market's fit
curve as an alt-line explorer. The user drags the white line across the curve, or presses a
button for a line the offer's app posts, and the readout follows: each side's win chance, the
least boost that makes the side +EV, and at a posted line the app's own boosts.
It exists because an Altair chart can only move its line through a rerun per step.

## No build step

`build/` is **hand-authored static files**, committed as-is, like `astrolabe_component`:

- `build/index.html`: the svg, the readout (Under | Line | Over, the way the chart reads left to
  right) and the rung row, with token-mirrored CSS (DESIGN.md §2).
- `build/main.js`: vanilla ES6. Speaks the Streamlit `postMessage` protocol
  (`streamlit:componentReady` / `streamlit:render` / `streamlit:setFrameHeight`); no
  `setComponentValue`, so nothing reruns Python.

## Contract

Python passes `deep_dive_ladder.slider_payload`'s dict as `payload`:

- `bins`: `[low, high, chance]` of each drawn bin of the curve.
- `stops`: every line the drag snaps to, each `{line, over, under, push, min_over, min_under}`:
  the push-voided win chances (the Board's stamped Win % at a posted line), the push chance,
  and the least boost that clears 1.0 EV as one pick of the Board's 3-pick Power entry
  (`null` where the side never wins).
- `rungs`: the offer app's posted lines, each `{line, over, under}`, a side
  `{boost, ev}` with the Board's EV, or `null` where the app does not post it.
- `line` (where the drag starts), `projection` (the median), `consensus` (or `null`),
  `market`, `mobile`.

A rerun with the same `line` keeps the line where the user left it; a new `line` (another
offer) resets it.

## Look

- Bars are green over the line, red under, gray on it (a push), recoloured as the line moves;
  gray solid rule is the consensus line, the white triangle the projection (no label).
- A rung button shows its line and a gem for its better side: ▲/▼ names the side, the gem
  fills green with the side's EV over break-even (full at +10%, `EV_CROWN`), hollow gray when
  neither side clears 1.0. The active button wears the gold border, DESIGN §2's active state.
- Under each side's win chance, a boost gauge on a log scale (`GAUGE_LO` to `GAUGE_HI`): the
  track turns from red to green at the white notch, the least +EV boost, labelled above; at a
  posted line the app's boost sits on it as a dot, green or red by the zone it lands in,
  labelled below.
- On a phone (`mobile`) the chart is shorter, drops its axis title, and the rung buttons run in
  one horizontally scrolling row with the active one centred. `touch-action: pan-y` keeps a
  vertical swipe scrolling the dialog while a horizontal drag moves the line.
- The knob takes focus: the arrows step one stop, Home and End go to the first and last.
