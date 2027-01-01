# slip_float_component

A read-only Streamlit component for the sidebar shelf: a locked slip's summary in a window that
floats over the Underdog or Sleeper app while the slip is typed in there. It exists because a
phone browser can draw over another app only through the picture-in-picture window, and that
window takes a `<video>`.

## No build step

`build/` is **hand-authored static files**, committed as-is, like `line_slider_component`:

- `build/index.html`: the app buttons, the one-pixel muted video and token-mirrored CSS
  (DESIGN.md §2). `main.js` reads the canvas's colours off the same CSS variables.
- `build/main.js`: vanilla ES6. Speaks the Streamlit `postMessage` protocol
  (`streamlit:componentReady` / `streamlit:render` / `streamlit:setFrameHeight`); no
  `setComponentValue`, so nothing reruns Python.

## Contract

Python passes `float_payload`'s dict as `payload`: app name to that app's slips, the default
app first, each app's slips in the shelf's order (newest first). A slip is `{head, legs}`:

- `head`: entry type and stake (`Flex · $12.50`).
- `legs`: each `{label, side, line}`. `label` is last name and market (`Brunson Points`), `side`
  is `O` or `U`, and `line` is blank on the market's main line, which the app opens on. A leg on
  an alternate line carries it, and so does a leg the board no longer holds, since nobody can
  say that one is the main line. A team, matchup or game line is its whole `leg_label` with
  `side` and `line` blank.

## How it floats

- A tap on an app's button draws that app's first slip on a canvas, streams the canvas into the
  video (`captureStream`) and calls `requestPictureInPicture` inside the tap.
- The window's skip buttons are the Media Session's `previoustrack` / `nexttrack` actions; each
  redraws the canvas for the neighbouring slip, wrapping at the ends.
- The canvas is redrawn every second (`KEEPALIVE_MS`): a canvas stream sends a frame only when
  the canvas is drawn on.
- A rerun re-sends the payload and leaves the video alone, so the window stays open. If the
  floated app's last slip is deleted the window closes.
- The canvas is 720 px wide and at least 720 / 2.39 tall: Android refuses a wider window.
- A window that does not open leaves a one-line note under the buttons that says why
  (`FAILURES`, by the error's name): the browser has no picture-in-picture, the page is not
  allowed one, the tap had expired, or the picture was not ready. Any other error shows its own
  message.

## Checking it

Python tests cover the payload (`tests/golden/test_slip_builder.py`) and that `main.js` calls
only what it defines (`tests/golden/test_constellation.py`). The window itself needs a browser:
headless Chromium enters picture-in-picture, so a playwright probe can read
`document.pictureInPictureElement` and the video's frame inside the component's iframe. The
skip buttons and the look over another app can only be checked on the phone.
