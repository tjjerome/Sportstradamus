/* Slip-float component frontend: hand-authored, no build step.
 *
 * A phone floats only a <video> over other apps (picture-in-picture), so a slip is drawn on a
 * canvas, the canvas streams into a muted video, and a tap on an app's button sends that video
 * to the picture-in-picture window. The window's skip buttons (the Media Session's
 * previoustrack / nexttrack) walk that app's slips. Every word on the canvas comes from Python
 * (slip_float_component.float_payload); nothing goes back, so floating never reruns the app.
 */
(function () {
  "use strict";

  const RENDER_EVENT = "streamlit:render";
  const FRAME_PAD = 4;
  // Canvas pixels across: about twice a phone's widest floating window, so the text stays
  // sharp when the window is pinched large.
  const WIDTH = 720;
  const PAD = 28;
  const HEAD_H = 72;
  const ROW_H = 80;
  const HEAD_FONT = 30;
  // A leg's label shrinks from the row size to the floor before it is squeezed to fit.
  const ROW_FONT = 44;
  const ROW_FONT_MIN = 28;
  const FONT_STEP = 2;
  const GAP = 20;
  // Android refuses a picture-in-picture window wider than 2.39:1.
  const MAX_ASPECT = 2.39;
  // A canvas stream sends a frame only when the canvas is drawn on: redraw on a timer so the
  // window never runs dry behind another app, and so the webfont lands if it loaded late.
  const KEEPALIVE_MS = 1000;
  // What the note says when the window does not open, by the name of the error the browser
  // gave. A browser with no picture-in-picture has no requestPictureInPicture to call, which is
  // a TypeError; any other error shows its own message.
  const NO_WINDOW = "This browser has no floating window (picture-in-picture).";
  const FAILURES = {
    TypeError: NO_WINDOW,
    NotSupportedError: NO_WINDOW,
    SecurityError: "This page is not allowed to open a floating window.",
    NotAllowedError: "The browser asked for a fresh tap. Tap the app again.",
    InvalidStateError: "The slip's picture was not ready. Tap the app again.",
  };
  const OTHER_FAILURE = "The floating window did not open: ";

  const wrap = document.getElementById("wrap");
  const appsBox = document.getElementById("apps");
  const note = document.getElementById("note");
  const video = document.getElementById("video");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const css = window.getComputedStyle(document.documentElement);
  canvas.width = WIDTH;

  let payload = {}; // app -> its slips
  let app = null; // the app whose slips float, null while nothing floats
  let at = 0; // index of the slip on the canvas
  let timer = null;

  function post(msg) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true }, msg), "*");
  }
  function setFrameHeight() {
    const height = Math.ceil(wrap.getBoundingClientRect().height) + FRAME_PAD;
    post({ type: "streamlit:setFrameHeight", height: height });
  }

  function token(name) {
    return css.getPropertyValue(name).trim();
  }
  function font(size) {
    return "500 " + size + 'px "IBM Plex Mono", monospace';
  }

  function drawLeg(leg, y) {
    const tail = leg.line ? " " + leg.line : "";
    ctx.font = font(ROW_FONT);
    ctx.textAlign = "right";
    ctx.fillStyle = token("--text");
    ctx.fillText(tail, WIDTH - PAD, y);
    const sideRight = WIDTH - PAD - ctx.measureText(tail).width;
    // The window is a surface panel and its text shrinks with it: the red that clears AA there.
    ctx.fillStyle = token(leg.side === "O" ? "--green" : "--redtext");
    ctx.fillText(leg.side, sideRight, y);
    const room = sideRight - ctx.measureText(leg.side).width - GAP - PAD;
    let size = ROW_FONT;
    while (size > ROW_FONT_MIN && ctx.measureText(leg.label).width > room) {
      size -= FONT_STEP;
      ctx.font = font(size);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = token("--text");
    ctx.fillText(leg.label, PAD, y, room);
  }

  function draw() {
    const slips = payload[app];
    const slip = slips[at];
    const height = Math.max(
      HEAD_H + slip.legs.length * ROW_H + PAD,
      Math.ceil(WIDTH / MAX_ASPECT)
    );
    if (canvas.height !== height) {
      canvas.height = height;
    }
    ctx.fillStyle = token("--surface");
    ctx.fillRect(0, 0, WIDTH, height);
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.font = font(HEAD_FONT);
    ctx.fillStyle = token("--gray");
    const head = app + " " + (at + 1) + "/" + slips.length + " · " + slip.head;
    ctx.fillText(head, PAD, HEAD_H / 2, WIDTH - 2 * PAD);
    ctx.fillStyle = token("--border");
    ctx.fillRect(PAD, HEAD_H - 2, WIDTH - 2 * PAD, 2);
    slip.legs.forEach(function (leg, i) {
      drawLeg(leg, HEAD_H + ROW_H * (i + 0.5));
    });
  }

  function drawButtons() {
    // The rebuild removes the button the keyboard is on, so its replacement takes the focus.
    const focused = document.activeElement.dataset.app;
    while (appsBox.firstChild) {
      appsBox.removeChild(appsBox.firstChild);
    }
    Object.keys(payload).forEach(function (name) {
      const button = document.createElement("button");
      button.className = name === app ? "app active" : "app";
      button.dataset.app = name;
      button.textContent = name + " · " + payload[name].length;
      button.setAttribute("aria-label", button.textContent + ", float over the app");
      button.setAttribute("aria-pressed", name === app);
      button.addEventListener("click", function () {
        floatApp(name);
      });
      appsBox.appendChild(button);
      if (name === focused) {
        button.focus();
      }
    });
  }

  function step(delta) {
    const count = payload[app].length;
    at = (at + delta + count) % count;
    draw();
  }

  function stop() {
    window.clearInterval(timer);
    navigator.mediaSession.setActionHandler("previoustrack", null);
    navigator.mediaSession.setActionHandler("nexttrack", null);
    video.srcObject.getTracks().forEach(function (track) {
      track.stop();
    });
    video.srcObject = null;
    app = null;
    drawButtons();
  }

  function openWindow() {
    note.hidden = true;
    video.srcObject = canvas.captureStream();
    timer = window.setInterval(draw, KEEPALIVE_MS);
    navigator.mediaSession.setActionHandler("previoustrack", function () {
      step(-1);
    });
    navigator.mediaSession.setActionHandler("nexttrack", function () {
      step(1);
    });
    // The tap's permission to open the window outlives the short wait for the first frame.
    video
      .play()
      .then(function () {
        return video.requestPictureInPicture();
      })
      .catch(function (error) {
        console.error(error);
        stop();
        note.textContent = FAILURES[error.name] || OTHER_FAILURE + error.message;
        note.hidden = false;
        setFrameHeight();
      });
  }

  function floatApp(name) {
    const floating = app !== null;
    app = name;
    at = 0;
    drawButtons();
    if (!floating) {
      openWindow();
    }
    draw();
  }

  video.addEventListener("leavepictureinpicture", stop);

  // A rerun re-sends the payload: the video is left alone so the window stays open, and the
  // canvas follows a slip that was edited or deleted behind it.
  function render(args) {
    payload = args.payload;
    if (app !== null && !payload[app]) {
      document.exitPictureInPicture();
    } else if (app !== null) {
      at = Math.min(at, payload[app].length - 1);
      draw();
    }
    drawButtons();
    setFrameHeight();
  }

  window.addEventListener("message", function (event) {
    if (event.data && event.data.type === RENDER_EVENT) {
      render(event.data.args || {});
    }
  });
  post({ type: "streamlit:componentReady", apiVersion: 1 });
})();
