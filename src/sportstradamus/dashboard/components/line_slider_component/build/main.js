/* Line-slider component frontend: hand-authored, no build step.
 *
 * Speaks the Streamlit <-> iframe postMessage protocol directly and draws the Model tab's fit
 * curve off the plain `payload` dict Python passes (deep_dive_ladder.slider_payload). The white
 * line drags across the curve and snaps to `payload.stops`; the readout and the bars' colours
 * follow it. Every number comes from Python: this file only looks stops and rungs up. Nothing
 * goes back to Python, so a drag never reruns the dialog.
 */
(function () {
  "use strict";

  const RENDER_EVENT = "streamlit:render";
  const SVG_NS = "http://www.w3.org/2000/svg";
  // Desktop and phone chart heights (px) and the plot's margins inside the svg.
  const HEIGHT = 220;
  const HEIGHT_MOBILE = 160;
  const MARGIN = { top: 26, right: 12, bottom: 30, left: 40 };
  // An x axis aims at this many ticks across a desktop chart, fewer on a phone.
  const TICKS = 8;
  const TICKS_MOBILE = 5;
  // A gem fills fully at +10% EV, the astrolabe's EV crown, and is never fainter than this.
  const EV_CROWN = 0.1;
  const GEM_FLOOR = 0.35;
  const FRAME_PAD = 4;
  // The boost gauges run on a log scale between these multipliers (an app's boosts and the
  // break-even of a fair coin flip fall inside); a boost past either end pins there.
  const GAUGE_LO = 0.5;
  const GAUGE_HI = 3;
  const GAUGE_W = 156;
  const GAUGE_H = 38;
  // Room at each end for a pinned boost's label, centred on its mark.
  const GAUGE_PAD = 18;

  const wrap = document.getElementById("wrap");
  const svg = document.getElementById("chart");
  const rungsBox = document.getElementById("rungs");
  const out = {
    winUnder: document.getElementById("win-under"),
    winOver: document.getElementById("win-over"),
    subUnder: document.getElementById("sub-under"),
    subOver: document.getElementById("sub-over"),
    line: document.getElementById("line-value"),
    lineSub: document.getElementById("line-sub"),
  };

  let payload = null;
  let at = 0; // index into payload.stops of the line on screen
  let startLine = null; // the payload's own line, which resets `at` when it changes
  let scale = null; // value <-> pixel maps of the last draw
  let bars = []; // [rect, centre] of the last draw
  let lineParts = null; // the app line's svg nodes
  let drawnWidth = 0; // the svg's width at the last draw

  function post(msg) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true }, msg), "*");
  }
  function setFrameHeight() {
    const height = Math.ceil(wrap.getBoundingClientRect().height) + FRAME_PAD;
    post({ type: "streamlit:setFrameHeight", height: height });
  }
  // The webfonts land after the first measure and a dialog tab renders hidden: follow every
  // change of the content's size, not just the renders.
  new window.ResizeObserver(setFrameHeight).observe(wrap);

  function node(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs).forEach(function (name) {
      el.setAttribute(name, attrs[name]);
    });
    parent.appendChild(el);
    return el;
  }

  function pct(p) {
    return (p * 100).toFixed(1) + "%";
  }
  function signedPct(ev) {
    const gain = (ev - 1) * 100;
    return (gain >= 0 ? "+" : "−") + Math.abs(gain).toFixed(1) + "%";
  }
  function boostText(boost) {
    return boost.toFixed(2) + "×";
  }
  function lineText(line) {
    return Number(line.toFixed(2)).toString();
  }

  function niceStep(span, ticks) {
    const raw = span / ticks;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const steps = [1, 2, 5, 10];
    const pick = steps.find(function (s) {
      return s * mag >= raw;
    });
    return Math.max(1, pick * mag);
  }

  function nearestStop(value) {
    let best = 0;
    payload.stops.forEach(function (stop, i) {
      if (Math.abs(stop.line - value) < Math.abs(payload.stops[best].line - value)) {
        best = i;
      }
    });
    return best;
  }

  function rungAt(line) {
    return payload.rungs.find(function (r) {
      return r.line === line;
    });
  }

  function draw() {
    const focused = svg.contains(document.activeElement);
    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }
    const mobile = payload.mobile;
    const width = svg.clientWidth || 600;
    drawnWidth = svg.clientWidth;
    const height = mobile ? HEIGHT_MOBILE : HEIGHT;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("height", height);
    const binsData = payload.bins;
    const lo = binsData[0][0];
    const hi = binsData[binsData.length - 1][1];
    const top = Math.max.apply(
      null,
      binsData.map(function (b) {
        return b[2];
      })
    );
    const plotW = width - MARGIN.left - MARGIN.right;
    const plotH = height - MARGIN.top - MARGIN.bottom;
    scale = {
      x: function (v) {
        return MARGIN.left + ((v - lo) / (hi - lo)) * plotW;
      },
      v: function (px) {
        return lo + ((px - MARGIN.left) / plotW) * (hi - lo);
      },
      y: function (p) {
        return MARGIN.top + plotH - (p / (top * 1.08)) * plotH;
      },
    };
    const base = scale.y(0);

    [0.5, 1].forEach(function (f) {
      const p = top * f;
      node("line", { class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: scale.y(p), y2: scale.y(p) }, svg);
      const label = node("text", { x: MARGIN.left - 6, y: scale.y(p) + 3, "text-anchor": "end" }, svg);
      label.textContent = (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%";
    });

    bars = binsData.map(function (b) {
      const rect = node(
        "rect",
        {
          class: "bar",
          x: scale.x(b[0]) + 0.5,
          width: Math.max(1, scale.x(b[1]) - scale.x(b[0]) - 1),
          y: scale.y(b[2]),
          height: Math.max(0, base - scale.y(b[2])),
        },
        svg
      );
      const centre = (b[0] + b[1]) / 2;
      node("title", {}, rect).textContent = lineText(Math.max(centre, 0)) + ": " + pct(b[2]);
      return [rect, centre];
    });

    const step = niceStep(hi - lo, mobile ? TICKS_MOBILE : TICKS);
    for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
      const tick = node("text", { x: scale.x(t), y: base + 14, "text-anchor": "middle" }, svg);
      tick.textContent = lineText(t);
    }
    if (!mobile) {
      const title = node("text", { x: MARGIN.left + plotW / 2, y: height - 2, "text-anchor": "middle" }, svg);
      title.textContent = payload.market;
    }

    if (payload.consensus !== null) {
      const cx = scale.x(payload.consensus);
      node("line", { class: "consensus", x1: cx, x2: cx, y1: MARGIN.top, y2: base }, svg);
    }

    const px = scale.x(payload.projection);
    node("path", { class: "proj", d: "M" + (px - 6) + " " + base + "h12l-6 -9z" }, svg);

    const rule = node("line", { class: "app-line", y1: MARGIN.top - 6, y2: base }, svg);
    const hit = node(
      "g",
      {
        class: "knob-hit",
        tabindex: "0",
        role: "slider",
        "aria-label": "Line",
        "aria-valuemin": payload.stops[0].line,
        "aria-valuemax": payload.stops[payload.stops.length - 1].line,
      },
      svg
    );
    const knob = node("circle", { class: "knob", r: mobile ? 9 : 7, cy: MARGIN.top - 6 }, hit);
    const label = node("text", { class: "knob-label", y: MARGIN.top - 17, "text-anchor": "middle" }, svg);
    hit.addEventListener("keydown", onKey);
    lineParts = { rule: rule, knob: knob, label: label, hit: hit };
    place();
    if (focused) {
      hit.focus();
    }
  }

  function place() {
    const stop = payload.stops[at];
    const x = scale.x(stop.line);
    lineParts.rule.setAttribute("x1", x);
    lineParts.rule.setAttribute("x2", x);
    lineParts.knob.setAttribute("cx", x);
    lineParts.label.setAttribute("x", x);
    lineParts.label.textContent = lineText(stop.line);
    lineParts.hit.setAttribute("aria-valuenow", stop.line);
    lineParts.hit.setAttribute(
      "aria-valuetext",
      lineText(stop.line) + ", under " + pct(stop.under) + ", over " + pct(stop.over)
    );
    bars.forEach(function (bar) {
      const side = bar[1] > stop.line ? "Over" : bar[1] < stop.line ? "Under" : "Push";
      bar[0].setAttribute("data-side", side);
    });
    readout(stop);
  }

  function gaugeX(boost) {
    const t = (Math.log(boost) - Math.log(GAUGE_LO)) / (Math.log(GAUGE_HI) - Math.log(GAUGE_LO));
    return GAUGE_PAD + Math.min(1, Math.max(0, t)) * (GAUGE_W - 2 * GAUGE_PAD);
  }

  // A side's boost gauge: the track turns from red to green at the least +EV boost (the
  // notch), and a posted boost sits on it as a dot in the colour of the zone it lands in.
  function gauge(stop, rung, side) {
    const need = stop["min_" + side];
    if (need === null) {
      return "";
    }
    const posted = rung ? rung[side] : null;
    const n = gaugeX(need);
    const end = GAUGE_W - GAUGE_PAD;
    let svgText =
      '<svg class="gauge" viewBox="0 0 ' + GAUGE_W + " " + GAUGE_H + '" width="' + GAUGE_W +
      '" height="' + GAUGE_H + '">' +
      '<rect class="zone-bad" x="' + GAUGE_PAD + '" y="14" width="' + (n - GAUGE_PAD) + '" height="6"/>' +
      '<rect class="zone-good" x="' + n + '" y="14" width="' + (end - n) + '" height="6"/>' +
      '<line class="notch" x1="' + n + '" x2="' + n + '" y1="11" y2="23"/>' +
      '<text class="need" x="' + n + '" y="9" text-anchor="middle">' + boostText(need) + "</text>";
    if (posted !== null) {
      const x = gaugeX(posted.boost);
      const cls = posted.boost >= need ? "good" : "bad";
      svgText +=
        '<circle class="dot ' + cls + '" cx="' + x + '" cy="17" r="5"/>' +
        '<text class="posted ' + cls + '" x="' + x + '" y="34" text-anchor="middle">' +
        boostText(posted.boost) + "</text>";
    }
    return svgText + "</svg>";
  }

  function readout(stop) {
    const rung = rungAt(stop.line);
    out.winUnder.textContent = pct(stop.under);
    out.winOver.textContent = pct(stop.over);
    out.subUnder.innerHTML = gauge(stop, rung, "under");
    out.subOver.innerHTML = gauge(stop, rung, "over");
    out.line.textContent = lineText(stop.line);
    out.lineSub.textContent = stop.push > 0 ? "push " + pct(stop.push) : "";
    Array.prototype.forEach.call(rungsBox.children, function (chip) {
      const active = Number(chip.dataset.line) === stop.line;
      chip.classList.toggle("active", active);
      chip.setAttribute("aria-pressed", active);
    });
  }

  function best(rung) {
    const sides = ["over", "under"].filter(function (side) {
      return rung[side] !== null;
    });
    if (!sides.length) {
      return null;
    }
    const side = sides.reduce(function (a, b) {
      return rung[b].ev > rung[a].ev ? b : a;
    });
    return { side: side, ev: rung[side].ev };
  }

  function chip(rung) {
    const button = document.createElement("button");
    button.className = "rung";
    button.type = "button";
    button.dataset.line = rung.line;
    const pick = best(rung);
    const good = pick !== null && pick.ev >= 1;
    const strength = good ? Math.min(1, GEM_FLOOR + (pick.ev - 1) / EV_CROWN) : 0;
    const arrow = pick === null ? "" : pick.side === "over" ? "▲" : "▼";
    button.setAttribute(
      "aria-label",
      "Line " + lineText(rung.line) + (pick === null ? "" : ", " + pick.side + " EV " + signedPct(pick.ev))
    );
    button.innerHTML =
      lineText(rung.line) +
      '<span class="gem' + (good ? " good" : "") + '" style="--strength:' + strength + '">' + arrow +
      '<svg viewBox="0 0 12 12"><path d="M6 1 11 6 6 11 1 6z"/></svg></span>';
    button.addEventListener("click", function () {
      at = nearestStop(rung.line);
      place();
    });
    return button;
  }

  function drawRungs() {
    rungsBox.innerHTML = "";
    rungsBox.classList.toggle("scroll", payload.mobile);
    payload.rungs.forEach(function (rung) {
      rungsBox.appendChild(chip(rung));
    });
  }

  function onKey(event) {
    const last = payload.stops.length - 1;
    const next = {
      ArrowRight: at + 1,
      ArrowUp: at + 1,
      ArrowLeft: at - 1,
      ArrowDown: at - 1,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) {
      return;
    }
    event.preventDefault();
    at = Math.min(last, Math.max(0, next));
    place();
  }

  function dragTo(event) {
    const box = svg.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * svg.viewBox.baseVal.width;
    const next = nearestStop(scale.v(px));
    if (next !== at) {
      at = next;
      place();
    }
  }

  svg.addEventListener("pointerdown", function (event) {
    svg.setPointerCapture(event.pointerId);
    dragTo(event);
  });
  svg.addEventListener("pointermove", function (event) {
    if (svg.hasPointerCapture(event.pointerId)) {
      dragTo(event);
    }
  });

  function scrollActive() {
    const active = rungsBox.querySelector(".rung.active");
    if (payload.mobile && active) {
      rungsBox.scrollLeft = active.offsetLeft - (rungsBox.clientWidth - active.offsetWidth) / 2;
    }
  }

  function render(args) {
    // Streamlit re-sends unchanged args after a frame-height change: rebuilding the rungs for
    // them would take the keyboard's focus off the one it is on.
    const resent = JSON.stringify(args.payload) === JSON.stringify(payload);
    payload = args.payload;
    if (payload.line !== startLine) {
      startLine = payload.line;
      at = nearestStop(payload.line);
    }
    if (!resent) {
      drawRungs();
    }
    draw();
    scrollActive();
    setFrameHeight();
  }

  // The frame's own height change fires a resize too: redraw only when the width moved.
  window.addEventListener("resize", function () {
    if (payload && svg.clientWidth !== drawnWidth) {
      draw();
    }
  });
  window.addEventListener("message", function (event) {
    if (event.data && event.data.type === RENDER_EVENT) {
      render(event.data.args || {});
    }
  });
  post({ type: "streamlit:componentReady", apiVersion: 1 });
})();
