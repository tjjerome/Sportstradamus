"""Screenshot every dashboard page and report what the browser saw on it.

    python page_shots.py http://127.0.0.1:8641 OUT_DIR before            # 1440 px
    python page_shots.py http://127.0.0.1:8641 OUT_DIR before --phone    # 390 px, phone agent
    python page_shots.py http://127.0.0.1:8641 OUT_DIR before --width 768

Writes ``<label>_<page>_<width>.png`` and ``<label>_<width>_report.json`` (page width against the
window, console and page errors, exception and alert boxes). Needs Playwright's Chromium. Runs at
different widths can go at the same time. Open one image before trusting a run: a server without
its credential stubs draws nine tidy pictures of an error box.
"""

import argparse
import json
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

PAGES = (
    "tonight",
    "board",
    "games",
    "receipts",
    "lab-diagnostics",
    "lab-ev-fit",
    "lab-correlations",
    "lab-training",
    "lab-modifiers",
)
PHONE = {
    "viewport": {"width": 390, "height": 844},
    "user_agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    ),
}
# The custom components draw after Streamlit reports the run finished.
SETTLE_MS = 6000
RUN_TIMEOUT_MS = 60000
# Streamlit scrolls its main pane, not the document, so a full-page shot stops at the first screen:
# the window grows to the pane's height instead, up to a cap Chromium still renders.
PANE_HEIGHT_JS = "() => document.querySelector('[data-testid=stMain]').scrollHeight"
MAX_HEIGHT_PX = 12000
REFLOW_MS = 2500
WIDTHS_JS = "() => ({page: document.documentElement.scrollWidth, window: window.innerWidth})"


def visit(page, url, image):
    """Load one page, save its screenshot, and return what the browser reported."""
    console, errors = [], []

    def on_console(message):
        if message.type == "error":
            console.append(message.text)

    def on_error(error):
        errors.append(str(error))

    page.on("console", on_console)
    page.on("pageerror", on_error)
    page.goto(url, wait_until="networkidle")
    try:
        page.wait_for_selector(
            '[data-testid="stStatusWidget"]', state="detached", timeout=RUN_TIMEOUT_MS
        )
    except PlaywrightTimeout:
        errors.append(f"still running after {RUN_TIMEOUT_MS // 1000} s")
    page.wait_for_timeout(SETTLE_MS)
    widths, window = page.evaluate(WIDTHS_JS), page.viewport_size
    tall = max(window["height"], min(page.evaluate(PANE_HEIGHT_JS), MAX_HEIGHT_PX))
    page.set_viewport_size({"width": window["width"], "height": tall})
    page.wait_for_timeout(REFLOW_MS)
    page.screenshot(path=str(image))
    page.set_viewport_size(window)
    page.remove_listener("console", on_console)
    page.remove_listener("pageerror", on_error)
    return {
        "widths": widths,
        "console_errors": console,
        "page_errors": errors,
        "exceptions": page.locator('[data-testid="stException"]').all_inner_texts(),
        "alerts": page.locator('[data-testid="stAlert"]').all_inner_texts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    parser.add_argument("label")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--phone", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    options = PHONE if args.phone else {"viewport": {"width": args.width, "height": 900}}
    width = options["viewport"]["width"]
    report = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_context(**options).new_page()
        for name in PAGES:
            path = "" if name == "tonight" else name
            report[name] = seen = visit(
                page,
                f"{args.url.rstrip('/')}/{path}",
                args.out / f"{args.label}_{name}_{width}.png",
            )
            wide = seen["widths"]["page"] > seen["widths"]["window"]
            print(
                f"{name:18}{'SCROLLS SIDEWAYS  ' if wide else ''}"
                f"{len(seen['exceptions'])} exceptions, {len(seen['page_errors'])} page errors, "
                f"{len(seen['console_errors'])} console errors",
                flush=True,
            )
        browser.close()
    (args.out / f"{args.label}_{width}_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
