"""Sportstradamus Dashboard — Streamlit entry point.

Launched via `sportstradamus dashboard`. Uses subprocess to start Streamlit
with the main app file.
"""

import subprocess
import sys
from pathlib import Path

import click


@click.command()
def run() -> None:
    """Launch the Sportstradamus Streamlit dashboard.

    Exits with Streamlit's own status, so a failed start is a failed command.
    """
    app_path = Path(__file__).parent / "app.py"
    # The source-file watcher stays off. Its only effect is the "Source file changed, rerun?"
    # popup, and that rerun re-executes the script without dropping the data cache, so the page
    # looks unchanged. Data freshness comes from the mtime-keyed caches in dashboard/data.py.
    streamlit = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.fileWatcherType",
            "none",
            "--server.runOnSave",
            "false",
        ],
        check=False,
    )
    # Production runs this under systemd with Restart=always: a Streamlit that failed to start
    # has to exit non-zero here too, or the unit reads as a clean stop.
    sys.exit(streamlit.returncode)
