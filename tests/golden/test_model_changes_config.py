"""The register of model changes holds what ``live_fit.fit`` reads.

A line with no league the cells know, or a date that is not a calendar date, would stop the
nightly fit on the production box, so the committed file is pinned here.
"""

from datetime import date

from sportstradamus.helpers import model_changes, stat_meta


def test_every_registered_change_names_a_league_a_game_date_and_what_changed():
    for change in model_changes:
        assert change["league"] in stat_meta
        date.fromisoformat(change["date"])
        assert change["note"].strip()
