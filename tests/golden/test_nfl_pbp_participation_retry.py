"""The current season's play-by-play must load without its unpublished participation file.

nflverse publishes ``pbp_participation_{year}.parquet`` only after the season, and
``nfl_data_py.import_pbp_data`` reads it by default from 2016 on; its handler for that
404 names an undefined ``Error``, so a ``NameError`` escapes after the whole season has
downloaded. A season from the current roster year on asks without participation, in one
call; a past season, whose file exists, keeps it.
"""

import pandas as pd

from sportstradamus.stats import nfl_pbp_agg

ROSTER_SEASON = 2026


def _patch(monkeypatch) -> tuple[list[dict], pd.DataFrame]:
    """Fake ``import_pbp_data`` that fails with participation and records each call's kwargs."""
    calls: list[dict] = []
    frame = pd.DataFrame({"play_id": [1]})

    def import_pbp_data(years, **kwargs):
        calls.append(kwargs)
        if kwargs.get("include_participation", True):
            raise NameError("name 'Error' is not defined")
        return frame

    def get_current_season(roster=False):
        assert roster
        return ROSTER_SEASON

    monkeypatch.setattr(nfl_pbp_agg.nflr, "get_current_season", get_current_season)
    monkeypatch.setattr(nfl_pbp_agg.nfl, "import_pbp_data", import_pbp_data)
    return calls, frame


def test_current_season_skips_participation(monkeypatch):
    calls, frame = _patch(monkeypatch)

    assert nfl_pbp_agg._safe_import_pbp(ROSTER_SEASON) is frame
    assert calls == [{"include_participation": False}]


def test_past_season_keeps_participation(monkeypatch):
    calls, _ = _patch(monkeypatch)

    assert nfl_pbp_agg._safe_import_pbp(ROSTER_SEASON - 1) is None
    assert calls == [{"include_participation": True}]
