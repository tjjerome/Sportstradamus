"""End-to-end smoke test for the ``confer -> meditate -> prophecize`` flow.

The goal is *not* to validate model quality or reproduce a live run end to
end; it is to confirm that the three CLIs still wire up to one another
and that none of the orchestration code has been broken by a refactor.

Two modes, controlled by the ``SPORTSTRADAMUS_INTEGRATION_REAL_APIS``
environment variable:

* **Fake (default).** The Odds API, ``nba_api``, Underdog, and Sleeper are
  all replaced with stubs / canned fixtures. Runs in well under 90 seconds.
* **Real.** Set ``SPORTSTRADAMUS_INTEGRATION_REAL_APIS=1`` to opt in to
  live network calls (``confer`` still goes through ``--fixture-dir``,
  but ``meditate`` and ``prophecize`` get real ``StatsWNBA`` data).
  Allowed to take longer.

The test never writes data: every disk-write touchpoint
(``Archive.write``, model pickle writes, history files) is intercepted.
We exercise import paths and callback wiring only.

Marked ``integration`` so the default ``pytest`` collection skips it; opt
in with ``pytest -m integration``.
"""

from __future__ import annotations

import datetime
import logging
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

_REAL_APIS = os.environ.get("SPORTSTRADAMUS_INTEGRATION_REAL_APIS") == "1"


@pytest.mark.integration
def test_pipeline_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
    reset_archive_singleton,
    preserve_data_files,
    feature_log_dir: Path,
) -> None:
    """Touch every stage of the pipeline; assert the wiring is intact.

    Per phase we invoke the CLI, intercept any disk write, and verify the
    orchestration callbacks fired with sensible payloads. ``confer`` is
    the one phase whose production code path runs unmodified — its
    ``--fixture-dir`` flag is the only fixture-mode hook in production.
    """
    # ----- shared scaffolding -----
    (tmp_path / "archive").mkdir(parents=True)
    # Seed a pre-sample_ts archive so Archive.__init__ exercises the
    # ALTER TABLE migration path on top of an existing on-disk DB. A
    # greenfield CREATE TABLE IF NOT EXISTS hides schema-migration bugs.
    shutil.copy(
        fixtures_dir / "legacy_archive.duckdb",
        tmp_path / "archive" / "archive.duckdb",
    )
    monkeypatch.chdir(tmp_path)

    from sportstradamus.helpers.archive import Archive

    runner = CliRunner()

    # ----- Phase 1: confer (REAL flag path, fixture-fed) -----
    from sportstradamus.moneylines import confer

    result = runner.invoke(
        confer,
        ["--fixture-dir", str(fixtures_dir / "odds_api")],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, f"confer failed: {result.output}"

    archive_obj = Archive()
    pts_df = archive_obj.to_pandas("WNBA", "PTS")
    book_cols = [c for c in pts_df.columns if c != "Line"]
    offers_with_ev = int(pts_df[book_cols].notna().any(axis=1).sum()) if not pts_df.empty else 0
    assert offers_with_ev >= 10, (
        f"confer wrote EV for only {offers_with_ev} player-prop offers; "
        f"expected >= 10. archive contents: {pts_df!r}"
    )

    # Re-run confer to confirm the archive append-only property: a second
    # poll should add new ``observed_at`` rows rather than overwrite the
    # first poll's rows.
    first_poll_rows = int(
        archive_obj._connection.execute("SELECT COUNT(*) FROM odds").fetchone()[0]
    )
    result = runner.invoke(
        confer,
        ["--fixture-dir", str(fixtures_dir / "odds_api")],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, f"second confer failed: {result.output}"
    second_poll_rows = int(
        archive_obj._connection.execute("SELECT COUNT(*) FROM odds").fetchone()[0]
    )
    assert second_poll_rows > first_poll_rows, (
        f"second confer poll did not append new rows: {first_poll_rows} -> {second_poll_rows}"
    )

    sample_player = next(iter(pts_df.index))[1] if not pts_df.empty else None
    if sample_player is not None:
        history = archive_obj.get_ev_history("WNBA", "PTS", "2026-05-08", sample_player)
        if not history.empty:
            assert history["observed_at"].is_monotonic_increasing, (
                "get_ev_history must return rows ordered by observed_at"
            )

    # ----- Phase 2: meditate (CLI invoked; ML stubbed; no writes) -----
    from sportstradamus.training import cli as training_cli
    from sportstradamus.training import markets as markets_module

    # Restrict to one market; skip the extended per-market loop.
    monkeypatch.setattr(markets_module, "ALL_MARKETS", {"WNBA": ["PTS"]})
    monkeypatch.setattr(training_cli, "ALL_MARKETS", {"WNBA": ["PTS"]})

    # Gate-driven meditate skips cells withheld in stat_meta; an empty
    # ship-config makes every cell active (mirrors --deterministic) so this
    # smoke check is robust to which cells happen to be withheld on the
    # committed branch.
    monkeypatch.setattr(training_cli, "load_ship_config", lambda *a, **kw: {})

    if not _REAL_APIS:
        _stub_stats_loaders(monkeypatch)

    monkeypatch.setattr(training_cli, "fit_book_weights", lambda *a, **kw: {})
    monkeypatch.setattr(training_cli, "correlate", lambda *a, **kw: None)
    monkeypatch.setattr(training_cli.pair_fit, "refit", lambda *a, **kw: None)

    train_market_calls: list[tuple[str, str]] = []

    def stub_train_market(league, market, *args, **kwargs):
        # No pickle write — this is a smoke test; we only verify the CLI
        # reached the per-market call site with the right league/market pair.
        train_market_calls.append((league, market))

    monkeypatch.setattr(training_cli, "train_market", stub_train_market)
    # The per-league report() would rescan every real pickle in data/models/ and
    # rewrite production model_stats.parquet — nothing this smoke test trained.
    monkeypatch.setattr(training_cli, "report", lambda: None)

    # ``meditate`` rewrites ``data/book_weights.json`` mid-run; the
    # ``preserve_data_files`` fixture restores the original bytes on
    # teardown so the test leaves no on-disk side effects.

    from sportstradamus.training.cli import meditate

    result = runner.invoke(meditate, ["--league", "WNBA"], catch_exceptions=False)
    assert result.exit_code == 0, f"meditate failed: {result.output}"
    assert ("WNBA", "PTS") in train_market_calls, (
        f"train_market was not invoked for WNBA:PTS. calls={train_market_calls}"
    )

    # ----- Phase 3: prophecize (CLI invoked; parquet snapshot + scrapers mocked) -----
    from sportstradamus.prediction import cli as prediction_cli

    writes = _stub_prophecize_writers(monkeypatch)
    curves = _stub_platform_flow(monkeypatch)

    captured: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def stub_find_correlation(records, stats, platform, **kwargs):
        offers = _synthetic_offers()
        parlays = _synthetic_parlays(platform)
        captured[platform] = (offers, parlays)
        return offers, parlays

    monkeypatch.setattr(prediction_cli, "find_correlation", stub_find_correlation)

    if not _REAL_APIS:
        _stub_stats_loaders(monkeypatch)

    # The stubbed process_offers scores nothing, so this run logs no features (the write
    # is covered by tests/golden/test_feature_log.py); what it owns is the retention prune.
    from sportstradamus.model.feature_log import FEATURE_LOG_RETENTION_DAYS

    today = datetime.date.today()
    expired = today - datetime.timedelta(days=FEATURE_LOG_RETENTION_DAYS + 1)
    for game_date in (expired, today):
        (feature_log_dir / f"date={game_date}").mkdir(parents=True)

    result = runner.invoke(prediction_cli.main, [], catch_exceptions=False)
    assert result.exit_code == 0, f"prophecize failed: {result.output}"

    assert [partition.name for partition in feature_log_dir.iterdir()] == [f"date={today}"], (
        "prophecize must prune the feature log past its retention window, and only that"
    )

    # The parquet snapshot writer was reached but no real disk write fired.
    snapshot_calls = writes["offers"]
    assert snapshot_calls, "write_current_offers was never invoked"

    # Both platforms' records were priced off their curves in one call, then searched.
    assert [list(records) for records in curves] == [["Underdog", "Sleeper"]]
    # The orchestration produced offers with EV and at least one parlay candidate.
    assert captured, "find_correlation was never invoked"
    underdog_offers, _ = captured.get("Underdog", (pd.DataFrame(), pd.DataFrame()))
    assert len(underdog_offers) >= 10, f"expected >= 10 offers with EV, got {len(underdog_offers)}"
    assert underdog_offers["Projection"].notna().sum() >= 10, (
        "fewer than 10 offers had a populated Projection column"
    )
    parlay_total = sum(len(p) for _, p in captured.values())
    assert parlay_total >= 1, "no parlay candidates were returned"

    # The P2 narrative layer attached its columns and the corr-slice writer fired.
    snapshot_offers = snapshot_calls[0]["offers"]
    snapshot_parlays = snapshot_calls[0]["parlays"]
    assert "Why" in snapshot_offers.columns, "attach_offer_why did not add the Why column"
    assert "Position" in snapshot_offers.columns, "Position depth label did not flow to offers"
    assert "Thesis" in snapshot_parlays.columns, (
        "attach_parlay_theses did not add the Thesis column"
    )
    assert writes["corr"], "write_current_game_corr was never invoked"

    # Game context is built once and the same frame fed to the writer: one row per
    # (League, Game, Date) with a classified shape.
    assert writes["context"], "write_current_game_context was never invoked"
    context = writes["context"][0]
    assert not context.empty, "build_game_context produced no rows from the offers frame"
    assert set(context["Game"]) == {"LVA/NYL", "PHX/SEA"}, (
        f"unexpected games: {set(context['Game'])}"
    )
    assert context["shape"].notna().all(), "every game context row carries a classified shape"

    # Story-menu writer fired with a column-stable frame. It is empty here: the
    # stubbed find_correlation populates no story_sink, so the generator yields no
    # stories (story generation itself is covered by tests/golden/test_story_menu).
    from sportstradamus.prediction.stories.menu import _STORY_COLS

    assert writes["stories"], "write_current_game_stories was never invoked"
    assert list(writes["stories"][0].columns) == _STORY_COLS


@pytest.mark.integration
@pytest.mark.parametrize("stage", ["scrape", "search"])
def test_prophecize_isolates_a_failed_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
    reset_archive_singleton,
    preserve_data_files,
    stage: str,
) -> None:
    """A platform that raises publishes none of its state, and the run alerts.

    Regression for the partial publish: ``corr_sink`` / ``story_sink`` are mutated
    in place inside ``find_correlation``, so sharing one sink across both platforms
    left a failed Underdog's correlation slices in ``current_game_corr`` for offers
    that never reached the snapshot. A platform whose scrape or scoring raises never
    reaches the curves at all. The run must also exit non-zero — ``run_job.sh`` pings
    Healthchecks off the exit code, and a swallowed platform used to exit 0.
    """
    (tmp_path / "archive").mkdir(parents=True)
    shutil.copy(
        fixtures_dir / "legacy_archive.duckdb",
        tmp_path / "archive" / "archive.duckdb",
    )
    monkeypatch.chdir(tmp_path)

    from sportstradamus.prediction import cli as prediction_cli

    writes = _stub_prophecize_writers(monkeypatch)
    _stub_stats_loaders(monkeypatch)
    curves = _stub_platform_flow(
        monkeypatch, fail_scoring="Underdog" if stage == "scrape" else None
    )

    def stub_find_correlation(records, stats, platform, **kwargs):
        # find_correlation fills the sink game by game, so a raise part-way through
        # leaves slices behind for a platform that goes on to publish no offers.
        kwargs["corr_sink"].extend(_synthetic_corr(platform))
        if platform == "Underdog":
            raise TimeoutError("Underdog search stalled")
        return _synthetic_offers(), _synthetic_parlays(platform)

    monkeypatch.setattr(prediction_cli, "find_correlation", stub_find_correlation)

    result = CliRunner().invoke(prediction_cli.main, [], catch_exceptions=False)
    assert result.exit_code == 1, f"a failed platform must exit non-zero: {result.output}"
    assert isinstance(result.exception, SystemExit)
    assert result.exception.code == 1

    # A failed search still shaped the curves its offers shared; a failed scrape never did.
    priced = ["Underdog", "Sleeper"] if stage == "search" else ["Sleeper"]
    assert [list(records) for records in curves] == [priced]

    snapshot = writes["offers"][0]
    assert snapshot["platforms"] == ["Sleeper"], (
        f"only the platform that completed may be reported as run: {snapshot['platforms']}"
    )
    assert set(snapshot["offers"]["Platform"]) == {"Sleeper"}
    assert set(snapshot["parlays"]["Platform"]) == {"Sleeper"}, (
        f"a failed platform leaked parlays into parlay_df: {snapshot['parlays']}"
    )

    corr_rows = writes["corr"][0]
    assert corr_rows, "the surviving platform's corr slices must still be written"
    assert all(row["leg_a"].startswith("Sleeper") for row in corr_rows), (
        f"a failed platform leaked corr slices into the shared sink: {corr_rows}"
    )


@pytest.mark.integration
def test_prophecize_publishes_every_platform_at_its_own_prices_when_the_curves_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixtures_dir: Path,
    reset_archive_singleton,
    preserve_data_files,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A curve that raises costs the board no platform, and the run still alerts.

    The curves only refine prices each offer already has, so each platform's search gets its
    records as its scoring priced them and the snapshot publishes both. The run then exits
    non-zero: ``run_job.sh`` pings Healthchecks off the exit code, and a curve failure that was
    logged and exited 0 never alerted.
    """
    (tmp_path / "archive").mkdir(parents=True)
    shutil.copy(
        fixtures_dir / "legacy_archive.duckdb",
        tmp_path / "archive" / "archive.duckdb",
    )
    monkeypatch.chdir(tmp_path)

    from sportstradamus.prediction import cli as prediction_cli
    from sportstradamus.prediction import scoring

    writes = _stub_prophecize_writers(monkeypatch)
    _stub_stats_loaders(monkeypatch)
    _stub_platform_flow(monkeypatch)

    def broken_curves(records, scored_at):
        raise RuntimeError("no curve")

    monkeypatch.setattr(scoring, "price_curves", broken_curves)
    searched: dict[str, list[dict]] = {}

    def stub_find_correlation(records, stats, platform, **kwargs):
        searched[platform] = records
        return pd.DataFrame(records), _synthetic_parlays(platform)

    monkeypatch.setattr(prediction_cli, "find_correlation", stub_find_correlation)

    with caplog.at_level(logging.ERROR, logger="log"):
        result = CliRunner().invoke(prediction_cli.main, [], catch_exceptions=False)
    assert result.exit_code == 1, f"a failed curve must exit non-zero: {result.output}"
    assert isinstance(result.exception, SystemExit)
    assert result.exception.code == 1
    assert "failed this run: fit curves" in caplog.text

    assert list(searched) == ["Underdog", "Sleeper"]
    for records in searched.values():
        pd.testing.assert_frame_equal(pd.DataFrame(records), _synthetic_offers())
    snapshot = writes["offers"][0]
    assert snapshot["platforms"] == ["Underdog", "Sleeper"]
    assert set(snapshot["offers"]["Platform"]) == {"Underdog", "Sleeper"}
    assert set(snapshot["parlays"]["Platform"]) == {"Underdog", "Sleeper"}


# --- helpers --------------------------------------------------------------


def _stub_prophecize_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``prophecize`` off the network: both platforms post nothing, no capture runs."""
    from sportstradamus.prediction import cli as prediction_cli

    monkeypatch.setattr(prediction_cli, "get_ud", lambda capture_dir=None, scored_at=None: {})
    monkeypatch.setattr(prediction_cli, "get_sleeper", dict)
    # Like get_ud's, the captures would write into the developer's data/runtime.
    monkeypatch.setattr(prediction_cli, "capture_lineups", lambda stats, scored_at: None)
    monkeypatch.setattr(prediction_cli, "capture_weather", lambda stats, scored_at: None)
    monkeypatch.setattr(prediction_cli, "capture_injuries", lambda scored_at: None)


def _stub_platform_flow(
    monkeypatch: pytest.MonkeyPatch, fail_scoring: str | None = None
) -> list[dict[str, list[dict]]]:
    """Stand in for each platform's scoring and the curves drawn over them.

    Each platform's scoring hands back the stand-in board as records, except
    ``fail_scoring``'s, which raises. The curves change nothing; the returned list
    collects the records each ``price_curves`` call was handed, by platform. Both are
    patched in ``prediction.scoring``, where ``score_platforms`` looks them up.
    ``find_correlation`` is left unpatched — it is the seam the prophecize tests
    drive differently.
    """
    from sportstradamus.prediction import scoring

    def stub_process_offers(offer_dict, book, stats, *, scored_at):
        if book == fail_scoring:
            raise TimeoutError(f"{book} scrape stalled")
        return _synthetic_offers().to_dict("records")

    curves: list[dict[str, list[dict]]] = []
    monkeypatch.setattr(scoring, "process_offers", stub_process_offers)
    monkeypatch.setattr(
        scoring, "price_curves", lambda records, scored_at: curves.append(dict(records))
    )
    return curves


def _stub_prophecize_writers(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Intercept every ``prophecize`` disk write; return the per-writer capture lists."""
    from sportstradamus.prediction import cli as prediction_cli

    _stub_prophecize_inputs(monkeypatch)

    calls: dict[str, list] = {"offers": [], "corr": [], "context": [], "stories": []}

    def stub_write_current_offers(
        offers, parlays, leagues, platforms, contest_variant="power", stats_dict=None
    ):
        calls["offers"].append(
            {
                "offers": offers,
                "parlays": parlays,
                "leagues": list(leagues),
                "platforms": list(platforms),
                "contest_variant": contest_variant,
            }
        )

    monkeypatch.setattr(prediction_cli, "write_current_offers", stub_write_current_offers)
    monkeypatch.setattr(prediction_cli, "write_current_game_corr", calls["corr"].append)
    monkeypatch.setattr(prediction_cli, "write_current_game_context", calls["context"].append)
    monkeypatch.setattr(prediction_cli, "write_current_game_stories", calls["stories"].append)
    # A fresh file the protected-files restore would not take back out of data/runtime.
    monkeypatch.setattr(prediction_cli, "write_current_sim_legs", lambda legs, offers: None)

    # Skip writing prediction history to data/history.dat.
    def _noop_write(_df, **_kwargs):
        return None

    monkeypatch.setattr(prediction_cli, "write_history", _noop_write)
    monkeypatch.setattr(prediction_cli, "upsert_parlay_hist", _noop_write)
    # Retention runs on every slate now, parlays or not -- unstubbed it would
    # delete real day partitions out of the developer's data/runtime.
    monkeypatch.setattr(prediction_cli, "trim_parlay_hist", _noop_write)
    monkeypatch.setattr(prediction_cli, "read_history", pd.DataFrame)
    return calls


def _stub_stats_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace per-league ``Stats`` I/O with no-ops in fake mode.

    ``meditate`` and ``prophecize`` instantiate every supported league's
    ``Stats`` class at startup and call ``load`` / ``update`` on the
    relevant ones; in fake mode we don't want any of those calls hitting
    ``nba_api``, ``nfl_data_py``, ``statsapi``, or local CSV caches. The per-league
    update gate is pinned open so the run never consults the host's real
    ``league_activity.json`` snapshot (or the season calendar).
    """
    import sportstradamus.stats.mlb as mlb_module
    import sportstradamus.stats.nba as nba_module
    import sportstradamus.stats.nfl as nfl_module
    import sportstradamus.stats.nhl as nhl_module
    import sportstradamus.stats.wnba as wnba_module
    from sportstradamus.helpers import odds_budget

    monkeypatch.setattr(odds_budget, "league_is_live", lambda league, season_start: True)
    monkeypatch.setattr(odds_budget, "update_window_open", lambda league, season_start: True)
    monkeypatch.setattr(odds_budget, "season_opener", lambda league: None)

    for mod in (nba_module, nfl_module, wnba_module, mlb_module, nhl_module):
        cls_name = {
            nba_module: "StatsNBA",
            nfl_module: "StatsNFL",
            wnba_module: "StatsWNBA",
            mlb_module: "StatsMLB",
            nhl_module: "StatsNHL",
        }[mod]
        cls = getattr(mod, cls_name)
        monkeypatch.setattr(cls, "load", lambda self: None)
        monkeypatch.setattr(cls, "update", lambda self: None)
        if hasattr(cls, "update_player_comps"):
            monkeypatch.setattr(cls, "update_player_comps", lambda self: None)
        if hasattr(cls, "trim_gamelog"):
            monkeypatch.setattr(cls, "trim_gamelog", lambda self: datetime.date(2026, 5, 1))


_PLAYER_LINES = [
    ("A'Ja Wilson", "LVA", "NYL", 22.5, 24.1),
    ("Jackie Young", "LVA", "NYL", 16.5, 17.8),
    ("Kelsey Plum", "LVA", "NYL", 18.5, 19.2),
    ("Chelsea Gray", "LVA", "NYL", 13.5, 14.0),
    ("Sabrina Ionescu", "NYL", "LVA", 19.5, 20.6),
    ("Breanna Stewart", "NYL", "LVA", 20.5, 21.7),
    ("Jonquel Jones", "NYL", "LVA", 14.5, 15.3),
    ("Skylar Diggins-Smith", "SEA", "PHX", 17.5, 18.0),
    ("Nneka Ogwumike", "SEA", "PHX", 15.5, 16.2),
    ("Jewell Loyd", "SEA", "PHX", 19.5, 20.8),
    ("Kahleah Copper", "PHX", "SEA", 18.5, 19.4),
    ("Brittney Griner", "PHX", "SEA", 16.5, 17.1),
]


# Team → implied win probability and half-total, so ``build_game_context`` has a
# real ``Moneyline``/``O/U`` to classify shape from (LVA and SEA the favorites).
_TEAM_CONTEXT = {
    "LVA": (0.62, 86.0),
    "NYL": (0.38, 80.0),
    "SEA": (0.55, 83.0),
    "PHX": (0.45, 81.0),
}


def _synthetic_offers() -> pd.DataFrame:
    """Mirror the column contract that ``prediction/cli.py`` consumes.

    Carries the post-``find_correlation`` columns the P2 narrative layer reads —
    ``Game`` (canonical sorted key), ``O/U`` half-total, ``Moneyline`` win
    probability, ``Position`` depth label, ``DVPOA`` — so ``build_game_context``
    produces real context rows rather than the empty-frame fallback.
    """
    rows = []
    for i, (player, team, opp, line, model_ev) in enumerate(_PLAYER_LINES):
        win_prob, half_total = _TEAM_CONTEXT[team]
        rows.append(
            {
                "League": "WNBA",
                "Date": "2026-05-08",
                "Game": "/".join(sorted([team, opp])),
                "Team": team,
                "Opponent": opp,
                "Player": player,
                "Market": "PTS",
                "Market Level": "player",
                "Line": line,
                "Boost": 1.0,
                "Boost_Over": 1.0,
                "Boost_Under": 1.0,
                "Bet": "Over",
                "Projection": model_ev,
                "Model Param": line,
                "Market Projection": line,
                "Win Prob": 0.55,
                "Market Prob": 0.50,
                "Model EV": 1.05,
                "Market EV": 1.0,
                "O/U": half_total,
                "Moneyline": win_prob,
                "DVPOA": 0.06,
                "Dist": "Gamma",
                "CV": 1.0,
                "Gate": 0,
                "Temperature": 1.0,
                "Disp Cal": 1.0,
                "Step": 0.5,
                "Player position": "G",
                "Position": f"G{i % 3 + 1}",
                "Kelly": 1.0,
                "Commence": "",
                "Home": True,
                "Avg 5": line,
                "Avg H2H": line,
                "Push Prob": 0.0,
                "Projection STD": 4.0,
                "Books STD": 4.0,
                "Model Weight": 0.5,
                "Standalone Prob": 0.53,
                "Served Skew": float("nan"),
                "Skew Cal": 0.0,
                "Hist Gate": 0.0,
                "Market Prob Implied": False,
                "Quote Source": "book_direct",
                "Quote Authenticity": "authentic",
                "Quote Books": 2.0,
                "Quote Line": line,
                "Quote Observed At": pd.Timestamp("2026-05-08T12:00:00"),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_corr(book: str) -> list[dict]:
    """One ``current_game_corr`` slice, leg-tagged so a leaked platform is identifiable."""
    return [
        {
            "League": "WNBA",
            "Game": "LVA/NYL",
            "leg_a": f"{book} Leg A|PTS|Over",
            "leg_b": f"{book} Leg B|PTS|Over",
            "rho": 0.31,
        }
    ]


def _synthetic_parlays(book: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Platform": book,
                "League": "WNBA",
                "Date": "2026-05-08",
                "Game": "LVA@NYL",
                "Family": "WNBA-PTS",
                "EV": 0.92,
                "Model EV": 1.45,
                "Market EV": 1.10,
                "Rec Bet": 0.0,
                "P": 0.42,
                "PB": 0.30,
                "Legs": (
                    ("A'Ja Wilson", "PTS", 22.5, "Over"),
                    ("Sabrina Ionescu", "PTS", 19.5, "Over"),
                ),
            }
        ]
    )
