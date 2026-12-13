"""Golden guards for the ``meditate`` CLI: distribution-aware normalization at its boundary,
a withheld cell's matrix-only pass, and stages where one failing step costs no later market or
league. Other groups import ``_scaffold_meditate`` from here.
"""

from unittest.mock import MagicMock, call

from click.testing import CliRunner

from sportstradamus.prediction import pair_correlation
from sportstradamus.stats import pair_links
from sportstradamus.training import cli as training_cli
from sportstradamus.training.ship_config import TARGET_NORM_NONE, WITHHELD


def _scaffold_meditate(monkeypatch, tmp_path, *, configured_target, cell_meta):
    """Stub every meditate collaborator; returns the ``train_market`` mock."""
    fake_stats = MagicMock()
    fake_stats.trim_gamelog.return_value = None
    train_market = MagicMock()
    package_root = tmp_path / "package"
    (package_root / "config").mkdir(parents=True)

    monkeypatch.setattr(training_cli, "StatsNFL", lambda: fake_stats)
    monkeypatch.setattr(pair_links, "update", MagicMock())
    # A real refit reads nflverse.
    monkeypatch.setattr(training_cli.simulation, "LEAGUES", {})
    monkeypatch.setattr(training_cli, "LazyArchive", MagicMock)
    monkeypatch.setattr(training_cli, "book_weights", {})
    monkeypatch.setattr(training_cli.pkg_resources, "files", lambda _package: package_root)
    monkeypatch.setattr(
        training_cli,
        "load_ship_config",
        lambda *, branch: {"NFL": {"passing tds": configured_target}},
    )
    monkeypatch.setattr(
        training_cli,
        "load_stat_meta",
        lambda _path: {"NFL": {"passing tds": cell_meta}},
    )
    monkeypatch.setattr(training_cli, "fit_book_weights", MagicMock(return_value={}))
    monkeypatch.setattr(training_cli, "correlate", MagicMock())
    monkeypatch.setattr(training_cli, "train_market", train_market)
    monkeypatch.setattr(training_cli, "report", MagicMock())
    monkeypatch.setattr(training_cli, "_warn_ship_gate", MagicMock())
    return train_market


def test_cli_target_normalization_matches_effective_family_contract(monkeypatch, tmp_path):
    for case, configured_dist, configured_target, bypass_withholding, deterministic, expected in [
        ("withheld-bypass", "DPO", WITHHELD, True, False, TARGET_NORM_NONE),
        ("served-auto", "DPO", TARGET_NORM_NONE, False, False, TARGET_NORM_NONE),
        ("deterministic-auto", "DPO", TARGET_NORM_NONE, False, True, TARGET_NORM_NONE),
        ("unmapped-auto", None, TARGET_NORM_NONE, False, True, "ratio_meanyr"),
    ]:
        cell_meta = {}
        if configured_dist is not None:
            cell_meta = {
                "dist": configured_dist,
                "shipped": "withheld",
                "target_normalization": TARGET_NORM_NONE,
                "posthoc": "roe_mean",
                "count_dispersion_objective": "pit_ks",
                "blending": "nll",
            }
        train_market = _scaffold_meditate(
            monkeypatch, tmp_path / case, configured_target=configured_target, cell_meta=cell_meta
        )

        args = ["--league", "NFL", "--market", "passing tds"]
        if bypass_withholding:
            args.append("--bypass-withholding")
        if deterministic:
            args.append("--deterministic")
        result = CliRunner().invoke(training_cli.meditate, args)

        assert result.exit_code == 0, (case, result.output)
        train_market.assert_called_once()
        assert train_market.call_args.kwargs["target_normalization"] == expected, case


def test_cli_withheld_cell_refreshes_matrix_prunes_pickle_skips_training(monkeypatch, tmp_path):
    """A withheld cell (no bypass) still builds its matrix — only the fit is skipped."""
    for found, phrases in [
        (True, ("pruned pickle", "test set moved to prior/")),
        (False, ("no pickle pruned", "no test set moved")),
    ]:
        train_market = _scaffold_meditate(
            monkeypatch,
            tmp_path / str(found),
            configured_target=WITHHELD,
            cell_meta={"dist": "DPO", "shipped": "withheld"},
        )
        cleanup = MagicMock()
        cleanup.retire.return_value = found
        cleanup.prune.return_value = found
        monkeypatch.setattr(training_cli, "retire_test_set", cleanup.retire)
        monkeypatch.setattr(training_cli, "prune_model_pickle", cleanup.prune)

        result = CliRunner().invoke(
            training_cli.meditate, ["--league", "NFL", "--market", "passing tds"]
        )

        assert result.exit_code == 0, result.output
        train_market.assert_called_once()
        assert train_market.call_args.kwargs["matrix_only"] is True
        assert "target_normalization" not in train_market.call_args.kwargs
        # The outgoing pickle stamps the kept test set, so the test set moves before the prune.
        assert cleanup.mock_calls == [
            call.retire("NFL", "passing tds"),
            call.prune("NFL", "passing tds"),
        ]
        assert "withheld — matrix refreshed" in result.output
        for phrase in phrases:
            assert phrase in result.output


SERVED_CELL = {"dist": "DPO", "shipped": "devel", "target_normalization": TARGET_NORM_NONE}


def _meditate_cells(monkeypatch, tmp_path, cells: dict[str, list[str]]) -> MagicMock:
    """Meditate with every collaborator stubbed and ``cells`` the served markets; the
    ``train_market`` stub."""
    train_market = _scaffold_meditate(
        monkeypatch, tmp_path, configured_target=TARGET_NORM_NONE, cell_meta=SERVED_CELL
    )
    monkeypatch.setattr(training_cli, "ALL_MARKETS", cells)
    monkeypatch.setattr(training_cli.odds_budget, "league_is_live", lambda lg, _start: lg in cells)
    monkeypatch.setattr(
        training_cli,
        "load_ship_config",
        lambda *, branch: {
            lg: dict.fromkeys(names, TARGET_NORM_NONE) for lg, names in cells.items()
        },
    )
    monkeypatch.setattr(
        training_cli,
        "load_stat_meta",
        lambda _path: {lg: dict.fromkeys(names, SERVED_CELL) for lg, names in cells.items()},
    )
    monkeypatch.setattr(pair_correlation, "tables", dict)
    return train_market


def test_a_failing_market_costs_no_later_market(monkeypatch, tmp_path):
    train_market = _meditate_cells(monkeypatch, tmp_path, {"NFL": ["passing tds", "passing yards"]})
    train_market.side_effect = [RuntimeError("boom"), None]

    result = CliRunner().invoke(training_cli.meditate, ["--league", "NFL"])

    assert result.exit_code == 1, result.output
    assert [c.args[1] for c in train_market.call_args_list] == ["passing tds", "passing yards"]
    assert "STAGE\tfail\ttrain NFL passing tds" in result.output
    training_cli.report.assert_called_once()


def test_a_league_whose_update_failed_is_skipped_and_the_next_still_trains(monkeypatch, tmp_path):
    train_market = _meditate_cells(monkeypatch, tmp_path, {"NBA": ["PTS"], "NFL": ["passing tds"]})
    nba = MagicMock()
    nba.update.side_effect = RuntimeError("NBA API down")
    monkeypatch.setattr(training_cli, "StatsNBA", lambda: nba)

    result = CliRunner().invoke(training_cli.meditate, [])

    assert result.exit_code == 1, result.output
    assert [c.args[:2] for c in train_market.call_args_list] == [("NFL", "passing tds")]
    assert "STAGE\tfail\tupdate NBA" in result.output
    assert "STAGE\tskip\ttrain NBA PTS" in result.output
    training_cli.report.assert_called_once()
