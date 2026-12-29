"""Golden pins for the g4-only calibrated-HPO retry owned by the confirm walk.

The retry predicate decides when a nominee whose blind run failed ship under
loss-selection gets its one-shot ``hpo_selection="calibrated"`` blind rerun. A
retry that ranks first carries the pin in its edits, and the canonical refit
persists it so the weekly meditate keeps the selection that shipped. The
predicate is pure enough to pin exhaustively here; the count closure itself is
covered by ``tests/integration/test_calibrated_count_closure.py``.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from sportstradamus.training.model_strategy import confirm_runs
from sportstradamus.training.model_strategy.confirm_runs import g4_only_retry_wanted

_ALL_PASS = {f"g{i}_pass": True for i in range(1, 7)}


# Base row is a sole-g4 near miss: excess 0.005 sits inside the 0.010 retry band,
# and the passing g1's CI bound sits under the 0.005 non-inferiority margin.
def _row(**overrides) -> pd.Series:
    base = {
        "distribution": "NegBin",
        "ship": False,
        **_ALL_PASS,
        "g4_pass": False,
        "g4_pit_ks": 0.055,
        "g4_pit_ks_max": 0.05,
        "g1_brier_diff_ci_hi": 0.003,
    }
    base.update(overrides)
    return pd.Series(base)


@pytest.mark.parametrize(
    ("row", "hpo_selection", "zinb_mode", "wanted"),
    [
        (_row(), "loss", "joint", True),
        (_row(distribution="ZINB"), "loss", "joint", True),
        (_row(distribution="DPO"), "loss", "joint", True),
        # A blank Gate 4 (a non-finite PIT-KS, the blind scorer's None) has no excess: blocks.
        (_row(g4_pit_ks=None), "loss", "joint", False),
        # Far miss (excess 0.049, the structural band): margin decides, not gate identity.
        (_row(g4_pit_ks=0.099), "loss", "joint", False),
        # Double near miss (NHL goalsAgainst, brief R3): g4 excess 0.0059, g1 over its bar by 0.0009.
        (
            _row(
                g4_pit_ks=0.0704,
                g4_pit_ks_max=0.0645,
                g1_pass=False,
                g1_brier_diff_ci_hi=0.0059,
            ),
            "loss",
            "joint",
            True,
        ),
        # A g1 miss past the 0.002 noise band blocks even with g4 near.
        (_row(g1_pass=False, g1_brier_diff_ci_hi=0.0246), "loss", "joint", False),
        # A book-thin g1 fails with no CI bound (the blind scorer's None): no band, so blocks.
        (_row(g1_pass=False, g1_brier_diff_ci_hi=None), "loss", "joint", False),
        # g6 is explicitly excluded — deferred pending the Experiment C measurement (brief R3).
        (_row(g6_pass=False), "loss", "joint", False),
        (_row(g5_pass=False), "loss", "joint", False),
        # Cell already pinned (or flag-forced) to calibrated — the first run WAS calibrated.
        (_row(), "calibrated", "joint", False),
        # Hurdle has no Optuna search: nothing for calibrated selection to pick from.
        (_row(distribution="ZINB"), "loss", "hurdle", False),
        # A stale inert zinb_mode on a non-ZINB cell must not block the retry.
        (_row(distribution="NegBin"), "loss", "hurdle", True),
        # Mixture has no calibrated trial-selection closure.
        (_row(distribution="Mixture"), "loss", "joint", False),
        (_row(ship=True, g4_pass=True), "loss", "joint", False),
        # g4 passed — the ship failure is someone else's (here g5): not our lever.
        (_row(g4_pass=True, g5_pass=False), "loss", "joint", False),
        (_row(g2_pass=False), "loss", "joint", False),
        # Scorecard never ran: every gate NA reads as not-passing, so g2-g6 block.
        (_row(**{f"g{i}_pass": pd.NA for i in range(1, 7)}), "loss", "joint", False),
        # A blank gate read back as a float NaN is no pass either, though ``bool(nan)`` is True.
        (_row(g5_pass=float("nan")), "loss", "joint", False),
        # NA g1 with no measured CI (scorecard never wrote one): no band to be within, so blocks.
        (_row(g1_pass=pd.NA, g1_brier_diff_ci_hi=float("nan")), "loss", "joint", False),
        # Vacuous g1 (no book): auto-passed with NaN values must not block a sole-g4 near miss.
        (_row(g1_brier_diff_ci_hi=float("nan")), "loss", "joint", True),
    ],
)
def test_g4_only_retry_predicate(row, hpo_selection, zinb_mode, wanted):
    assert g4_only_retry_wanted(row, hpo_selection, zinb_mode) is wanted


def _candidate() -> dict:
    return {
        "league": "NBA",
        "market": "FTM",
        "strategy_slug": "zinb",
        "source": "board",
        "edits": {"dist": "ZINB"},
    }


def _selections_run(monkeypatch, row: pd.Series, cell: dict, *, structural: bool) -> list[str]:
    """The hpo selections ``measure_blind`` runs for a nominee whose first blind row is ``row``."""
    selections = []

    def run_blind(candidate, hpo_selection):
        selections.append(hpo_selection)
        return confirm_runs.BlindRun(
            candidate, Path("dump.csv"), Path("model.mdl"), ["g4"], row.to_dict()
        )

    monkeypatch.setattr(
        confirm_runs, "get_strategy", lambda slug: SimpleNamespace(is_structural=structural)
    )
    monkeypatch.setattr(confirm_runs, "_run_blind", run_blind)
    confirm_runs.measure_blind({"NBA": {"FTM": cell}}, _candidate())
    return selections


def test_a_structural_nominee_never_retries(monkeypatch):
    assert _selections_run(monkeypatch, _row(), {}, structural=True) == ["loss"]


def test_the_retry_reads_the_nominees_knobs_with_its_edits_applied(monkeypatch):
    """The cell as its canonical refit resolves it decides, not the row alone."""
    assert _selections_run(monkeypatch, _row(), {}, structural=False) == ["loss", "calibrated"]
    pinned = {"hpo_selection": "calibrated"}
    assert _selections_run(monkeypatch, _row(), pinned, structural=False) == ["calibrated"]
    hurdle = {"zinb_mode": "hurdle"}
    zinb = _row(distribution="ZINB")
    assert _selections_run(monkeypatch, zinb, hurdle, structural=False) == ["loss"]
