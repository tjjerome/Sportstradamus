"""Stage 2 canonical training quote and provenance contracts."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from sportstradamus.helpers import config
from sportstradamus.helpers.distributions import get_odds
from sportstradamus.helpers.training_quotes import (
    AUTHENTIC,
    COMBO_SUM_SOURCE,
    DERIVED,
    SYNTHETIC,
    ArchivedBookQuote,
    TrainingQuote,
    resolve_training_quote,
)
from sportstradamus.scripts.inject_backfilled_odds import resolve_cached_quotes
from sportstradamus.stats import base as base_mod
from sportstradamus.stats import game_starts
from sportstradamus.training.group_conditional_cdf.pipeline_steps_affine import (
    _affine_authenticity_mask,
)
from sportstradamus.training.group_conditional_cdf.pipeline_steps_two_part import (
    _explicit_quote_authenticity_mask,
)
from sportstradamus.training.matrix_audit import audit_matrix
from tests.golden.test_matrix_rebuild_lineage import StubStats, prepare_matrix

_AT_1 = datetime.datetime(2026, 5, 8, 10)
_AT_2 = datetime.datetime(2026, 5, 8, 11)


def _row(book, ev, under, line, observed_at=_AT_1):
    return ArchivedBookQuote(book, ev, under, line, observed_at)


def test_direct_probability_uses_one_deterministic_same_line_cohort():
    quote = resolve_training_quote(
        [
            _row("z", 3.1, 0.60, 2.5, _AT_2),
            _row("a", 2.9, 0.50, 2.5, _AT_1),
            _row("m", 4.0, 0.80, 3.5, _AT_2),
        ],
        legacy_line=9.5,
        fallback_line=1.5,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
    )

    assert quote.line == 2.5
    assert quote.over_probability == pytest.approx(0.45)
    # The consensus under-prob (0.55) inverted at the cell's current cv/dist — not the
    # stored 3.1/2.9, which were encoded under whatever config was live when they scraped.
    assert quote.ev == pytest.approx(2.3390, abs=1e-4)
    assert quote.authenticity == AUTHENTIC
    assert quote.source == "book_direct"
    assert quote.synthetic_reason is None
    assert quote.observed_at == _AT_2
    assert quote.book_count == 2
    assert quote.archived and not quote.odds_synthetic


def test_direct_cohort_prices_off_its_sportsbooks_when_a_platform_shares_the_line():
    """A pick'em platform beside a real book contributes neither price nor provenance.

    Its implied probability is anchored near 0.5 however far the truth sits from
    there — on MLB stolen bases the platforms archive 100% at under 0.50 where the
    sportsbooks on the same cohort quote 0.86 and the market settles under 0.90.
    """
    quote = resolve_training_quote(
        [_row("Underdog", None, 0.50, 0.5), _row("fanduel", None, 0.88, 0.5)],
        legacy_line=None,
        fallback_line=0.0,
        fallback_ev=None,
        dist="Poisson",
        cv=0.5,
    )

    assert quote.source == "book_direct"
    assert quote.over_probability == pytest.approx(0.12)
    assert quote.books == ("fanduel",)
    assert quote.book_count == 1


def test_dfs_lines_cannot_move_the_quote_to_a_sportsbook_minority_line():
    """The modal line is the sportsbooks' own, however many platforms sit on another."""
    quote = resolve_training_quote(
        [
            _row("betmgm", None, 0.48, 21.5),
            _row("draftkings", None, 0.52, 20.5),
            _row("fanduel", None, 0.56, 20.5),
            _row("Sleeper", None, 0.50, 21.5),
            _row("Underdog", None, 0.50, 21.5),
        ],
        legacy_line=None,
        fallback_line=0.0,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
    )

    assert quote.line == 20.5
    assert quote.over_probability == pytest.approx(0.46)
    assert quote.books == ("draftkings", "fanduel")


def test_legacy_ev_inversion_is_explicitly_derived_and_synthetic():
    quote = resolve_training_quote(
        [_row("b", 3.0, None, None)],
        legacy_line=2.5,
        fallback_line=1.5,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
    )

    assert quote.authenticity == DERIVED
    assert quote.source == "book_ev_inversion"
    assert quote.synthetic_reason == "ev_inversion"
    assert quote.book_count == 1
    assert not quote.archived and quote.odds_synthetic


def test_direct_quote_line_odds_and_ev_describe_one_distribution():
    """The three book columns must be mutually consistent, not merely individually sane.

    ``Odds`` is scored by Gate 1 and ``EV`` is pooled by ``fused_loc``, so if inverting the
    EV does not return the probability, the model is graded against one book and blended
    against another. Averaging per-book inversions breaks this — ``get_ev`` is convex, so
    the mean of the inversions is not the inversion of the mean.
    """
    for dist, cv, unders in [
        ("SkewNormal", 0.5, (0.60, 0.50)),
        ("NegBin", 0.6957, (0.59, 0.41, 0.52)),
        ("Gamma", 1.0, (0.42,)),
        ("DPO", 0.8, (0.70, 0.33)),
    ]:
        quote = resolve_training_quote(
            [_row(f"b{i}", None, under, 2.5) for i, under in enumerate(unders)],
            legacy_line=2.5,
            fallback_line=2.0,
            fallback_ev=None,
            dist=dist,
            cv=cv,
        )
        assert float(get_odds(2.5, quote.ev, dist, cv=cv)) == pytest.approx(
            1.0 - quote.over_probability, abs=1e-6
        ), dist


def test_direct_quote_ev_is_derived_from_the_quote_not_the_stored_ev():
    """A shape-free cohort resolves identically whatever ``ev`` sits beside it.

    The stored ``ev`` is a scrape-time encoding, so a stale one (a later ``meditate``
    moved ``cv``), an absent one (the writer refused a clamped inversion), and a runaway
    one must all yield the same mean: the one today's config implies.
    """
    for stored_ev in (2.4, None, 50_000.0):
        quote = resolve_training_quote(
            [_row("b", stored_ev, 0.55, 2.5)],
            legacy_line=2.5,
            fallback_line=2.0,
            fallback_ev=None,
            dist="SkewNormal",
            cv=0.5,
        )
        assert quote.authenticity == AUTHENTIC
        assert quote.source == "book_direct"
        assert quote.ev == pytest.approx(2.3390, abs=1e-4), stored_ev


def test_runaway_legacy_ev_falls_through_to_honest_synthetic_quote():
    quote = resolve_training_quote(
        [_row("b", 50_000.0, None, None)],
        legacy_line=2.5,
        fallback_line=2.0,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
    )

    assert quote.authenticity == SYNTHETIC
    assert quote.source == "neutral_fallback"
    assert quote.over_probability == 0.5
    assert quote.book_count == 0


def test_no_book_quote_is_model_fallback_with_honest_null_observation():
    quote = resolve_training_quote(
        [],
        legacy_line=0,
        fallback_line=2.0,
        fallback_ev=np.nan,
        dist="SkewNormal",
        cv=0.5,
    )

    assert quote.line == 2.0
    assert quote.over_probability == 0.5
    assert quote.authenticity == SYNTHETIC
    assert quote.source == "model_fallback"
    assert quote.synthetic_reason == "no_usable_book_probability"
    assert quote.observed_at is None
    assert quote.book_count == 0


def _combo_sum_quote():
    return TrainingQuote(
        line=3.5,
        over_probability=0.62,
        ev=3.9,
        source=COMBO_SUM_SOURCE,
        authenticity=DERIVED,
        synthetic_reason="combo_sum",
        observed_at=_AT_1,
        book_count=2,
        books=("fanduel", "draftkings"),
        sum_sd=1.7,
        under_prob_at=lambda line: 0.38,
    )


def test_fallback_quote_outranks_legacy_combo_ev_inversion():
    """The caller-built combo_sum quote returns verbatim, beating a usable fallback_ev."""
    combo = _combo_sum_quote()
    quote = resolve_training_quote(
        [],
        legacy_line=2.5,
        fallback_line=2.0,
        fallback_ev=3.0,
        dist="SkewNormal",
        cv=0.5,
        fallback_quote=combo,
    )

    assert quote is combo


def test_direct_and_ev_inversion_rungs_outrank_fallback_quote():
    direct = resolve_training_quote(
        [_row("b", None, 0.55, 2.5)],
        legacy_line=2.5,
        fallback_line=2.0,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
        fallback_quote=_combo_sum_quote(),
    )
    derived = resolve_training_quote(
        [_row("b", 3.0, None, None)],
        legacy_line=2.5,
        fallback_line=2.0,
        fallback_ev=None,
        dist="SkewNormal",
        cv=0.5,
        fallback_quote=_combo_sum_quote(),
    )

    assert direct.source == "book_direct"
    assert direct.authenticity == AUTHENTIC
    assert derived.source == "book_ev_inversion"


def test_as_record_excludes_combo_sum_extras():
    """``sum_sd``/``under_prob_at`` never serialize; records keep the exact legacy columns."""
    record = _combo_sum_quote().as_record()

    assert list(record) == [
        "Line",
        "Odds",
        "EV",
        "Archived",
        "Odds_synthetic",
        "QuoteSource",
        "QuoteAuthenticity",
        "QuoteSyntheticReason",
        "QuoteObservedAt",
        "QuoteBookCount",
    ]


class _FakeArchive:
    def __init__(self, rows, line):
        self.rows = rows
        self.line = line

    def get_training_book_quotes(self, *args, **kwargs):
        return self.rows

    def get_training_quote_inputs(self, _league, _market, _date, entities, **kwargs):
        return dict.fromkeys(entities, (self.rows, self.line))


class _Stub:
    league = "WNBA"
    resolve_player_market_odds = base_mod.Stats.resolve_player_market_odds
    # Pass 2 consults the real combo kernel, which asks this hook for a fantasy spec;
    # on a non-combo market it has none and the kernel returns no quotes.
    _fantasy_combo_spec = base_mod.Stats._fantasy_combo_spec

    def check_combo_markets(self, *args, **kwargs):
        return np.nan

    depth_quoted_markets = frozenset()
    # The repair finds each cached row's game in the gamelog; with none logged, every row takes
    # the stand-in read, which the fake archive ignores.
    log_strings = {"game": "GAME_ID", "date": "GAME_DATE", "player": "PLAYER_NAME"}
    gamelog = pd.DataFrame(columns=["GAME_ID", "GAME_DATE", "PLAYER_NAME"])

    def window_short_logs(self, date):
        """The repair windows the logs per gameday; the stub has none to window."""


@pytest.fixture
def empty_start_store(tmp_path, monkeypatch):
    monkeypatch.setattr(game_starts, "LEAGUES_DIR", tmp_path)


def test_repair_and_scratch_append_emit_identical_book_fields(monkeypatch, empty_start_store):
    stats = pd.DataFrame({"Avg10": [2.0]}, index=["P"])
    cached = pd.DataFrame(
        {"Player": ["P"], "Date": ["2026-05-08"], "Avg10": [2.0], "Line": [2.0], "EV": [2.0]}
    )
    for rows, legacy_line in [
        ([_row("fanduel", 2.4, 0.55, 1.5)], 1.5),
        ([_row("fanduel", 2.4, None, None)], 1.5),
        ([], 0.0),
    ]:
        monkeypatch.setattr(base_mod, "archive", _FakeArchive(rows, legacy_line))
        append_fields = _Stub().resolve_player_market_odds(stats, "AST", "2026-05-08", _AT_2)
        repair = resolve_cached_quotes(_Stub(), "AST", cached)
        assert append_fields.iloc[0].to_dict() == repair.iloc[0].to_dict(), rows


def test_repair_runs_get_depth_only_for_depth_quoted_markets(monkeypatch, empty_start_store):
    """A market whose combo spec reads the position ``get_depth`` writes (NFL fantasy)
    pays one ``get_depth`` per gameday in the repair; every other market skips it."""
    monkeypatch.setattr(base_mod, "archive", _FakeArchive([], 0.0))
    cached = pd.DataFrame(
        {
            "Player": ["P", "Q", "P"],
            "Date": ["2026-05-08", "2026-05-08", "2026-05-09"],
            "Avg10": [2.0, 3.0, 2.5],
            "Line": [2.0, 3.0, 2.5],
            "EV": [2.0, 3.0, 2.5],
        }
    )
    expected = [(["P", "Q"], datetime.date(2026, 5, 8)), (["P"], datetime.date(2026, 5, 9))]
    for depth_quoted in (frozenset({"AST"}), frozenset()):
        calls = []

        class _DepthStub(_Stub):
            depth_quoted_markets = depth_quoted

            def get_depth(self, offers, date):
                calls.append((sorted(offers), date))  # noqa: B023  called inside this pass

        resolve_cached_quotes(_DepthStub(), "AST", cached)
        assert calls == (expected if depth_quoted else [])


def _rebuilt(matrix: pd.DataFrame, tmp_path, league: str, market: str) -> pd.DataFrame:
    """The matrix the stage hands training after a rebuild that fetched ``matrix``."""
    rebuilt, _step, _sha = prepare_matrix(
        StubStats(matrix),
        f"{league}_{market}",
        league,
        market,
        dist="SkewNormal",
        cv=config.stat_cv[league][market],
        full_rebuild=True,
        matrix_output=tmp_path,
    )
    return rebuilt


def test_pipeline_ev_inversion_remains_explicitly_synthetic(tmp_path):
    matrix = pd.DataFrame(
        {
            "Player": ["A", "B"],
            "Date": ["2026-05-08", "2026-05-09"],
            "Result": [1.0, 2.0],
            "Line": [1.5, 2.5],
            "Odds": [0.0, 0.4],
            "EV": [2.0, 2.5],
            "Archived": [True, True],
            "QuoteSource": ["legacy", "book_direct"],
            "QuoteAuthenticity": ["authentic", "authentic"],
            "QuoteSyntheticReason": [None, None],
        }
    )

    resolved = _rebuilt(matrix, tmp_path, "WNBA", "AST")

    assert bool(resolved.loc[0, "Odds_synthetic"])
    assert not bool(resolved.loc[0, "Archived"])
    assert resolved.loc[0, "QuoteSource"] == "pipeline_ev_inversion"
    assert resolved.loc[0, "QuoteAuthenticity"] == DERIVED
    assert resolved.loc[0, "QuoteSyntheticReason"] == "ev_inversion"


def test_pipeline_preserves_already_resolved_synthetic_quote_provenance(tmp_path):
    matrix = pd.DataFrame(
        {
            "Player": ["A", "B"],
            "Date": pd.to_datetime(["2026-05-08", "2026-05-09"]),
            "Result": [1.0, 2.0],
            # One line for both rows keeps the trim's range clip out of the comparison.
            "Line": [2.5, 2.5],
            "Odds": [0.5, 0.35],
            "EV": [1.5, 2.2],
            "Archived": [False, False],
            "Odds_synthetic": [True, True],
            "QuoteSource": ["model_fallback", "book_ev_inversion"],
            "QuoteAuthenticity": [SYNTHETIC, DERIVED],
            "QuoteSyntheticReason": ["no_usable_book_probability", "ev_inversion"],
            "QuoteObservedAt": [None, _AT_1],
            "QuoteBookCount": [0, 1],
        }
    )
    expected = matrix.copy(deep=True)

    resolved = _rebuilt(matrix, tmp_path, "WNBA", "AST")

    pd.testing.assert_frame_equal(resolved[expected.columns], expected)


def test_line_clip_preserves_evidence_quotes_and_regenerates_neutral_ones(tmp_path):
    rows = 100
    special = ["Direct", "Derived", "Model", "Neutral"]
    in_range = [0.5 * (i % 10 + 1) for i in range(rows)]
    matrix = pd.DataFrame(
        {
            "Player": [f"P{i}" for i in range(rows)] + special,
            "Date": pd.date_range("2026-01-01", periods=rows + len(special)),
            "Result": [2.0] * (rows + len(special)),
            "Line": [*in_range, 8.5, 6.5, 12.0, 47.0],
            "Odds": [0.5] * rows + [0.46718, 0.900301, 0.5, 0.5],
            # P0's EV is off its line: an unclipped neutral quote must keep the EV it came with.
            "EV": [0.7, *in_range[1:], 31.043097, 32.5, 12.0, 47.0],
            "Archived": [False] * rows + [True, False, False, False],
            "Odds_synthetic": [True] * rows + [False, True, True, True],
            "QuoteSource": ["model_fallback"] * rows
            + ["book_direct", "book_ev_inversion", "model_fallback", "neutral_fallback"],
            "QuoteAuthenticity": [SYNTHETIC] * rows + [AUTHENTIC, DERIVED, SYNTHETIC, SYNTHETIC],
            "QuoteSyntheticReason": ["no_usable_book_probability"] * rows
            + [None, "ev_inversion", "no_usable_book_probability", "no_usable_book_probability"],
            "QuoteObservedAt": [pd.NaT] * rows + [_AT_1, _AT_1, pd.NaT, pd.NaT],
            "QuoteBookCount": [0] * rows + [1, 1, 0, 0],
        }
    )

    rebuilt = _rebuilt(matrix, tmp_path, "NBA", "FTM").set_index("Player")

    # The top of the matrix's 5%-95% line range is 5.0; only neutral quotes are pulled into it.
    assert rebuilt.loc[special, "Line"].tolist() == [8.5, 6.5, 5.0, 5.0]
    assert rebuilt.loc[["Direct", "Derived"], "EV"].tolist() == [31.043097, 32.5]
    # A neutral quote has no book mean to keep: its EV is re-read off the clipped line at even
    # odds, which for the symmetric SkewNormal stand-in is the line itself.
    assert rebuilt.loc[["Model", "Neutral"], "Odds"].tolist() == [0.5, 0.5]
    assert rebuilt.loc[["Model", "Neutral"], "EV"].tolist() == pytest.approx([5.0, 5.0])
    assert rebuilt.loc["P0", "EV"] == 0.7
    assert set(rebuilt.columns) == set(matrix.columns) - {"Player"}
    assert audit_matrix(tmp_path / "NBA_FTM.parquet")["violations"] == []


def test_structural_pool_mask_uses_only_explicit_authenticity():
    index = pd.Index([10, 11, 12, 13])
    values = pd.Series(["authentic", "pickem", "derived", "synthetic"], index=index)
    expected = [True, False, False, False]

    assert _explicit_quote_authenticity_mask(values, index).tolist() == expected
    splits = {"quote_authenticity_validation": values}
    assert _affine_authenticity_mask(splits, "validation", index).tolist() == expected
