"""Serve-time feature log: upsert, retention, exact round trip, failure isolation.

``model/feature_log.py`` records what each model was fed, so train/serve parity can
be checked and a leg re-scored offline under another model file. The log sits on the
serving path, so the last tests drive the real ``model_prob``: every scored player is
logged, and a log that cannot be written costs no prediction. The same harness pins what a
scored record keeps for an offline replay: the model's own price beside the served one, a
SkewNormal price rebuilt from its row, an offer off its quote line anchored at the price served
there, and a quoted price pulled toward its book's. The replay's ``serve_live`` rebuilds the last
two from the log.
"""

from __future__ import annotations

import datetime
import importlib
import logging
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sportstradamus.helpers.training_quotes import ArchivedBookQuote
from sportstradamus.model import book_quotes, feature_log, offer_records
from sportstradamus.model.feature_log import (
    FEATURE_LOG_KEY,
    FEATURE_LOG_RETENTION_DAYS,
    prune_feature_log,
    upsert_feature_log,
)
from sportstradamus.prediction import persist
from sportstradamus.scripts import feature_parity
from sportstradamus.scripts.tail_pricing import serve_live
from sportstradamus.stats.mlb import StatsMLB
from sportstradamus.training.model_strategy import (
    MODEL_STRATEGY_MODEL_KEY,
    build_artifact_identity,
    get_strategy,
)
from sportstradamus.training.model_strategy.registry import incumbent_controls
from sportstradamus.training.posthoc import RETIRED_SLUGS

mp = importlib.import_module("sportstradamus.model.model_prob")

_DATE = "2026-10-04"
_NEXT_DATE = "2026-10-05"
_OBSERVED_AT = datetime.datetime(2026, 10, 4, 12, 0, 0)


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    path = tmp_path / "feature_log"
    monkeypatch.setattr(feature_log, "FEATURE_LOG_DIR", path)
    return path


def _features(avg5: dict[str, float]) -> pd.DataFrame:
    return pd.Series(avg5, name="Avg5").to_frame()


def _offers(players, date=_DATE, team="LAL") -> list[dict]:
    return [{"Player": player, "Date": date, "Team": team} for player in players]


def _upsert(
    stats,
    *,
    league="NBA",
    market="PTS",
    platform="Underdog",
    offers=None,
    stat_data=None,
    quotes=None,
) -> None:
    upsert_feature_log(
        league,
        market,
        platform,
        _offers(stats.index) if offers is None else offers,
        stat_data,
        stats,
        pd.DataFrame({"Projection": 1.0}, index=stats.index),
        [None] * len(stats) if quotes is None else quotes,
        model_version="20260901.none.abc123",
        step=1.0,
        model_weight=0.6,
        hist_gate=0.0,
    )


def _read(log_dir, slug, date=_DATE) -> pd.DataFrame:
    return pd.read_parquet(log_dir / f"date={date}" / f"{slug}.parquet")


def test_rescoring_replaces_the_row_and_keeps_every_other_row(log_dir):
    _upsert(_features({"A": 1.0, "B": 2.0}))
    _upsert(_features({"A": 9.0}))
    _upsert(_features({"A": 5.0}), platform="Sleeper")

    logged = _read(log_dir, "NBA_PTS")

    assert not logged.duplicated(FEATURE_LOG_KEY).any()
    assert logged.set_index(["Platform", "Player"])["Avg5"].to_dict() == {
        ("Underdog", "A"): 9.0,
        ("Underdog", "B"): 2.0,
        ("Sleeper", "A"): 5.0,
    }


def test_each_market_and_game_date_gets_its_own_file(log_dir):
    offers = [*_offers(["A"]), *_offers(["B"], date="2026-10-05")]
    _upsert(_features({"A": 1.0, "B": 2.0}), offers=offers)
    _upsert(_features({"A": 3.0}), league="NFL", market="rushing yards")

    assert sorted(str(path.relative_to(log_dir)) for path in log_dir.rglob("*.parquet")) == [
        "date=2026-10-04/NBA_PTS.parquet",
        "date=2026-10-04/NFL_rushing-yards.parquet",
        "date=2026-10-05/NBA_PTS.parquet",
    ]
    assert _read(log_dir, "NBA_PTS")["Player"].tolist() == ["A"]
    assert _read(log_dir, "NBA_PTS", date="2026-10-05")["Player"].tolist() == ["B"]
    assert _read(log_dir, "NFL_rushing-yards")["Market"].tolist() == ["rushing yards"]


def test_player_without_a_dated_offer_is_not_logged(log_dir):
    # "B" is a combo leg's component, fed to the model with no offer of its own; "C" is
    # an offer whose game the platform has not dated.
    offers = [*_offers(["A"]), *_offers(["C"], date=None)]
    _upsert(_features({"A": 1.0, "B": 2.0, "C": 3.0}), offers=offers)

    assert _read(log_dir, "NBA_PTS")["Player"].tolist() == ["A"]
    assert [path.name for path in log_dir.iterdir()] == [f"date={_DATE}"]


def test_fed_values_round_trip_exactly(log_dir):
    stats = pd.DataFrame(
        {
            "Float": [np.nextafter(1.0, 2.0), 1 / 3, 5e-324, -0.0],
            # Past 2**53 a float64 detour would round it.
            "Int": np.array([2**53 + 1, -7, 0, 3], dtype="int64"),
            "Home": pd.Categorical([True, False, False, True]),
            "Player position": pd.Categorical([1.0, 3.0, 3.0, 2.0]),
        },
        index=list("ABCD"),
    )
    fed = stats.copy()
    path = log_dir / f"date={_DATE}" / "NBA_PTS.parquet"

    _upsert(stats)
    first_write = pq.read_schema(path)
    # A rescoring of one player sends the other rows through read, concat and rewrite.
    _upsert(stats.loc[["A"]])

    # Categoricals land as plain typed columns, so a first write and an upsert agree and
    # a reader can open many partitions as one table.
    assert first_write.field("Home").type == pa.bool_()
    assert first_write.field("Player position").type == pa.float64()
    assert pq.read_schema(path).equals(first_write)
    logged = _read(log_dir, "NBA_PTS").set_index("Player").loc[fed.index]
    assert logged["Float"].to_numpy().tobytes() == fed["Float"].to_numpy().tobytes()
    assert logged["Int"].dtype == fed["Int"].dtype
    assert logged["Int"].tolist() == fed["Int"].tolist()
    for column in ("Home", "Player position"):
        # The values are what LightGBM matches on; recast, they are the fed categorical.
        pd.testing.assert_series_equal(
            logged[column].astype("category"), fed[column], check_names=False
        )
    pd.testing.assert_frame_equal(stats, fed)


def test_mlb_rows_carry_the_probable_pitcher_of_the_legs_own_game_date(log_dir):
    """NYY plays on both days and SEA only tomorrow: the next-game map names neither's
    starter for tomorrow.
    """
    tomorrow = "2026-10-05"
    offers = [
        *_offers(["A"], team="NYY"),
        *_offers(["B"], date=tomorrow, team="NYY"),
        *_offers(["C"], date=tomorrow, team="SEA"),
    ]
    schedule = StatsMLB()
    schedule.upcoming_games = {"NYY": {"Opponent Pitcher": "Today Arm"}}
    schedule.upcoming_games_by_date = {
        ("NYY", _DATE): {"Opponent Pitcher": "Today Arm"},
        ("NYY", tomorrow): {"Opponent Pitcher": "Tomorrow Arm"},
        ("SEA", tomorrow): {"Opponent Pitcher": "Sea Arm"},
    }
    _upsert(
        _features({"A": 1.0, "B": 2.0, "C": 3.0}),
        league="MLB",
        market="hits",
        offers=offers,
        stat_data=schedule,
    )

    assert _read(log_dir, "MLB_hits")["Opponent Pitcher"].tolist() == ["Today Arm"]
    later = _read(log_dir, "MLB_hits", date=tomorrow).set_index("Player")["Opponent Pitcher"]
    assert later.to_dict() == {"B": "Tomorrow Arm", "C": "Sea Arm"}


def test_mlb_rows_carry_where_get_depth_took_the_batting_slot(log_dir):
    """A hitter in his game's posted order is ``posted`` and one placed at his usual slot
    ``fallback``; a hitter with neither gets no slot and a blank source.
    """
    # get_depth reads a posted lineup only for a game from today on.
    game_date = datetime.date(2099, 7, 1)
    stats = StatsMLB()
    # A profile already built for the date, so get_depth's base_profile keeps it.
    stats.profile_latest_date = game_date
    stats.playerProfile = pd.DataFrame(index=["Posted", "Usual", "New"])
    stats.short_gamelog = pd.DataFrame({"playerName": ["Usual"] * 3, "battingOrder": [6, 6, 2]})
    stats.upcoming_games = {"NYY": {"Batting Order": ["Leadoff", "Posted"]}}
    offers = _offers(["Posted", "Usual", "New"], date=game_date.isoformat(), team="NYY")

    stats.get_depth(offers, game_date)
    _upsert(
        _features({"Posted": 1.0, "Usual": 2.0, "New": 3.0}),
        league="MLB",
        market="hits",
        offers=offers,
        stat_data=stats,
    )

    assert stats.playerProfile["depth"].dropna().to_dict() == {"Posted": 2, "Usual": 6}
    logged = _read(log_dir, "MLB_hits", date=game_date.isoformat()).set_index("Player")
    assert logged["Lineup Source"].to_dict() == {
        "Posted": "posted",
        "Usual": "fallback",
        "New": None,
    }


def test_prune_removes_only_partitions_past_retention(log_dir):
    # A run that scored no model market has no log directory to prune yet.
    prune_feature_log()

    today = pd.Timestamp.today().date()
    partitions = {
        age: log_dir / f"date={today - pd.Timedelta(days=age)}"
        for age in (0, FEATURE_LOG_RETENTION_DAYS, FEATURE_LOG_RETENTION_DAYS + 1)
    }
    for partition in partitions.values():
        partition.mkdir(parents=True)
        (partition / "NBA_PTS.parquet").touch()

    prune_feature_log()

    assert sorted(path.name for path in log_dir.iterdir()) == sorted(
        partitions[age].name for age in (0, FEATURE_LOG_RETENTION_DAYS)
    )


_LEAGUE, _MARKET, _PLATFORM = "NBA", "BLK", "Underdog"
_PLAYERS = ["Player A", "Player B", "Player C"]
_LINE = 1.5
_BOOK_UNDER = 0.55
_MODEL_R = 3.0
_MODEL_MEAN = np.array([0.8, 1.6, 2.4])
# Only the keys model_prob reads: the booster is stood in for by _predict.
_FILEDICT = {
    "cv": 1.0,
    "weight": 0.6,
    "temperature": 1.0,
    "dispersion_cal": 1.0,
    "skew_cal": 0.0,
    "shape_ceiling": None,
    "distribution": "NegBin",
    "step": 1,
    "normalized": False,
    "offset_meta": None,
    "target_normalization": "ratio_meanyr",
    "posthoc": "none",
    "posthoc_blob": None,
    "pit_recal_blob": None,
    "model_version": "20260901.none.abc123",
}


class _StubArchive:
    """The two archive surfaces model_prob reads: the book cohort and the league totals.

    A player in ``unquoted`` has no book row, so his blend runs model-only.
    """

    default_totals = {_LEAGUE: 220.0}

    def __init__(self, unquoted=()):
        self.unquoted = set(unquoted)

    def get_training_quote_inputs(self, league, market, date, entities, at=None, levelled=False):
        rows = [
            ArchivedBookQuote(book, None, _BOOK_UNDER, _LINE, _OBSERVED_AT)
            for book in ("fanduel", "draftkings")
        ]
        return {
            entity: ([], None) if entity in self.unquoted else (rows, _LINE) for entity in entities
        }


def _predict(_filedict, _market, _stat_data, player_stats, *_args) -> pd.DataFrame:
    """Stand in for the booster, keeping ``build_prob_params``' in-place category cast."""
    for column in ("Home", "Player position"):
        player_stats[column] = player_stats[column].astype("category")
    return pd.DataFrame(
        {"total_count": _MODEL_R, "probs": _MODEL_MEAN / (_MODEL_R + _MODEL_MEAN)},
        index=player_stats.index,
    )


def _score(
    monkeypatch,
    tmp_path,
    also_next_day=(),
    *,
    filedict=None,
    predict=_predict,
    stat_zi=None,
    lines=None,
    unquoted=(),
) -> pd.DataFrame:
    """Serve three NBA BLK offers through the real ``model_prob``; return its records.

    A player named in ``also_next_day`` is offered again a day later, listed last.
    ``filedict`` and ``predict`` default to the NegBin pickle and its booster stand-in.
    ``lines`` offers a player off the quote line ``_LINE``; a player in ``unquoted`` has no
    book quote.
    """
    pickle_path = tmp_path / "NBA_BLK.mdl"
    with open(pickle_path, "wb") as outfile:
        pickle.dump(filedict or _FILEDICT, outfile)
    stub_archive = _StubArchive(unquoted)
    monkeypatch.setattr(mp, "model_pickle_path", lambda _league, _market: str(pickle_path))
    monkeypatch.setattr(mp, "stat_zi", stat_zi or {})
    monkeypatch.setattr(mp, "build_prob_params", predict)
    monkeypatch.setattr(book_quotes, "archive", stub_archive)
    monkeypatch.setattr(offer_records, "archive", stub_archive)
    offers = [
        {
            "Player": player,
            "League": _LEAGUE,
            "Team": "LAL",
            "Opponent": "BOS",
            "Date": _DATE,
            "Market": _MARKET,
            "Market Level": "player",
            "Line": (lines or {}).get(player, _LINE),
            "Boost": 1.0,
            "Boost_Over": 1.0,
            "Boost_Under": 1.0,
        }
        for player in _PLAYERS
    ]
    offers += [offer | {"Date": _NEXT_DATE} for offer in offers if offer["Player"] in also_next_day]
    player_stats = pd.DataFrame(
        {
            "Avg5": [1.0, 2.0, 3.0],
            "MeanYr": [0.9, 1.7, 2.2],
            "Home": [True, False, True],
            "Player position": [5.0, 4.0, 5.0],
            "Defense avg": [0.1, -0.2, 0.3],
        },
        index=_PLAYERS,
    )
    records = mp.model_prob(
        offers, _LEAGUE, _MARKET, _PLATFORM, SimpleNamespace(league=_LEAGUE), player_stats
    )
    return pd.DataFrame(records).sort_values("Player", ignore_index=True)


def test_model_prob_logs_each_scored_player(log_dir, monkeypatch, tmp_path):
    served = _score(monkeypatch, tmp_path)

    logged = _read(log_dir, "NBA_BLK")
    assert logged[FEATURE_LOG_KEY].to_dict("list") == {
        "League": [_LEAGUE] * 3,
        "Market": [_MARKET] * 3,
        "Platform": [_PLATFORM] * 3,
        "Player": _PLAYERS,
        "Date": [_DATE] * 3,
    }
    assert logged["Scored At"].notna().all()
    assert logged[["Model Version", "Step", "Model Weight", "Hist Gate"]].drop_duplicates().to_dict(
        "records"
    ) == [
        {
            "Model Version": _FILEDICT["model_version"],
            "Step": _FILEDICT["step"],
            "Model Weight": _FILEDICT["weight"],
            "Hist Gate": 0,
        }
    ]
    # What the model was fed, categoricals as their values.
    assert logged["Avg5"].tolist() == [1.0, 2.0, 3.0]
    assert logged["Home"].tolist() == [True, False, True]
    assert logged["Player position"].tolist() == [5.0, 4.0, 5.0]
    # Its own outputs, ahead of the book blend that moves the served Projection.
    np.testing.assert_allclose(logged["total_count"], _MODEL_R)
    np.testing.assert_allclose(logged["Projection"], _MODEL_MEAN)
    assert not np.allclose(served["Projection"], _MODEL_MEAN)
    # The book leg it was blended with, and the quote that leg was inverted from.
    assert logged["Market Projection"].notna().all()
    assert logged["Quote Line"].tolist() == [_LINE] * 3
    assert logged["Quote Books"].tolist() == [2.0] * 3
    assert logged["Quote Observed At"].tolist() == [pd.Timestamp(_OBSERVED_AT)] * 3
    np.testing.assert_allclose(logged["Quote Over Prob"], 1 - _BOOK_UNDER)
    assert served["Player"].tolist() == _PLAYERS


class _PlainAnchor:
    """A plain booster stand-in on one spaced column, which LightGBM names with an underscore."""

    def feature_name(self):
        return ["Defense_avg"]

    def predict(self, rows):
        return 1.0 + rows["Defense avg"].to_numpy()


def test_model_prob_serves_the_pickles_mean_anchor(log_dir, monkeypatch, tmp_path):
    """An anchored pickle's plain booster sets the model's own Projection on the market path."""
    _score(monkeypatch, tmp_path, filedict={**_FILEDICT, "mean_anchor": _PlainAnchor()})

    np.testing.assert_allclose(_read(log_dir, "NBA_BLK")["Projection"], [1.1, 0.8, 1.3])


def test_standalone_prob_is_the_models_own_price_of_the_chosen_side(log_dir, monkeypatch, tmp_path):
    """The offline replay of the logged outputs at the offer line; only Win Prob is blended."""
    for weight, temperature in [(0.6, 1.0), (1.0, 1.5), (1.0, 1.0)]:
        filedict = _FILEDICT | {"weight": weight, "temperature": temperature}
        served = _score(monkeypatch, tmp_path, filedict=filedict)

        outputs = _read(log_dir, "NBA_BLK").set_index("Player").loc[served["Player"]]
        over = feature_parity.over_probability(outputs, filedict, served["Line"])
        np.testing.assert_allclose(
            served["Standalone Prob"], np.where(served["Bet"] == "Over", over, 1 - over)
        )
        # A book blend or a temperature moves the served price; with neither the two agree.
        unmoved = weight == 1.0 and temperature == 1.0
        np.testing.assert_array_equal(
            np.isclose(served["Standalone Prob"], served["Win Prob"]), [unmoved] * len(served)
        )
        assert (served["Hist Gate"] == 0).all()
        assert (served["Skew Cal"] == 0).all()
        assert served["Served Skew"].isna().all()


_SN_FILEDICT = _FILEDICT | {
    "distribution": "SkewNormal",
    "cv": 0.5,
    "step": 0.5,
    "weight": 0.7,
    "dispersion_cal": 1.25,
    "skew_cal": 0.4,
}
_SN_ZERO_RATE = 0.2
_RECORD_DECISION_COLS = [
    "Standalone Prob",
    "Served Skew",
    "Skew Cal",
    "Hist Gate",
    "Market Prob Implied",
    "Uncut Win Prob",
]


def test_a_pickle_signed_with_a_retired_map_serves_without_it(log_dir, monkeypatch, tmp_path):
    """The cells last trained with a level-and-slope map keep their pickles until a retrain."""
    plain = _FILEDICT | {"temperature": 1.4, "target_normalization": "none"}
    spec = get_strategy("NegBin")
    controls = incumbent_controls(spec, {"dist": "NegBin"})
    unmapped = _score(monkeypatch, tmp_path, filedict=plain)

    for slug in RETIRED_SLUGS:
        identity = build_artifact_identity(
            "NegBin", _LEAGUE, _MARKET, controls | {"posthoc": slug}, matrix_hash="d" * 64
        )
        mapped = plain | {
            "posthoc": slug,
            "posthoc_blob": {"kind": "platt", "a": 0.68, "b": -0.18},
            "expected_columns": ["MeanYr"],
            MODEL_STRATEGY_MODEL_KEY: identity.as_model_blob(),
        }
        pd.testing.assert_frame_equal(_score(monkeypatch, tmp_path, filedict=mapped), unmapped)


def _predict_skewnormal(_filedict, _market, _stat_data, player_stats, *_args) -> pd.DataFrame:
    """A SkewNormal booster's raw ratio-space output, with ``_predict``'s category cast."""
    for column in ("Home", "Player position"):
        player_stats[column] = player_stats[column].astype("category")
    return pd.DataFrame(
        {"loc": [1.1, 0.9, 1.2], "scale": [0.6, 0.5, 0.4], "alpha": [0.8, -0.5, 1.5]},
        index=player_stats.index,
    )


def test_a_skewnormal_win_prob_reprices_from_its_record(log_dir, monkeypatch, tmp_path):
    """Model Param, Served Skew, Gate, Projection, Line and Step rebuild the served price.

    The pickle's temperature is 1 and its post-hoc none, so that price is the served CDF alone.
    """
    served = _score(
        monkeypatch,
        tmp_path,
        filedict=_SN_FILEDICT,
        predict=_predict_skewnormal,
        stat_zi={_LEAGUE: {_MARKET: _SN_ZERO_RATE}},
    )

    def reprice(skew: pd.Series) -> np.ndarray:
        shape = pd.DataFrame(
            {
                "Line": served["Line"],
                "Model Sigma": served["Model Param"],
                "Model Skew": skew,
                "Model Gate": served["Gate"],
            }
        )
        # Projection is the gated marginal mean; the pricing reads the mean of the ungated part.
        base_mean = (served["Projection"] / (1 - served["Gate"])).to_numpy()
        step = served["Step"].iat[0]
        over = mp.model_over_and_push(shape, "SkewNormal", served["CV"].iat[0], step, base_mean)[0]
        return np.where(served["Bet"] == "Over", over, 1 - over)

    assert served[["Hist Gate", "Skew Cal"]].drop_duplicates().to_dict("records") == [
        {"Hist Gate": _SN_ZERO_RATE, "Skew Cal": _SN_FILEDICT["skew_cal"]}
    ]
    np.testing.assert_allclose(reprice(served["Served Skew"]), served["Win Prob"])
    # The blend's own skew, before the shift, prices what serving never offered.
    unshifted = reprice(served["Served Skew"] - served["Skew Cal"])
    assert not np.isclose(unshifted, served["Win Prob"]).any()

    # The dashboard snapshot keeps the served shape the fit's curve is drawn from, and none of
    # the other history-only columns. It orders by the stamp's EV, which a scoring run lays on
    # after this test's records.
    for name in ("CURRENT_OFFERS_PATH", "CURRENT_PARLAYS_PATH", "CURRENT_META_PATH"):
        monkeypatch.setattr(persist, name, tmp_path / getattr(persist, name).name)
    persist.write_current_offers(served.assign(EV=np.nan), pd.DataFrame(), [_LEAGUE], [_PLATFORM])
    snapshot = pd.read_parquet(persist.CURRENT_OFFERS_PATH)
    shape = ["Player", "Model Param", "Served Skew"]
    pd.testing.assert_frame_equal(
        snapshot[shape].sort_values("Player", ignore_index=True), served[shape]
    )
    assert snapshot.columns.intersection(_RECORD_DECISION_COLS).tolist() == ["Served Skew"]


def _overwrite_quote_column(monkeypatch, column: str, value) -> None:
    """Have the next ``_score`` record every row's quote with ``column`` set to ``value``."""

    def annotate(frame, quotes):
        book_quotes.annotate_quote_provenance(frame, quotes)
        frame[column] = value

    monkeypatch.setattr(mp, "annotate_quote_provenance", annotate)


def _served_over(served: pd.DataFrame) -> np.ndarray:
    return np.where(served["Bet"] == "Over", served["Win Prob"], 1 - served["Win Prob"])


def _replay_rows(served: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """The served offers as ``tail_pricing`` rung rows, each from its feature-log row."""
    return pd.DataFrame(
        {
            "Line": served["Line"].to_numpy(),
            "Test Line": logged["Quote Line"].to_numpy(),
            "QuoteAuthenticity": logged["Quote Authenticity"].to_numpy(),
            "EV": logged["Projection"].to_numpy(),
            "Book_EV": logged["Market Projection"].to_numpy(),
            "R_model": logged["Model R"].to_numpy(),
        }
    )


def test_an_offer_off_its_quote_line_is_anchored_there(log_dir, monkeypatch, tmp_path):
    """Off its sportsbook quote's line an offer serves the price at that line, moved by the
    model's own odds; at the quote line, or with no quote, it serves the unanchored price.
    The replay's ``serve_live`` prices every row alike from the logged inputs.
    """
    filedict = _FILEDICT | {"temperature": 2.5}
    lines, unquoted = {"Player B": 2.5, "Player C": 2.5}, ("Player C",)
    anchored = _score(monkeypatch, tmp_path, filedict=filedict, lines=lines, unquoted=unquoted)
    logged = _read(log_dir, "NBA_BLK").set_index("Player").loc[anchored["Player"]]
    _overwrite_quote_column(monkeypatch, "Quote Line", np.nan)
    unanchored = _score(monkeypatch, tmp_path, filedict=filedict, lines=lines, unquoted=unquoted)

    assert anchored["Player"].tolist() == _PLAYERS
    moved = (anchored["Player"] == "Player B").to_numpy()
    pd.testing.assert_frame_equal(
        anchored.loc[~moved, ["Bet", "Win Prob"]], unanchored.loc[~moved, ["Bet", "Win Prob"]]
    )
    # The temperature pulls a line above the quote toward even; the anchor keeps the model's drop.
    assert _served_over(anchored)[moved] < _served_over(unanchored)[moved]
    replayed = serve_live(_replay_rows(anchored, logged), filedict | {"hist_gate": 0.0})[0]
    np.testing.assert_allclose(replayed, _served_over(anchored), rtol=1e-12)


def test_a_quote_that_is_not_a_sportsbooks_never_anchors(log_dir, monkeypatch, tmp_path):
    """A derived component sum's quote sits at the DFS line, and a DFS line never anchors."""
    filedict, lines = _FILEDICT | {"temperature": 2.5}, {"Player B": 2.5}
    _overwrite_quote_column(monkeypatch, "Quote Authenticity", "derived")
    derived = _score(monkeypatch, tmp_path, filedict=filedict, lines=lines)
    _overwrite_quote_column(monkeypatch, "Quote Line", np.nan)
    unanchored = _score(monkeypatch, tmp_path, filedict=filedict, lines=lines)

    pd.testing.assert_frame_equal(derived[["Bet", "Win Prob"]], unanchored[["Bet", "Win Prob"]])


# Off one half, where the pull's two weights are equal and swapping them would go unseen.
_BOOK_PULL = 0.25


def test_a_quoted_price_is_pulled_toward_its_book(log_dir, monkeypatch, tmp_path):
    """A pickle's ``book_pull`` serves ``pull * book + (1 - pull) * price`` on a row with an
    authentic sportsbook quote, Player B's from his anchored price; the unquoted Player C keeps
    his, as does a pick'em quote's book price. The replay's ``serve_live`` rebuilds the pulled
    prices from the logged inputs.
    """
    filedict = _FILEDICT | {"temperature": 2.5}
    lines, unquoted = {"Player B": 2.5, "Player C": 2.5}, ("Player C",)
    unpulled = _score(monkeypatch, tmp_path, filedict=filedict, lines=lines, unquoted=unquoted)
    pulling = filedict | {"book_pull": _BOOK_PULL}
    pulled = _score(monkeypatch, tmp_path, filedict=pulling, lines=lines, unquoted=unquoted)
    logged = _read(log_dir, "NBA_BLK").set_index("Player").loc[pulled["Player"]]

    quoted = (pulled["Player"] != "Player C").to_numpy()
    pd.testing.assert_frame_equal(
        pulled.loc[~quoted, ["Bet", "Win Prob"]], unpulled.loc[~quoted, ["Bet", "Win Prob"]]
    )
    # On a quoted record Market Prob is the book's price of the chosen side at the offer's line.
    book = np.where(pulled["Bet"] == "Over", pulled["Market Prob"], 1 - pulled["Market Prob"])
    expected = _BOOK_PULL * book + (1 - _BOOK_PULL) * _served_over(unpulled)
    np.testing.assert_allclose(_served_over(pulled)[quoted], expected[quoted], rtol=1e-12)
    assert not np.isclose(_served_over(pulled), _served_over(unpulled))[quoted].any()
    knobs = pulling | {"hist_gate": 0.0, "league": _LEAGUE, "market": _MARKET}
    replayed = serve_live(_replay_rows(pulled, logged), knobs)[0]
    np.testing.assert_allclose(replayed, _served_over(pulled), rtol=1e-12)

    _overwrite_quote_column(monkeypatch, "Quote Authenticity", "pickem")
    pd.testing.assert_frame_equal(
        _score(monkeypatch, tmp_path, filedict=pulling, lines=lines, unquoted=unquoted),
        _score(monkeypatch, tmp_path, filedict=filedict, lines=lines, unquoted=unquoted),
    )


def test_a_two_date_player_is_priced_and_logged_for_his_earlier_game(
    log_dir, monkeypatch, tmp_path
):
    """A player has one feature row, his earlier game's: the book leg and the log follow it."""
    asked = []
    quote_inputs = _StubArchive.get_training_quote_inputs

    def recording(self, league, market, date, entities, at=None):
        asked.append(date)
        return quote_inputs(self, league, market, date, entities, at)

    monkeypatch.setattr(_StubArchive, "get_training_quote_inputs", recording)

    _score(monkeypatch, tmp_path, also_next_day=_PLAYERS[:1])

    assert set(asked) == {_DATE}
    assert _read(log_dir, "NBA_BLK")["Player"].tolist() == _PLAYERS
    assert not (log_dir / f"date={_NEXT_DATE}").exists()


def test_failed_log_write_costs_no_prediction(log_dir, monkeypatch, tmp_path, caplog):
    served = _score(monkeypatch, tmp_path)

    for error in (OSError("disk full"), pa.ArrowInvalid("mixed column"), KeyError("Date")):

        def fail(*_args, error=error, **_kwargs):
            raise error

        monkeypatch.setattr(feature_log, "atomic_write_parquet", fail)
        caplog.clear()
        with caplog.at_level(logging.ERROR, logger="log"):
            served_without_log = _score(monkeypatch, tmp_path)

        assert "NBA_BLK feature log not written" in caplog.text, error
        pd.testing.assert_frame_equal(served_without_log, served)
