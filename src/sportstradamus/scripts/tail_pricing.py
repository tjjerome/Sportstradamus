"""Price a cell's held-out test rows at every DFS rung the archive ladder held for them.

The pricing half of the tail scorecard; ``tail_scorecard`` replays the 5 %-edge rule on what this
builds. A test row is re-served from its dump's model-only parameters and the cell pickle's
serving knobs. The training convention must first rebuild the dump's own ``P`` (the
self-check that the chain is the pickle's); the serving convention then prices each Underdog
and Sleeper rung the ladder held for the row. At the rungs both conventions anchor a line off
an authentic row's own line there, as serving anchors an offer off its sportsbook quote's
line. A refit pickle prices no row dated on or before its ``refit_through``, which its booster
trained on (``out_of_sample``, shared by every scorer that re-serves rows through a pickle).
Every input is read-only, the archive opened ``read_only``.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Collection
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from tqdm import tqdm

from sportstradamus.helpers import (
    GATE_PUBLISH_THRESHOLD,
    anchor_to_reference,
    apply_book_pull,
    apply_cdf_recal,
    apply_temperature,
    fused_loc,
    get_odds,
)
from sportstradamus.helpers.distributions import DP_PHI_CEILING, DecodedParams, predictive_std
from sportstradamus.helpers.io import MODELS_DIR, model_pickle_path, resolve_model_version
from sportstradamus.helpers.training_quotes import AUTHENTIC, DFS_PLATFORM_BOOKS
from sportstradamus.model.offer_records import book_over_prob
from sportstradamus.scripts.tail_information import information_rows
from sportstradamus.training.model_strategy import BASE_STRUCTURAL_STRATEGY
from sportstradamus.training.posthoc import (
    PROB_STAGE,
    apply_posthoc,
    correct_fused_mean,
    served_mean,
)

# The DFS boards the live recommender prices; the other DFS books never post a leg here.
SCORED_PLATFORMS = ("Underdog", "Sleeper")

# The served pickles, as a filesystem path a sandbox run's models directory can stand in for.
SERVED_MODELS_DIR = Path(str(MODELS_DIR))

# What re-serving a test row and its information test need: the shared columns, then each
# family's model-only fusion inputs. A dump without them predates the shape persist.
_TEST_COLUMNS = [
    "Player",
    "Date",
    "Result",
    "Line",
    "EV",
    "Book_EV",
    "P",
    "P_standalone",
    "Odds",
    "QuoteAuthenticity",
    "StructuralStrategy",
]
_FAMILY_COLUMNS = {
    "SkewNormal": ["SN_Sigma_model", "SN_Alpha_model"],
    "NegBin": ["R_model"],
    "ZINB": ["R_model", "Gate_model"],
    "DPO": ["DP_PHI_model"],
}
_KNOBS = (
    "distribution",
    "weight",
    "cv",
    "dispersion_cal",
    "skew_cal",
    "hist_gate",
    "step",
    "temperature",
    "posthoc",
    "posthoc_blob",
    "pit_recal_blob",
)

# The prototype rebuilt P to 1e-13 on every cell; past 1e-6 the chain is not the pickle's.
RECONSTRUCTION_TOL = 1e-6

_RUNG_SQL = """
WITH rung AS (
    SELECT k.rid, l.book AS platform, l.line, arg_max(l.p_over, l.observed_at) AS p_dfs,
        max(l.observed_at) AS last_poll
    FROM test_rows k JOIN ladder l ON l.league = $league AND l.market = $market
        AND l.game_date = k.game_date AND l.entity = k.player
    WHERE list_contains($platforms, l.book)
    GROUP BY ALL
), books AS (
    SELECT r.rid, r.platform, r.line, count(DISTINCT l.book) AS n_books
    FROM rung r JOIN test_rows k USING (rid) JOIN ladder l ON l.league = $league
        AND l.market = $market AND l.game_date = k.game_date AND l.entity = k.player
        AND l.line = r.line AND l.observed_at <= r.last_poll
    WHERE NOT list_contains($dfs, l.book)
    GROUP BY ALL
), book_lines AS (
    SELECT r.rid, r.platform, r.line, arg_max(o.line, o.observed_at) AS book_line
    FROM rung r JOIN test_rows k USING (rid) JOIN odds o ON o.league = $league
        AND o.market = $market AND o.game_date = k.game_date AND o.entity = k.player
        AND o.observed_at <= r.last_poll AND o.line IS NOT NULL
    WHERE NOT list_contains($dfs, o.book)
    GROUP BY r.rid, r.platform, r.line, o.book
), consensus AS (
    SELECT rid, platform, line, median(book_line) AS consensus FROM book_lines GROUP BY ALL
)
SELECT rung.*, coalesce(books.n_books, 0) AS n_books, consensus.consensus
FROM rung LEFT JOIN books USING (rid, platform, line)
    LEFT JOIN consensus USING (rid, platform, line)
-- finalize_records breaks Distance ties by board order, so the board order must not vary.
ORDER BY rid, platform, line
"""


class CellExcludedError(Exception):
    """A cell the scorecard cannot score; the message is the reason it prints."""


def open_archive(path: Path) -> duckdb.DuckDBPyConnection:
    """Open the odds archive read-only and pin the process's Archive singleton to it.

    ``finalize_records`` reads ``archive.default_totals``, which constructs the Archive
    singleton; the two environment switches point it at this file in read-only mode, so
    nothing this run opens can take DuckDB's writer lock (DuckDB also refuses to open a
    file this process already holds in a second mode).
    """
    os.environ["SPORTSTRADAMUS_ARCHIVE_DB"] = str(path)
    os.environ["SPORTSTRADAMUS_ARCHIVE_READ_ONLY"] = "1"
    return duckdb.connect(str(path), read_only=True)


def ladder_rungs(
    con: duckdb.DuckDBPyConnection, league: str, market: str, test_rows: pd.DataFrame
) -> pd.DataFrame:
    """Every Underdog/Sleeper rung the ladder held for each test row, at its last poll.

    ``test_rows`` carries ``rid``, ``game_date`` and ``player``. Per rung: the platform's
    stored over-price at its last poll (``p_dfs``), that poll's time, how many sportsbooks
    had a rung at the same line by then (``n_books``) and the decision-time ``consensus``:
    the median over sportsbooks of each one's latest line observed by the last poll.
    """
    con.register("test_rows", test_rows)
    params = {
        "league": league,
        "market": market,
        "platforms": list(SCORED_PLATFORMS),
        "dfs": sorted(DFS_PLATFORM_BOOKS),
    }
    return con.execute(_RUNG_SQL, params).df()


def _training_weight(rows: pd.DataFrame, knobs: dict) -> np.ndarray:
    # Training blends authentic rows at the fitted weight and every other row at 1 (the model
    # alone); serving blends every row at the fitted weight.
    return np.where(rows["QuoteAuthenticity"].eq(AUTHENTIC), knobs["weight"], 1.0)


def served_market_ev(board: pd.DataFrame, knobs: dict, league: str, market: str) -> pd.Series:
    """Serving's ``Market EV``: the book's over-probability at ``Line``, from ``Market Projection``.

    NaN where ``Market Projection`` is. Serving decodes with the cell's zero rate on the
    zero-inflated family only, though NegBin and DPO pickles carry one too.
    """
    dist = knobs["distribution"]
    zero_rate = knobs["hist_gate"] if dist == "ZINB" else None
    return book_over_prob(board, dist, knobs["cv"], knobs["step"], zero_rate, league, market)


def _book_prob(rows: pd.DataFrame, knobs: dict) -> np.ndarray:
    """The sportsbook's over-probability the book pull leans toward, NaN off an authentic row.

    At a dump row's own line it is the training layer's ``1 - Odds``; at a priced rung (a frame
    with ``Test Line``) it is serving's ``Market EV``, ``Book_EV`` decoded at the rung's line.
    """
    authentic = rows["QuoteAuthenticity"].eq(AUTHENTIC)
    if "Test Line" not in rows:
        return (1 - rows["Odds"]).where(authentic).to_numpy(float)
    board = rows[["Line"]].assign(**{"Market Projection": rows["Book_EV"].where(authentic)})
    decoded = served_market_ev(board, knobs, knobs["league"], knobs["market"])
    return decoded.reindex(rows.index).to_numpy(float)


def serve(
    rows: pd.DataFrame,
    knobs: dict,
    w_row: np.ndarray,
    ev_book: np.ndarray,
    gate_book: np.ndarray | None = None,
    ref_line: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-serve test rows from their persisted model-only parameters at each row's ``Line``.

    The pickle's chain in serving order: ``fused_loc`` at per-row model weight ``w_row``
    against book base mean ``ev_book``, ``correct_fused_mean``, the dispersion / skew
    calibration (DPO phi capped at its ceiling), ``get_odds`` at the pickle's ``step``,
    the whole-CDF recal, temperature, then a PROB_STAGE posthoc. Training and serving
    differ only in ``w_row``, ``ev_book`` and ``gate_book``.

    ``gate_book`` is a ZINB cell's per-row book gate (the X3 rung leg); ``None`` is the
    pickle's ``hist_gate``. ``ref_line`` is each row's reference line, NaN for none: a row
    off it is anchored there as serving anchors an offer off its quote line
    (``anchor_to_reference``); ``None`` anchors no row.

    Last, a pickle's ``book_pull`` pulls each authentic row's price toward the book's
    (``_book_prob``, ``apply_book_pull``); knobs without one pull nothing.

    Returns:
        ``(p_over, mean, sd)``: the calibrated over-probability, and the served
        distribution's mean and SD with its zero-inflation gate folded in.
    """
    dist, cv, step = knobs["distribution"], knobs["cv"], knobs["step"]
    slug, blob, shape_cal = knobs["posthoc"], knobs["posthoc_blob"], knobs["dispersion_cal"]
    ev_model = rows["EV"].to_numpy(float)
    line = rows["Line"].to_numpy(float)
    if dist == "SkewNormal":
        gate_kw = {}
        if knobs["hist_gate"] > GATE_PUBLISH_THRESHOLD:
            # The CSV's Gate is training's blend w_train * gate_model against a 0 book gate;
            # dividing the training weight back out recovers the gate either arm re-blends.
            gate_model = rows["Gate"].to_numpy(float) / _training_weight(rows, knobs)
            gate_kw = {"gate_model": gate_model, "gate_book": 0.0}
        base, sigma, skew, gate = fused_loc(
            w_row,
            ev_model,
            ev_book,
            cv,
            dist,
            sigma=rows["SN_Sigma_model"].to_numpy(float),
            skew_alpha=rows["SN_Alpha_model"].to_numpy(float),
            **gate_kw,
        )
        base = correct_fused_mean(slug, blob, base, gate)
        shape = DecodedParams(ev=base, sigma=sigma * shape_cal, skew=skew + knobs["skew_cal"])
        odds_kw = {"sigma": shape.sigma, "skew_alpha": shape.skew, "gate": gate}
    elif dist == "DPO":
        phi_model = rows["DP_PHI_model"].to_numpy(float)
        base, phi, gate = fused_loc(w_row, ev_model, ev_book, cv, dist, phi=phi_model)
        base = correct_fused_mean(slug, blob, base, gate)
        shape = DecodedParams(ev=base, phi=np.minimum(phi * shape_cal, DP_PHI_CEILING))
        odds_kw = {"phi": shape.phi}
    else:
        gate_kw = {}
        if dist == "ZINB":
            gate_kw = {
                "gate_model": rows["Gate_model"].to_numpy(float),
                "gate_book": knobs["hist_gate"] if gate_book is None else gate_book,
            }
        r_model = rows["R_model"].to_numpy(float)
        r, p, gate = fused_loc(w_row, ev_model, ev_book, cv, "NegBin", r=r_model, **gate_kw)
        base = correct_fused_mean(slug, blob, r * (1 - p) / p, gate)
        shape = DecodedParams(ev=base, r=r * shape_cal)
        odds_kw = {"r": shape.r, "gate": gate}

    def priced_at(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = 1 - apply_cdf_recal(
            knobs["pit_recal_blob"], get_odds(at, base, dist, step=step, **odds_kw)
        )
        served = apply_temperature(raw, knobs["temperature"])
        return raw, apply_posthoc(slug, blob, served) if slug in PROB_STAGE else served

    raw_over, p_over = priced_at(line)
    if ref_line is not None:
        moved = np.isfinite(ref_line) & (ref_line != line)
        raw_ref, served_ref = priced_at(np.where(moved, ref_line, line))
        p_over = np.where(moved, anchor_to_reference(raw_over, raw_ref, served_ref), p_over)
    if (pull := knobs.get("book_pull")) is not None:
        p_over = apply_book_pull(p_over, _book_prob(rows, knobs), pull)
    gate = 0.0 if gate is None else np.asarray(gate, dtype=float)
    # A zero-inflated family is a point mass at 0 of weight gate beside the base distribution.
    sd = np.sqrt((1 - gate) * predictive_std(dist, shape) ** 2 + gate * (1 - gate) * base**2)
    return p_over, served_mean(base, gate), sd


def served_over(rows: pd.DataFrame, dump: Path, models_dir: Path | None = None) -> pd.Series:
    """A dump's ``P`` as serving prices its rows now; every reader of a dump's ``P`` takes it here.

    A dump written before 2027-01-02 by a cell of ``posthoc.RETIRED_SLUGS`` holds ``P`` with a map
    applied that nothing serves any more. Its rows are priced again under the training convention,
    without the map. Any other dump's ``P`` comes back as it stands.

    ``rows`` are the dump's, with the columns ``serve`` reads. The pickle that wrote them is in
    ``models_dir``; unnamed, it is beside the dump (a confirm walk's snapshot) or in the
    ``models`` folder next to the dump's own, and a dump with neither is a trial of today's code.
    """
    name = f"{dump.stem}.mdl"
    folders = [dump.parent, dump.parent.parent / "models"] if models_dir is None else [models_dir]
    pickle_path = next((folder / name for folder in folders if (folder / name).is_file()), None)
    if pickle_path is None:
        return rows["P"]
    with pickle_path.open("rb") as infile:
        filedict = pickle.load(infile)  # noqa: S301 - a model file this box wrote
    if (filedict.get("posthoc_blob") or {}).get("kind") != "platt":
        return rows["P"]
    book = rows["Book_EV"].to_numpy(float)
    return pd.Series(serve(rows, filedict, _training_weight(rows, filedict), book)[0], rows.index)


def reconstruction_error(rows: pd.DataFrame, knobs: dict) -> float:
    """Max |P_rebuilt - P| over test rows re-served under the training convention.

    Training blends with ``_training_weight`` against ``Book_EV`` at the pickle's step;
    NaN (a row the chain cannot price) counts as a failure.
    """
    rebuilt, _, _ = serve(
        rows, knobs, _training_weight(rows, knobs), rows["Book_EV"].to_numpy(float)
    )
    return float(np.max(np.abs(rebuilt - rows["P"].to_numpy(float))))


def _reference_line(rows: pd.DataFrame) -> np.ndarray | None:
    """The line each priced rung is anchored at, NaN for none; ``None`` for own-line rows.

    Serving anchors at the sportsbook quote's line, so a rung anchors at its test row's own
    ``Test Line`` where that row is authentic; a pick'em line never anchors. Rows at their own
    line carry no ``Test Line``.
    """
    if "Test Line" not in rows:
        return None
    return rows["Test Line"].where(rows["QuoteAuthenticity"].eq(AUTHENTIC)).to_numpy(float)


def serve_live(rows: pd.DataFrame, knobs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``serve`` under the serving convention, at each row's ``Line``.

    Serving blends every row at the pickle's weight, against ``Book_EV`` on authentic rows
    and the model's own ``EV`` on the rest (no sportsbook mean to pull toward). A priced rung
    off its authentic test row's line is anchored there (``_reference_line``).
    """
    authentic = rows["QuoteAuthenticity"].eq(AUTHENTIC)
    book = rows["Book_EV"].where(authentic, rows["EV"]).to_numpy(float)
    return serve(
        rows, knobs, np.full(len(rows), knobs["weight"]), book, ref_line=_reference_line(rows)
    )


def dump_paths(directory: Path, leagues: Collection[str]) -> list[Path]:
    """The ``{LEAGUE}_{market}.csv`` dumps in ``directory``, sorted.

    An empty ``leagues`` keeps every league's dumps; otherwise only the named leagues'.
    """
    return sorted(
        path
        for path in directory.glob("*.csv")
        if not leagues or path.stem.split("_", 1)[0] in leagues
    )


def out_of_sample(rows: pd.DataFrame, refit_through: str | None, cell: str) -> pd.DataFrame:
    """The ``rows`` dated after ``refit_through``: the rows a refit pickle's booster never saw.

    A refit pickle's booster trained on every row through ``refit_through`` (an ISO date), so
    re-serving an earlier row through it scores the row in sample. The rows dropped are
    reported per ``cell``; ``None``, a pickle that was not refit, keeps every row.

    Raises:
        CellExcludedError: ``rows`` is not empty and every row is on or before
            ``refit_through``.
    """
    if refit_through is None:
        return rows
    # ISO dates order as text, so the rows' day strings compare unparsed, as ``start`` does.
    unseen = rows[rows["Date"] > refit_through]
    if dropped := len(rows) - len(unseen):
        if unseen.empty:
            raise CellExcludedError(
                f"every {cell} row ({rows['Date'].min()} to {rows['Date'].max()}) is on or "
                f"before refit_through {refit_through}, in the refit's training rows"
            )
        tqdm.write(
            f"{cell}: dropped {dropped} of {len(rows)} rows on or before refit_through "
            f"{refit_through} (in the refit's training rows)"
        )
    return unseen


def load_cell(path: Path, models_dir: Path = SERVED_MODELS_DIR) -> tuple[pd.DataFrame, dict, float]:
    """A dump's test rows and its pickle's serving knobs, checked to rebuild the dump's own ``P``.

    The pickle is read from ``models_dir`` (a sandbox run's own models beside its own dumps).

    Returns:
        ``(rows, knobs, error)``. ``rows`` holds ``_TEST_COLUMNS`` and the family's model-only
        columns. ``knobs`` holds the pickle's serving knobs, ``book_pull`` and ``refit_through``
        (``None`` on a pickle without one), the ``model_version`` serving stamps on the cell's
        legs, and the cell's ``league`` and ``market``. ``error`` is the reconstruction error.

    Raises:
        CellExcludedError: no pickle, an unreplayed family, a test set without the model-only
            columns, a structural strategy, or a failed reconstruction.
    """
    league, slug = path.stem.split("_", 1)
    market = slug.replace("-", " ")
    pickle_path = models_dir / model_pickle_path(league, market).name
    try:
        with pickle_path.open("rb") as infile:
            filedict = pickle.load(infile)  # noqa: S301 - a model file this box wrote
    except FileNotFoundError:
        raise CellExcludedError("no model pickle") from None
    knobs = {key: filedict[key] for key in _KNOBS}
    # The stamp serving writes on the cell's legs; a pre-stamp pickle gets its legacy hash.
    knobs["model_version"] = resolve_model_version(str(pickle_path), filedict)
    knobs |= {
        "book_pull": filedict.get("book_pull"),
        "refit_through": filedict.get("refit_through"),
        "league": league,
        "market": market,
    }
    dist = knobs["distribution"]
    if dist not in _FAMILY_COLUMNS:
        raise CellExcludedError(f"{dist} is not replayed")
    needed = [*_TEST_COLUMNS, *_FAMILY_COLUMNS[dist]]
    if dist == "SkewNormal" and knobs["hist_gate"] > GATE_PUBLISH_THRESHOLD:
        needed.append("Gate")
    if missing := sorted(set(needed) - set(pd.read_csv(path, nrows=0).columns)):
        raise CellExcludedError(f"not reconstructable, re-dump (no {', '.join(missing)})")
    rows = pd.read_csv(path, usecols=needed)
    if set(rows["StructuralStrategy"].dropna()) - {BASE_STRUCTURAL_STRATEGY}:
        raise CellExcludedError("structural strategy, skipped")
    # On a dump served_over prices again, the check below says nothing until the cell retrains.
    rows["P"] = served_over(rows, path, models_dir)
    error = reconstruction_error(rows, knobs)
    if not error <= RECONSTRUCTION_TOL:
        raise CellExcludedError(f"reconstruction max |dP| {error:.1e} > {RECONSTRUCTION_TOL:.0e}")
    return rows, knobs, error


def price_cell(
    path: Path,
    con: duckdb.DuckDBPyConnection,
    start: str,
    models_dir: Path = SERVED_MODELS_DIR,
) -> tuple[pd.DataFrame, dict, dict, pd.DataFrame]:
    """One cell's test rows priced at every ladder rung they had, under both conventions.

    Returns the rung rows (the test row's columns, then the rung's platform, line, stored
    price, last poll, sportsbook coverage and consensus, each convention's over-price and
    the served mean and SD), the pickle knobs, the cell's window test-row count and
    reconstruction error, and its information-test rows. The cell's pickle is read from
    ``models_dir`` (``load_cell``); a refit pickle's in-sample rows leave the window first
    (``out_of_sample``).

    Raises:
        CellExcludedError: ``load_cell``'s reasons, every window row in sample, or no rung.
    """
    rows, knobs, error = load_cell(path, models_dir)
    league, market = knobs["league"], knobs["market"]
    rows = out_of_sample(rows[rows["Date"] >= start], knobs["refit_through"], path.stem)
    rows = rows.reset_index(drop=True)
    keys = pd.DataFrame(
        {
            "rid": rows.index,
            "game_date": pd.to_datetime(rows["Date"]).dt.date,
            "player": rows["Player"],
        }
    )
    found = ladder_rungs(con, league, market, keys)
    if found.empty:
        raise CellExcludedError("no ladder rung in the scored window")
    test_rows = rows.iloc[found["rid"]].rename(columns={"Line": "Test Line", "Result": "Actual"})
    priced = pd.concat(
        [
            test_rows.reset_index(drop=True),
            found.rename(columns={"platform": "Platform", "line": "Line"}),
        ],
        axis=1,
    )
    priced["p_serving"], priced["Projection"], priced["served_sd"] = serve_live(priced, knobs)
    priced["p_training"] = serve(
        priced,
        knobs,
        _training_weight(priced, knobs),
        priced["Book_EV"].to_numpy(float),
        ref_line=_reference_line(priced),
    )[0]
    priced["Market Projection"] = priced["Book_EV"].where(priced["QuoteAuthenticity"].eq(AUTHENTIC))
    diag = {"cell": path.stem, "League": league, "test_rows": len(rows), "recon_err": error}
    info = information_rows(con, league, market, rows, found)
    return (
        priced.assign(cell=path.stem, League=league, Market=market),
        knobs,
        diag,
        info.assign(cell=path.stem, League=league),
    )


def price_dumps(
    paths: list[Path], con: duckdb.DuckDBPyConnection, start: str, models_dir: Path
) -> tuple[pd.DataFrame, dict[str, dict], list[dict], list[pd.DataFrame], dict[str, str]]:
    """Every dump's rows priced at the ladder rungs they had (``price_cell``), from ``start`` on.

    Returns the scored cells' rungs (empty when none scored), each cell's pickle knobs,
    diagnostics row and information rows, and the reason each other cell sat out.
    """
    priced, knobs, cells, information, excluded = [], {}, [], [], {}
    for path in tqdm(paths, desc="pricing cells"):
        try:
            cell_rungs, knobs[path.stem], diag, info = price_cell(path, con, start, models_dir)
        except CellExcludedError as exc:
            excluded[path.stem] = str(exc)
            continue
        priced.append(cell_rungs)
        cells.append(diag)
        information.append(info)
    rungs = pd.concat(priced, ignore_index=True) if priced else pd.DataFrame()
    return rungs, knobs, cells, information, excluded
