"""Configuration loading for the helpers package.

Every JSON file under ``src/sportstradamus/data/config/`` is loaded eagerly at import
time. The resulting dicts are surfaced as module-level constants so callers
can ``from sportstradamus.helpers import stat_cv`` etc. without paying a
load cost per call site.

Per-cell training metadata is split across two files:

* ``stat_meta.json`` — **committed.** Per-cell
  ``{dist, shipped, target_normalization, posthoc, book_leg, mean_anchor, book_pull, refit}``:
  the semi-stable ML config humans curate (distribution family, release state,
  target-normalization slug, post-hoc corrector slug, book-leg pricing per :func:`book_leg`,
  served-mean source per :func:`mean_anchor`, pull toward the sportsbook per :func:`book_pull`,
  the rows the served booster fits per :func:`refit`).
* ``stat_calibration.json`` — **gitignored.** Per-cell ``{cv, std, zi}``:
  the calibration values that meditate recomputes every run.

Legacy module-level constants (``stat_dist`` / ``stat_cv`` / ``stat_std`` /
``stat_zi``) are derived from the union of both files so existing imports
keep working unchanged.

The eager load is deliberate: a missing config file should raise at startup
rather than silently produce wrong answers deep inside a training run.
``stat_calibration.json`` is the one exception: it may be missing on a
fresh clone before the first meditate run, in which case calibration
fields default to safe values (cv=1.0, std=None, zi missing) that the
legacy ``.get(..., default)`` call sites already tolerate.

``odds_api_budget.json`` is loaded by ``helpers/odds_budget.py``, not here.

``model_changes.json`` (**committed**) is the register of model changes the EV fit lets earn
their own weight: a list of ``{league, date, note}``, ``date`` the first game date the
changed models scored (``live_fit.fit``; docs/handoffs/profit-engine.md 5.1).
"""

import importlib.resources as pkg_resources
import json
from zoneinfo import ZoneInfo

import numpy as np

from sportstradamus import creds, data
from sportstradamus.helpers.distributions import (
    DP_PHI_CEILING,
    DP_PHI_FLOOR,
    skewnormal_params_from_moments,
)

# The owner's clock (the crontab runs on Central time): a slate's day, the odds budget's day
# and the paper budget's day all turn over at this zone's midnight.
OWNER_ZONE = ZoneInfo("America/Chicago")

# The NFL regular season's week count. Weeks past it are playoff rounds, and the Fantasy
# Points collector stores those as folder weeks 19..22 so its per-week folders stay flat.
NFL_REGULAR_SEASON_WEEKS = 18

_config_dir = pkg_resources.files(data) / "config"


def read_keys() -> dict[str, str]:
    """Every entry of the gitignored ``creds/keys.json``."""
    with (pkg_resources.files(creds) / "keys.json").open() as infile:
        return json.load(infile)


with (_config_dir / "abbreviations.json").open() as infile:
    abbreviations = json.load(infile)

with (_config_dir / "combo_props.json").open() as infile:
    combo_props = json.load(infile)

with (_config_dir / "stat_meta.json").open() as infile:
    _stat_meta_committed: dict[str, dict[str, dict]] = json.load(infile)

# stat_calibration.json is gitignored — a fresh clone may not have it. In
# that case start from an empty calibration map; meditate will bootstrap
# values on its first run, matching the legacy stat_cv/stat_std behavior
# (those files were already gitignored).
_cal_path = _config_dir / "stat_calibration.json"
if _cal_path.is_file():
    with _cal_path.open() as infile:
        _stat_cal: dict[str, dict[str, dict]] = json.load(infile)
else:
    _stat_cal = {}

# A cell's book leg: the decoded composite quote (the default) or the sportsbooks' raw ladder
# rungs at the offered line (model.book_quotes.apply_rung_book_leg); read by book_leg().
QUOTE_BOOK_LEG = "quote"
RUNG_BOOK_LEG = "rung"
BOOK_LEG_VALUES = frozenset({QUOTE_BOOK_LEG, RUNG_BOOK_LEG})

# A cell's served-mean source: its distributional model (the default) or the plain squared-error
# model training fits beside it (training/plain_baseline.py); read by mean_anchor().
NO_MEAN_ANCHOR = "none"
PLAIN_MEAN_ANCHOR = "plain"
MEAN_ANCHOR_VALUES = frozenset({NO_MEAN_ANCHOR, PLAIN_MEAN_ANCHOR})

# Which rows a cell's served booster(s) fit: the oldest 70 % (the default, the fit every layer and
# gate describes) or every matrix row once the run is done (training/refit.py); read by refit().
NO_REFIT = "none"
ALL_ROWS_REFIT = "all"
REFIT_VALUES = frozenset({NO_REFIT, ALL_ROWS_REFIT})

# Public union of committed meta + runtime calibration. Each cell carries
# every field; callers that want a typed view can read the field directly.
stat_meta: dict[str, dict[str, dict]] = {}
for _league, _markets in _stat_meta_committed.items():
    stat_meta[_league] = {}
    for _market, _meta_cell in _markets.items():
        _cal_cell = _stat_cal.get(_league, {}).get(_market, {})
        stat_meta[_league][_market] = {
            "dist": _meta_cell["dist"],
            "shipped": _meta_cell["shipped"],
            "target_normalization": _meta_cell["target_normalization"],
            "posthoc": _meta_cell.get("posthoc", "none"),
            "book_leg": _meta_cell.get("book_leg", QUOTE_BOOK_LEG),
            "mean_anchor": _meta_cell.get("mean_anchor", NO_MEAN_ANCHOR),
            "book_pull": _meta_cell.get("book_pull"),
            "refit": _meta_cell.get("refit", NO_REFIT),
            "cv": _cal_cell.get("cv", 1.0),
            "std": _cal_cell.get("std"),
            "zi": _cal_cell.get("zi"),
            "book_shape": _cal_cell.get("book_shape"),
        }

# Derived per-field views of the merged stat_meta map, kept so existing
# ``from sportstradamus.helpers import stat_*`` import sites work unchanged.
stat_dist: dict[str, dict[str, str]] = {
    league: {market: cell["dist"] for market, cell in markets.items()}
    for league, markets in stat_meta.items()
}
stat_cv: dict[str, dict[str, float]] = {
    league: {market: cell["cv"] for market, cell in markets.items()}
    for league, markets in stat_meta.items()
}
stat_std: dict[str, dict[str, float | None]] = {
    league: {market: cell["std"] for market, cell in markets.items()}
    for league, markets in stat_meta.items()
}
stat_zi: dict[str, dict[str, float]] = {
    league: {market: cell["zi"] for market, cell in markets.items() if cell.get("zi") is not None}
    for league, markets in stat_meta.items()
}


def book_gate(league: str, market: str, dist: str) -> float | None:
    """Zero-inflation gate for the book-EV round trip, or ``None`` when ungated.

    The single source of truth shared by the archive / moneylines *encode*
    (``get_ev``) and the book-fallback *decode* (``get_odds`` via
    ``_book_cell_params``) so the gate is applied symmetrically. SkewNormal is
    continuous and treated as ungated; only ``ZINB``/``ZAGamma`` carry the
    historical zero rate from :data:`stat_zi`.
    """
    if dist not in ("ZINB", "ZAGamma"):
        return None
    return stat_zi.get(league, {}).get(market, 0) or None


def book_leg(league: str, market: str) -> str:
    """How a cell prices its book leg: ``"quote"`` (the decoded composite EV) or ``"rung"``.

    ``"rung"`` reads the sportsbooks' raw ladder rungs at the offered line
    (:func:`sportstradamus.model.book_quotes.apply_rung_book_leg`); a cell without the
    knob is ``"quote"``. Flipped per cell in ``stat_meta.json`` after X3's acceptance read.
    """
    return stat_meta.get(league, {}).get(market, {}).get("book_leg", QUOTE_BOOK_LEG)


def mean_anchor(league: str, market: str) -> str:
    """Where a cell's served mean comes from: ``"none"`` (its distributional model) or ``"plain"``.

    ``"plain"`` makes ``meditate`` store the plain squared-error booster
    (``training/plain_baseline.py``) in the cell's pickle, and every decode of that pickle
    re-centres on it (:func:`sportstradamus.training.baselines.decode_model_params`); a cell
    without the knob is ``"none"``. Serving reads the pickle, never this knob.
    """
    return stat_meta.get(league, {}).get(market, {}).get("mean_anchor", NO_MEAN_ANCHOR)


def book_pull(league: str, market: str) -> float | None:
    """The share of the way a cell's served over-probability moves to the sportsbook's, or ``None``.

    On rows with an authentic sportsbook quote, serving prices
    :func:`~sportstradamus.helpers.distributions.apply_book_pull` at this share; a cell without
    the knob is not pulled. ``meditate`` copies the knob into the cell's pickle and serving reads
    the pickle, never this knob.
    """
    return stat_meta.get(league, {}).get(market, {}).get("book_pull")


def refit(league: str, market: str) -> str:
    """Which rows a cell's served booster(s) fit: ``"none"`` (the oldest 70 %) or ``"all"``.

    ``"all"`` makes ``meditate`` refit the served booster(s) on every matrix row at the selected
    hyperparameters and round count, carrying every calibration layer of the 70 % sibling, whose
    gates the cell keeps (:mod:`sportstradamus.training.refit`); a cell without the knob is
    ``"none"``. Serving reads the pickle, never this knob.
    """
    return stat_meta.get(league, {}).get(market, {}).get("refit", NO_REFIT)


def book_skewnormal_shape(
    league: str, market: str, mean: float | np.ndarray, cv: float | None = None
) -> tuple[np.ndarray, float]:
    """The book's SkewNormal ``(sigma, skew_alpha)`` at conditional mean ``mean`` for a cell.

    Evaluates the per-cell shape curves fitted by
    :func:`sportstradamus.training.calibration.fit_book_shape` — ``var = a·μ^b`` and
    ``γ = skew_c + skew_d·μ`` — and moment-matches them via
    :func:`~sportstradamus.helpers.distributions.skewnormal_params_from_moments`, which
    clamps γ to the SkewNormal-admissible band.

    Cells with no fitted ``book_shape`` fall back to the symmetric constant-CV shape
    ``(μ·cv, 0.0)`` — bit-identical to the legacy book read.

    Args:
        league: League key (e.g. ``"NBA"``).
        market: Market key (e.g. ``"points"``).
        mean: Conditional book mean; scalar or array.
        cv: CV to use for the unfitted fallback. ``None`` reads the cell's configured CV.
            Pass the caller-held CV to decouple the fallback from config drift.

    Returns:
        ``(sigma, skew_alpha)`` tuple; sigma has the same shape as ``mean``.
    """
    cell = stat_meta.get(league, {}).get(market, {})
    mu = np.asarray(mean, dtype=float)
    coeffs = cell.get("book_shape")
    if coeffs is None:
        return mu * (cv if cv is not None else cell.get("cv", 1.0)), 0.0
    var = coeffs["a"] * mu ** coeffs["b"]
    return skewnormal_params_from_moments(var, coeffs["skew_c"] + coeffs["skew_d"] * mu)


def book_count_dispersion(
    league: str, market: str, mean: float | np.ndarray, cv: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The book's fitted count dispersion at conditional ``mean``, as ``(phi, r)``.

    The count analogue of :func:`book_skewnormal_shape`: evaluates the same fitted
    ``var = a·μ^b`` at the row's own mean and converts it to the family's native
    parameter — ``phi = μ/var`` for Double Poisson, ``r = μ²/(var − μ)`` for
    NegBin/ZINB — in place of the ``var = μ(1 + cv·μ)`` both families otherwise assert
    from the cell's *marginal* cv. Measured across 30 count cells, that assertion
    overstates the book's conditional variance by 1.41× at the median and ~3.5× on the
    high-mean NBA cells, and every mean inverted out of it inherits the error. A single
    market never notices — ``get_odds`` re-derives the same probability under the same
    convention — but a component sum adds the means, so they have to be right rather than
    merely self-consistent. Exactly one element is non-``None``, keyed off the cell's
    family; a cell with no fit returns ``(None, None)`` and prices off ``cv``.

    Scored against outcomes on NBA, the correction is worth most of the cells' entire
    mean error: ``REB`` recovers a mean 19.4% high under the convention and **0.0%** high
    under the fit (n=5025), ``PA`` 17.1% → 2.4% (n=4290).

    Takes the **smaller** of the fitted and conventional variances. Every contaminant in
    the fit's estimator — within-bin spread of true means, the book's own mean bias —
    inflates measured variance, so a fit asking for *more* dispersion than the convention
    is the reading least likely to be real; taking those at face value overshot MLB
    ``rbi`` and ``total bases`` badly, and it is why the raw fit lost on 5 of 7 NegBin
    cells before this guard existed. The two curves cross at most once, so the choice is
    continuous in ``mean``. A fit at or below Poisson variance has no NegBin
    representation at all (``r`` would be infinite), so those rows keep the convention.
    """
    coeffs = stat_meta.get(league, {}).get(market, {}).get("book_shape")
    dist = stat_dist.get(league, {}).get(market)
    if coeffs is None or dist not in ("DPO", "NegBin", "ZINB"):
        return None, None
    mu = np.asarray(mean, dtype=float)
    variance = np.minimum(coeffs["a"] * mu ** coeffs["b"], mu * (1.0 + cv * mu))
    if dist == "DPO":
        return np.clip(mu / variance, DP_PHI_FLOOR, DP_PHI_CEILING), None
    return None, np.where(variance > mu, mu**2 / (variance - mu), 1.0 / cv)


with (_config_dir / "stat_map.json").open() as infile:
    stat_map = json.load(infile)

with (_config_dir / "book_weights.json").open() as infile:
    book_weights = json.load(infile)

with (_config_dir / "goalies.json").open() as infile:
    nhl_goalies = json.load(infile)

with (_config_dir / "feature_filter.json").open() as infile:
    feature_filter = json.load(infile)

with (_config_dir / "banned_combos.json").open() as infile:
    banned = json.load(infile)

with (_config_dir / "model_changes.json").open() as infile:
    model_changes: list[dict[str, str]] = json.load(infile)


# What a pair direction nobody has quoted (null in the table) prices at: untaxed, as the app
# quoted every such direction it was later read on (docs/PARLAY_AUDIT.md §1.3).
UNKNOWN_DIRECTION_MODIFIER = 1.0


def apply_modifier_overrides(base: dict, overrides: dict) -> None:
    """Overlay dashboard-captured pair modifiers onto the committed baseline.

    The dashboard's modifier reconciler writes
    ``data/runtime/modifier_overrides.json`` (path constant:
    ``helpers.io.MODIFIER_OVERRIDES_PATH``) instead of ``banned_combos.json``,
    so scoring picks corrections up on the next load without dirtying the
    committed file; ``helpers.parlay_modifiers.fold_overlay`` folds entries
    into the committed configs (nightly reflect, post-pull, dev sync). A
    direction the overlay holds as null was not quoted and keeps the
    baseline's value.
    """
    for platform_name, leagues in overrides.items():
        for league_name, relations in leagues.items():
            slot = base.setdefault(platform_name, {}).setdefault(
                league_name, {"team": {}, "opponent": {}}
            )
            for relation, pairs in relations.items():
                table = slot.setdefault(relation, {})
                for key, pair in pairs.items():
                    kept = table.get(key, [None, None])
                    table[key] = [
                        old if new is None else new for old, new in zip(kept, pair, strict=True)
                    ]


_overrides_path = _config_dir.parent / "runtime" / "modifier_overrides.json"
if _overrides_path.is_file():
    with _overrides_path.open() as infile:
        apply_modifier_overrides(banned, json.load(infile).get("modifiers", {}))

# Banned combos ship with player-name keys joined by " & "; rewrite as
# frozensets so parlay-leg comparisons are order-independent.
for platform in banned:
    for league in banned[platform]:
        for relation in ("team", "opponent"):
            banned[platform][league][relation] = {
                frozenset(k.split(" & ")): [
                    UNKNOWN_DIRECTION_MODIFIER if m is None else m for m in v
                ]
                for k, v in banned[platform][league][relation].items()
            }

with (_config_dir / "name_map.json").open() as infile:
    name_map = json.load(infile)

# Underdog contest-variant payouts feed parlay scoring + display reconciliation
# in :mod:`sportstradamus.prediction.correlation`. Keys are bet sizes encoded
# as strings; rewrite to int keys so callers can index by ``bet_size``
# directly.
with (_config_dir / "underdog_payouts.json").open() as infile:
    _raw_underdog = json.load(infile)

underdog_payouts: dict[str, dict[int, float | list[float]]] = {}
for _variant, _table in _raw_underdog.items():
    if _variant.startswith("_"):
        continue
    underdog_payouts[_variant] = {int(k): v for k, v in _table.items()}

# Sleeper contest-variant payouts -- same shape convention as underdog_payouts
# above (string size keys rewritten to int). See sleeper_payouts.json's own
# "_comment" for what each key ("power", "flex", "flex_k") means.
with (_config_dir / "sleeper_payouts.json").open() as infile:
    _raw_sleeper = json.load(infile)

sleeper_payouts: dict[str, dict[int, float | list[float]]] = {}
for _variant, _table in _raw_sleeper.items():
    if _variant.startswith("_"):
        continue
    sleeper_payouts[_variant] = {int(k): v for k, v in _table.items()}
