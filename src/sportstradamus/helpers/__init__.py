"""Cross-cutting utilities shared across the scraping, training, and prediction pipelines.

Split into submodules by concern:

* :mod:`sportstradamus.helpers.config` — loads every JSON in ``data/`` and
  ``creds/`` at import time and exposes the resulting dicts as module-level
  constants. Changing a JSON shape means touching this file.
* :mod:`sportstradamus.helpers.text` — name normalization and the MLB
  schedule readers (``remove_accents``, ``ABBR_MAP``, ``get_mlb_pitchers``).
* :mod:`sportstradamus.helpers.distributions` — the distributional math
  that the model/bookmaker fusion runs on: ``get_ev``, ``get_odds``,
  ``fused_loc``, ``set_model_start_values``, ``decode_predictive_mean``,
  ``apply_temperature``, plus the smaller ``no_vig_odds`` helper.
* :mod:`sportstradamus.helpers.scraping` — the ``Scrape`` HTTP client with
  ScrapeOps-managed header rotation.
* :mod:`sportstradamus.helpers.archive` — the ``Archive`` singleton that
  persists odds/EV data to a DuckDB archive, plus the ``clean_archive``
  housekeeping helper.
* :mod:`sportstradamus.helpers.market_display` — ``market_display_name``, the
  render-only market-slug-to-prose lookup.

The package re-exports the shared public names listed in ``__all__``;
``from sportstradamus.helpers import <name>`` is the canonical import path for
them.
"""

import requests

from sportstradamus.helpers.archive import (
    Archive,
    LazyArchive,
    archive_market,
    cell_market,
    clean_archive,
)
from sportstradamus.helpers.config import (
    abbreviations,
    banned,
    book_gate,
    book_leg,
    book_skewnormal_shape,
    book_weights,
    combo_props,
    feature_filter,
    model_changes,
    name_map,
    nhl_goalies,
    odds_api,
    sleeper_payouts,
    stat_cv,
    stat_dist,
    stat_map,
    stat_meta,
    stat_std,
    stat_zi,
    underdog_payouts,
)
from sportstradamus.helpers.distributions import (
    GATE_PUBLISH_THRESHOLD,
    MAX_FAVORED_PAYOUT,
    NONZERO_DENOM_GATE,
    UNDERDOG_BOOST_BASELINE,
    UNDERDOG_EVEN_PICK_MULTIPLIER,
    DecodedParams,
    anchor_to_reference,
    apply_book_pull,
    apply_cdf_recal,
    apply_temperature,
    decode_predictive_mean,
    dp_crps,
    fit_distro,
    fused_loc,
    gamma_crps,
    get_ev,
    get_odds,
    get_push_prob,
    leg_kind,
    negbin_crps,
    no_vig_odds,
    platform_payout,
    predictive_std,
    set_model_start_values,
    shape_from_moments,
    skewnorm_crps,
    skewnormal_loc_from_mean,
)
from sportstradamus.helpers.logging import JsonFormatter, get_logger
from sportstradamus.helpers.market_display import market_display_name
from sportstradamus.helpers.rng import key_rng
from sportstradamus.helpers.scraping import Scrape
from sportstradamus.helpers.text import (
    ABBR_MAP,
    BOARD_TEAMS,
    get_mlb_pitchers,
    remove_accents,
    team_code,
)

__all__ = [
    "ABBR_MAP",
    "BOARD_TEAMS",
    "GATE_PUBLISH_THRESHOLD",
    "MAX_FAVORED_PAYOUT",
    "NONZERO_DENOM_GATE",
    "UNDERDOG_BOOST_BASELINE",
    "UNDERDOG_EVEN_PICK_MULTIPLIER",
    "Archive",
    "DecodedParams",
    "JsonFormatter",
    "LazyArchive",
    "Scrape",
    "abbreviations",
    "anchor_to_reference",
    "apply_book_pull",
    "apply_cdf_recal",
    "apply_temperature",
    "archive_market",
    "banned",
    "book_gate",
    "book_leg",
    "book_skewnormal_shape",
    "book_weights",
    "cell_market",
    "clean_archive",
    "combo_props",
    "decode_predictive_mean",
    "dp_crps",
    "feature_filter",
    "fit_distro",
    "fused_loc",
    "gamma_crps",
    "get_ev",
    "get_logger",
    "get_mlb_pitchers",
    "get_odds",
    "get_push_prob",
    "key_rng",
    "leg_kind",
    "market_display_name",
    "model_changes",
    "name_map",
    "negbin_crps",
    "nhl_goalies",
    "no_vig_odds",
    "odds_api",
    "platform_payout",
    "predictive_std",
    "remove_accents",
    "requests",
    "set_model_start_values",
    "shape_from_moments",
    "skewnorm_crps",
    "skewnormal_loc_from_mean",
    "sleeper_payouts",
    "stat_cv",
    "stat_dist",
    "stat_map",
    "stat_meta",
    "stat_std",
    "stat_zi",
    "team_code",
    "underdog_payouts",
]
