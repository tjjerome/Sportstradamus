"""Which rows of a split carry book evidence, and whether there is enough to fit a blend weight."""

import numpy as np
import pandas as pd

from sportstradamus.helpers import get_logger
from sportstradamus.helpers.training_quotes import AUTHENTIC, AUTHENTICITY_VALUES
from sportstradamus.training import calibration

logger = get_logger(__name__)


def _split_quote_authenticity_mask(splits: dict, split: str) -> np.ndarray:
    """Return a row-aligned mask for quotes that may contribute book evidence.

    Current matrices carry the explicit provenance contract, where only a sportsbook
    price is book evidence: a ``pickem`` quote is a real line priced at the platform's
    even payout. Legacy matrices fall back to their archived/synthetic compatibility
    columns, and truly provenance-free inputs retain their historical all-priced behavior.
    """
    index = splits[f"B_{split}"].index
    authenticity = splits.get(f"quote_authenticity_{split}")
    if authenticity is not None:
        values = pd.Series(authenticity).reindex(index)
        if values.isna().any() or not values.isin(AUTHENTICITY_VALUES).all():
            raise ValueError(f"{split} quote authenticity is missing, unaligned, or unsupported")
        return values.eq(AUTHENTIC).to_numpy(dtype=bool)

    archived = splits.get(f"archived_{split}")
    synthetic = splits.get(f"odds_synthetic_{split}")
    if archived is None and synthetic is None:
        return np.ones(len(index), dtype=bool)

    archived_values = (
        pd.Series(archived).reindex(index).fillna(False).astype(bool)
        if archived is not None
        else pd.Series(True, index=index)
    )
    synthetic_values = (
        pd.Series(synthetic).reindex(index).fillna(True).astype(bool)
        if synthetic is not None
        else pd.Series(False, index=index)
    )
    return (archived_values & ~synthetic_values).to_numpy(dtype=bool)


def _authentic_book_over(splits: dict, split: str) -> np.ndarray:
    """Per-row book over-probability of ``split``, NaN where the row has no authentic quote.

    Synthetic and EV-inverted quotes carry no market opinion. ``fit_posthoc`` (``book=``) and
    ``apply_book_pull`` both read NaN as "no book".
    """
    book = splits[f"B_{split}"]["Odds"].to_numpy(dtype=float)
    return np.where(_split_quote_authenticity_mask(splits, split), book, np.nan)


def _blend_fit_clusters(splits: dict, mask: np.ndarray) -> np.ndarray:
    """Per-row cluster ids for the blend-weight fit: player identity, with the same
    date fallback for team markets as :func:`_calibration_folds`.
    """
    key = splits["players_validation"]
    if key is None:
        key = splits["dates_validation"]
    # The metadata series keep the Date-sorted split order while B_validation (and the mask
    # built over its index) were index-sorted in _step_predict_splits: align by label.
    return key.reindex(splits["B_validation"].index).to_numpy()[mask]


def _blend_fit_cluster_count(splits: dict, mask: np.ndarray) -> int:
    """Distinct clusters the blend-weight fit would see under ``mask``."""
    return len(np.unique(_blend_fit_clusters(splits, mask))) if mask.any() else 0


def _blend_fit_supported(splits: dict, mask: np.ndarray) -> bool:
    """Whether the authentic validation rows carry enough evidence to fit a blend weight.

    The floor is the one the 1-SE rule's clustered SE already uses; below it the fit is a
    coin flip on a handful of games, and serving treats unquoted rows as model-only anyway,
    so w = 1.0 is the honest value. Clusters, not rows: 30 rows from 2 pitchers is still no
    evidence. Cross-fit folds apply the floor to their own ~80% share of the clusters, so a
    cell just above it can fit ``w`` on the whole frame while its folds — and the dumped test
    rows — serve model-only.
    """
    n_clusters = _blend_fit_cluster_count(splits, mask)
    if n_clusters >= calibration._ONE_SE_MIN_CLUSTERS:
        return True
    if mask.any():
        logger.warning(
            "blend weight not fit: %d authentic validation rows over %d clusters "
            "(floor %d); serving model-only",
            int(mask.sum()),
            n_clusters,
            calibration._ONE_SE_MIN_CLUSTERS,
        )
    return False
