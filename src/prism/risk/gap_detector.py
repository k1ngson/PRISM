"""
PRISM Risk Gate 1/4: Close-to-Close Gap Hard Purge
File Path: src/prism/risk/gap_detector.py

Description:
    Computes the daily Close-to-Close return of every stock and hard-purges any
    ticker whose single-day move exceeds the configured threshold (default
    +/-3.5%, config key ``gatekeepers.gap_filter_threshold``).

    Economic rationale (PRISM.pdf section 2.3):
        A one-day price jump of this magnitude on an S&P 100 large cap is far
        outside the typical liquidity-imbalance range and is therefore treated
        as a possible fundamental information shock rather than a temporary
        order-flow imbalance. The mean-reversion premise is invalid for such
        names, so they are removed from both the long and the short candidate
        pools for that session.

    Output contract:
        ``gap_mask`` -> (T x N) bool DataFrame, True = allowed, False = purged.

Usage:
    from prism.risk.gap_detector import build_gap_mask
    gap_mask = build_gap_mask(prices_close)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from prism.risk import (
    enforce_mask_contract,
    get_logger,
    load_gatekeeper_config,
    validate_price_matrix,
)

logger = get_logger(__name__)

DEFAULT_GAP_THRESHOLD: float = 0.035


def compute_close_to_close_returns(prices_close: pd.DataFrame) -> pd.DataFrame:
    """Compute daily Close-to-Close simple returns.

    NaN prices (suspensions, missing data, pre-listing periods) propagate as NaN
    returns and are handled as "no gap detected" by :func:`build_gap_mask`.

    Args:
        prices_close: (T x N) adjusted close price matrix.

    Returns:
        (T x N) float64 return matrix; the first row is always NaN.
    """
    return prices_close / prices_close.shift(1) - 1.0


def build_gap_mask(
    prices_close: pd.DataFrame,
    threshold: Optional[float] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build the +/-3.5% close-to-close gap hard-purge mask.

    A ticker is blocked on day ``t`` when ``|R_{i,t}| > threshold``. The
    comparison is strict, so a move of exactly the threshold is allowed; a
    1e-12 tolerance absorbs binary floating-point noise so the rule behaves
    identically for exactly +threshold and exactly -threshold moves.
    Missing returns are allowed: absence of a price observation is handled
    upstream by the point-in-time universe mask, not by this gate.

    Args:
        prices_close: (T x N) adjusted close price matrix. Its index defines the
            trading calendar and its columns define the output column order.
        threshold: Absolute daily return threshold. Defaults to
            ``gatekeepers.gap_filter_threshold`` from strategy_config.yaml.
        config_path: Optional override for the strategy config location.

    Returns:
        gap_mask: (T x N) bool DataFrame matching ``prices_close`` exactly.
    """
    validate_price_matrix(prices_close)

    if threshold is None:
        settings = load_gatekeeper_config(config_path)
        threshold = float(settings.get("gap_filter_threshold", DEFAULT_GAP_THRESHOLD))
    threshold = abs(float(threshold))

    returns = compute_close_to_close_returns(prices_close)

    # NaN comparisons evaluate to False, therefore a missing return is never
    # treated as a gap and defaults to "allowed" (docx section 3, pitfall 2).
    #
    # The epsilon keeps the strict-inequality rule symmetric. In IEEE-754 a
    # move of exactly +3.5% and one of exactly -3.5% land on opposite sides of
    # the threshold (103.5/100 - 1 == 0.03499999999999992, while
    # 96.5/100 - 1 == -0.03500000000000003). Without the epsilon an exactly
    # -3.5% move would be purged while an exactly +3.5% move would be allowed.
    blocked = returns.abs() > threshold + 1e-12
    gap_mask = enforce_mask_contract(
        ~blocked,
        prices_close.index,
        prices_close.columns,
        name="gap_mask",
    )

    total = int(gap_mask.size)
    blocked_cells = int((~gap_mask).to_numpy().sum())
    logger.info(
        "[gap_detector] threshold=%.2f%%, purged %d / %d stock-days (%.2f%%).",
        threshold * 100.0,
        blocked_cells,
        total,
        100.0 * blocked_cells / total if total else 0.0,
    )
    return gap_mask


__all__ = ["DEFAULT_GAP_THRESHOLD", "build_gap_mask", "compute_close_to_close_returns"]
