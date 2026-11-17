"""
PRISM Risk Gate 2/4: Earnings Blackout Window
File Path: src/prism/risk/earnings.py

Description:
    Reads a historical pre-scheduled earnings calendar and hard-purges every
    ticker that sits inside the earnings blackout window.

    Blackout definition (docx section 1, file 2):
        A +/-48 hour window around the earnings release, implemented as
        +/-2 trading days. Trading days are used rather than raw calendar hours
        because the mask only exists on trading days and because a Friday
        after-close release would otherwise escape a 48-hour calendar window by
        the time Monday's session starts.

    Information discipline (docx section 3):
        An announcement stamped after the 15:45 EST cutoff is not knowable for
        that session and is therefore shifted to the next trading day before the
        blackout window is expanded.

    Input contract (flexible aliases, case-insensitive):
        ticker  : ticker | symbol | Ticker | Symbol
        date    : earnings_date | announcement_datetime | announcement_date |
                  report_date | date | datetime | timestamp | event_date

    Output contract:
        ``earnings_mask`` -> (T x N) bool DataFrame, True = allowed.

Usage:
    from prism.risk.earnings import build_earnings_mask
    earnings_mask = build_earnings_mask(earnings_cal, calendar, tickers)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from prism.risk import (
    all_true_frame,
    coerce_event_frame,
    enforce_mask_contract,
    find_column,
    get_logger,
    information_positions,
    load_gatekeeper_config,
    match_event_tickers,
    parse_cutoff_time,
)

logger = get_logger(__name__)

DEFAULT_BLACKOUT_HOURS: float = 48.0
TRADING_HOURS_PER_DAY: float = 24.0

_TICKER_ALIASES = ("ticker", "symbol", "symbols", "Ticker", "Symbol")
_DATE_ALIASES = (
    "earnings_date",
    "announcement_datetime",
    "announcement_date",
    "announce_datetime",
    "report_date",
    "date",
    "datetime",
    "timestamp",
    "event_date",
)


def _normalise_calendar_frame(earnings_cal: pd.DataFrame) -> pd.DataFrame:
    """Extract and standardise the ``ticker`` / ``timestamp`` columns."""
    ticker_column = find_column(earnings_cal, _TICKER_ALIASES)
    date_column = find_column(earnings_cal, _DATE_ALIASES)

    if ticker_column is None:
        raise ValueError(
            "earnings_cal is missing a ticker column. Accepted names: "
            f"{list(_TICKER_ALIASES)}. Found: {list(earnings_cal.columns)}"
        )
    if date_column is None:
        raise ValueError(
            "earnings_cal is missing an earnings date column. Accepted names: "
            f"{list(_DATE_ALIASES)}. Found: {list(earnings_cal.columns)}"
        )

    normalised = pd.DataFrame(
        {
            # .astype("string") keeps NaN as a missing value; .astype(str) would
            # turn it into the literal ticker "NAN" and fake a format mismatch.
            "ticker": earnings_cal[ticker_column].astype("string").str.strip().str.upper(),
            "timestamp": earnings_cal[date_column],
        }
    )
    return normalised


def build_earnings_mask(
    earnings_cal: Optional[pd.DataFrame],
    calendar: pd.DatetimeIndex,
    tickers: pd.Index,
    blackout_hours: Optional[float] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build the earnings blackout mask.

    Args:
        earnings_cal: Historical earnings calendar with at least a ticker and an
            earnings date/timestamp column. ``None`` or an empty frame yields an
            all-True mask.
        calendar: Trading-day DatetimeIndex (taken from the price matrix).
        tickers: Ticker columns, identical and in the same order as the price matrix.
        blackout_hours: Half-width of the blackout window in hours. Defaults to
            ``gatekeepers.earnings_blackout_hours`` (48 hours -> +/-2 trading days).
        config_path: Optional override for the strategy config location.

    Returns:
        earnings_mask: (T x N) bool DataFrame, True = allowed.
    """
    calendar = pd.DatetimeIndex(calendar)
    tickers = pd.Index(tickers)

    if earnings_cal is None:
        logger.info("[earnings] no earnings calendar supplied; gate is open (all True).")
        return all_true_frame(calendar, tickers)

    earnings_cal = coerce_event_frame(earnings_cal, "earnings_cal")
    if earnings_cal is None or earnings_cal.empty:
        logger.info("[earnings] earnings calendar is empty; gate is open (all True).")
        return all_true_frame(calendar, tickers)

    settings = load_gatekeeper_config(config_path)
    if blackout_hours is None:
        blackout_hours = float(settings.get("earnings_blackout_hours", DEFAULT_BLACKOUT_HOURS))
    blackout_hours = abs(float(blackout_hours))
    cutoff = parse_cutoff_time(settings.get("cutoff_time_est", "15:45"))

    # 48 hours -> 2 trading days.
    half_width_days = max(1, int(round(blackout_hours / TRADING_HOURS_PER_DAY)))

    events = _normalise_calendar_frame(earnings_cal)
    events = events.dropna(subset=["timestamp"])
    events, unmatched = match_event_tickers(events, tickers)

    blocked = pd.DataFrame(False, index=calendar, columns=tickers, dtype=bool)
    if events.empty:
        if unmatched:
            logger.warning(
                "[earnings] %d event(s) reference tickers absent from the price matrix "
                "(e.g. 'BRK-B' vs 'BRK.B'); gate is open. Check the ticker format.",
                unmatched,
            )
        else:
            logger.info("[earnings] earnings calendar has no usable rows; gate is open.")
        return enforce_mask_contract(~blocked, calendar, tickers, name="earnings_mask")

    positions = information_positions(calendar, events["timestamp"], cutoff)
    session_count = len(calendar)

    for ticker, position in zip(events["ticker"].to_numpy(), positions):
        if position < 0:
            continue
        start = max(0, int(position) - half_width_days)
        stop = min(session_count - 1, int(position) + half_width_days)
        blocked.loc[calendar[start] : calendar[stop], ticker] = True

    earnings_mask = enforce_mask_contract(~blocked, calendar, tickers, name="earnings_mask")

    purged_tickers = int((blocked.any(axis=0)).to_numpy().sum())
    logger.info(
        "[earnings] %d earnings events across %d tickers; +/-%d trading days; %d tickers purged.",
        len(events),
        int(events["ticker"].nunique()),
        half_width_days,
        purged_tickers,
    )
    return earnings_mask


__all__ = ["DEFAULT_BLACKOUT_HOURS", "build_earnings_mask"]