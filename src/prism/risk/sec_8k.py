"""
PRISM Risk Gate 3/4: SEC Form 8-K Material Event Parser
File Path: src/prism/risk/sec_8k.py

Description:
    Parses SEC EDGAR Form 8-K filings and hard-purges tickers whose filings
    disclose an irreversible fundamental or legal event:
        Item 1.03 - Bankruptcy or Receivership
        Item 2.04 - Acceleration of Direct Financial Obligation
        Item 4.02 - Non-Reliance on Previously Issued Financial Statements

    Enhancement:
        Applies a multi-session blackout cooldown window (cooldown_days, default 20
        trading days) following the filing date to prevent mean-reversion algorithms
        from buying bankrupt assets on subsequent sessions.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Set, Union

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

# Strict docx scope.
DOCX_BAN_ITEMS: frozenset = frozenset({"1.03", "2.04", "4.02"})

_ITEM_PATTERN = re.compile(r"\b(\d{1,2}\.\d{2})\b")

_TICKER_ALIASES = ("ticker", "symbol", "symbols", "Ticker", "Symbol")
_DATETIME_ALIASES = (
    "filing_datetime",
    "filed_at",
    "accepted_datetime",
    "acceptance_datetime",
    "filing_date",
    "date_filed",
    "datetime",
    "timestamp",
    "date",
)
_ITEM_ALIASES = (
    "items",
    "item_codes",
    "8k_items",
    "section_items",
    "form_items",
    "item",
)


def parse_item_codes(value: object) -> Set[str]:
    """Extract every 8-K item code ("1.03") from an arbitrary cell value."""
    if value is None:
        return set()

    if isinstance(value, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
        codes: Set[str] = set()
        for element in value:
            codes |= parse_item_codes(element)
        return codes

    try:
        if pd.isna(value):
            return set()
    except (TypeError, ValueError):
        pass

    return set(_ITEM_PATTERN.findall(str(value)))


def _normalise_event_frame(sec_events: pd.DataFrame) -> pd.DataFrame:
    """Extract and standardise ticker / timestamp / item_codes."""
    ticker_column = find_column(sec_events, _TICKER_ALIASES)
    datetime_column = find_column(sec_events, _DATETIME_ALIASES)
    item_column = find_column(sec_events, _ITEM_ALIASES)

    if ticker_column is None:
        raise ValueError(
            "sec_events is missing a ticker column. Accepted names: "
            f"{list(_TICKER_ALIASES)}. Found: {list(sec_events.columns)}"
        )
    if datetime_column is None:
        raise ValueError(
            "sec_events is missing a filing datetime column. Accepted names: "
            f"{list(_DATETIME_ALIASES)}. Found: {list(sec_events.columns)}"
        )
    if item_column is None:
        raise ValueError(
            "sec_events is missing an 8-K item column. Accepted names: "
            f"{list(_ITEM_ALIASES)}. Found: {list(sec_events.columns)}"
        )

    return pd.DataFrame(
        {
            "ticker": sec_events[ticker_column].astype("string").str.strip().str.upper(),
            "timestamp": sec_events[datetime_column],
            "item_codes": sec_events[item_column].map(parse_item_codes),
        }
    )


def build_sec_mask(
    sec_events: Optional[pd.DataFrame],
    calendar: pd.DatetimeIndex,
    tickers: pd.Index,
    ban_items: Optional[Iterable[str]] = None,
    cutoff_time: Optional[str] = None,
    cooldown_days: Optional[int] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build the SEC 8-K hard-purge mask with defensive cooldown protection."""
    calendar = pd.DatetimeIndex(calendar)
    tickers = pd.Index(tickers)

    if sec_events is None:
        logger.info("[sec_8k] no 8-K events supplied; gate is open (all True).")
        return all_true_frame(calendar, tickers)

    sec_events = coerce_event_frame(sec_events, "sec_events")
    if sec_events is None or sec_events.empty:
        logger.info("[sec_8k] 8-K event table is empty; gate is open (all True).")
        return all_true_frame(calendar, tickers)

    settings = load_gatekeeper_config(config_path)
    cutoff = parse_cutoff_time(
        cutoff_time if cutoff_time is not None else settings.get("cutoff_time_est", "15:45")
    )
    ban = frozenset(str(code).strip() for code in (ban_items if ban_items is not None else DOCX_BAN_ITEMS))

    # 冷卻天數：若配置檔或傳參未特別指定，預設為 20 個交易日
    if cooldown_days is None:
        cooldown_days = int(settings.get("sec_cooldown_days", 20))
    cooldown_days = max(1, cooldown_days)

    events = _normalise_event_frame(sec_events)
    events = events.dropna(subset=["timestamp"])
    events, unmatched = match_event_tickers(events, tickers)

    blocked = pd.DataFrame(False, index=calendar, columns=tickers, dtype=bool)
    if events.empty:
        if unmatched:
            logger.warning(
                "[sec_8k] %d filing(s) reference tickers absent from the price matrix; gate is open.",
                unmatched,
            )
        else:
            logger.info("[sec_8k] 8-K table has no usable rows; gate is open.")
        return enforce_mask_contract(~blocked, calendar, tickers, name="sec_mask")

    hits = events[events["item_codes"].map(lambda codes: bool(codes & ban))].copy()
    deferred = 0
    session_count = len(calendar)

    if not hits.empty:
        positions = information_positions(calendar, hits["timestamp"], cutoff)
        for ticker, position in zip(hits["ticker"].to_numpy(), positions):
            if position < 0 or position >= session_count:
                deferred += 1
                continue
            start = int(position)
            stop = min(session_count - 1, start + cooldown_days - 1)
            blocked.loc[calendar[start] : calendar[stop], ticker] = True

    sec_mask = enforce_mask_contract(~blocked, calendar, tickers, name="sec_mask")

    logger.info(
        "[sec_8k] scanned %d filings, %d disclosed banned items %s; cooldown=%d days; %d stock-days purged.",
        len(events),
        len(hits),
        sorted(ban),
        cooldown_days,
        int((~sec_mask).to_numpy().sum()),
    )
    if deferred:
        logger.warning("[sec_8k] %d qualifying filings fell outside the trading calendar.", deferred)
    return sec_mask


__all__ = ["DOCX_BAN_ITEMS", "build_sec_mask", "parse_item_codes"]