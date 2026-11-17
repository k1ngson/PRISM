"""
PRISM Risk Gate: Unified Entry Point
File Path: src/prism/risk/filter.py

Description:
    Single external entry point of the risk module. Calls the four gatekeepers
    and combines their masks with a logical AND to produce the global daily
    risk mask consumed by the signal / optimisation layers.

        risk_mask = gap_mask & earnings_mask & sec_mask & nlp_mask

    Sparse availability:
        ``earnings_cal``, ``sec_events`` and ``news`` are optional. A gate whose
        input is absent returns all-True, which is exactly the "no event means
        fundamentally clean, therefore allowed" rule from docx section 3.

    Output contract (docx section 2):
        - index   : identical to ``prices_close.index`` (trading days)
        - columns : identical, same order, to ``prices_close.columns``
        - dtype   : bool, True = allowed to trade, False = blocked
        - persisted to ``data/processed/risk_mask.parquet``

    Failure-tolerance rules (docx section 3):
        - An all-False matrix is never returned as ``None``: a WARNING is logged
          and the boolean matrix is still returned.
        - Unresolvable cells (missing ticker, missing date, NaN) default to True.

Usage:
    from prism.risk.filter import build_risk_mask, save_risk_mask

    risk_mask = build_risk_mask(prices_close, earnings_cal, sec_events, news)
    save_risk_mask(risk_mask)

Command line (run from this submission root):
    PYTHONPATH=src python -m prism.risk.filter

    # Explicit event tables once they are available:
    PYTHONPATH=src python -m prism.risk.filter \\
        --earnings data/raw/earnings_calendar.parquet \\
        --sec-events data/raw/sec_8k_events.parquet \\
        --news data/raw/news_sentiment.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd

from prism.risk import (
    DEFAULT_RISK_MASK_PATH,
    all_true_frame,
    coerce_event_frame,
    default_price_matrix,
    enforce_mask_contract,
    get_logger,
    resolve_project_path,
    validate_price_matrix,
)
from prism.risk.earnings import build_earnings_mask
from prism.risk.gap_detector import build_gap_mask
from prism.risk.nlp_sentiment import build_nlp_mask
from prism.risk.sec_8k import build_sec_mask

# Fixed name (not __name__): when executed via ``python -m prism.risk.filter``
# the module name is "__main__", which would bypass the package log handler.
logger = get_logger("prism.risk.filter")

LAYER_NAMES: tuple = ("gap", "earnings", "sec_8k", "nlp")


def _build_layer_masks(
    prices_close: pd.DataFrame,
    earnings_cal: Optional[pd.DataFrame] = None,
    sec_events: Optional[pd.DataFrame] = None,
    news: Optional[pd.DataFrame] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """Build the four individual gatekeeper masks.

    Args:
        prices_close: (T x N) adjusted close price matrix; defines the calendar
            and the output column order.
        earnings_cal: Optional historical earnings calendar.
        sec_events: Optional structured SEC 8-K event table.
        news: Optional news table (pre-computed score or raw text).
        config_path: Optional override for the strategy config location.

    Returns:
        Mapping ``{"gap", "earnings", "sec_8k", "nlp"}`` -> (T x N) bool masks.
    """
    calendar = prices_close.index
    tickers = prices_close.columns

    gap_mask = build_gap_mask(prices_close, config_path=config_path)
    earnings_mask = build_earnings_mask(
        earnings_cal, calendar, tickers, config_path=config_path
    )
    sec_mask = build_sec_mask(sec_events, calendar, tickers, config_path=config_path)
    nlp_mask = build_nlp_mask(news, calendar, tickers, config_path=config_path)

    return {
        "gap": gap_mask,
        "earnings": earnings_mask,
        "sec_8k": sec_mask,
        "nlp": nlp_mask,
    }


def _log_layer_statistics(layers: Dict[str, pd.DataFrame]) -> None:
    """Log the purge rate of every gatekeeper for auditability."""
    for name in LAYER_NAMES:
        mask = layers[name]
        total = int(mask.size)
        blocked = int((~mask).to_numpy().sum())
        rate = 100.0 * blocked / total if total else 0.0
        logger.info(
            "[filter] layer '%s': %d / %d stock-days purged (%.2f%%).",
            name,
            blocked,
            total,
            rate,
        )


def build_risk_mask(
    prices_close: pd.DataFrame,
    earnings_cal: Optional[pd.DataFrame] = None,
    sec_events: Optional[pd.DataFrame] = None,
    news: Optional[pd.DataFrame] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Build the global daily risk mask.

    Args:
        prices_close: (T x N) adjusted close price matrix. Its index and columns
            define the exact contract of the returned mask.
        earnings_cal: Historical pre-scheduled earnings calendar. ``None`` opens
            the earnings gate.
        sec_events: Structured SEC Form 8-K events. ``None`` opens the SEC gate.
        news: News headlines with either a pre-computed sentiment score or raw
            text. ``None`` opens the NLP gate.
        config_path: Optional override for strategy_config.yaml.

    Returns:
        risk_mask: (T x N) bool DataFrame, True = allowed to trade.
    """
    validate_price_matrix(prices_close)
    calendar = prices_close.index
    tickers = prices_close.columns

    earnings_cal = coerce_event_frame(earnings_cal, "earnings_cal")
    sec_events = coerce_event_frame(sec_events, "sec_events")
    news = coerce_event_frame(news, "news")

    logger.info(
        "[filter] building risk mask: %d trading days x %d tickers "
        "(earnings=%s, sec_8k=%s, news=%s).",
        len(calendar),
        len(tickers),
        earnings_cal is not None and not earnings_cal.empty,
        sec_events is not None and not sec_events.empty,
        news is not None and not news.empty,
    )

    layers = _build_layer_masks(prices_close, earnings_cal, sec_events, news, config_path)
    _log_layer_statistics(layers)

    combined = all_true_frame(calendar, tickers)
    for name in LAYER_NAMES:
        combined = combined & layers[name]

    risk_mask = enforce_mask_contract(combined, calendar, tickers, name="risk_mask")

    allowed = int(risk_mask.to_numpy().sum())
    total = int(risk_mask.size)

    if allowed == 0:
        logger.warning(
            "[filter] ALERT: risk_mask is entirely False (%d stock-days blocked). "
            "Returning the boolean matrix unchanged; downstream must treat this as "
            "a zero-exposure session rather than a missing result.",
            total,
        )
    else:
        empty_days = int((~risk_mask).all(axis=1).to_numpy().sum())
        if empty_days:
            logger.warning(
                "[filter] ALERT: %d trading day(s) have every ticker purged; "
                "the strategy must stay flat on those sessions.",
                empty_days,
            )

    logger.info(
        "[filter] final risk_mask: %d / %d stock-days allowed (%.2f%%).",
        allowed,
        total,
        100.0 * allowed / total if total else 0.0,
    )
    return risk_mask


def save_risk_mask(
    risk_mask: pd.DataFrame,
    path: Union[str, Path] = DEFAULT_RISK_MASK_PATH,
) -> Path:
    """Persist the risk mask to Parquet and return the resolved output path."""
    if not isinstance(risk_mask, pd.DataFrame):
        raise TypeError(
            f"risk_mask must be a pandas DataFrame, received {type(risk_mask).__name__}."
        )

    output_path = resolve_project_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    risk_mask.to_parquet(output_path, engine="pyarrow", compression="snappy")
    logger.info(
        "[filter] wrote %s [%d rows x %d cols].",
        output_path,
        risk_mask.shape[0],
        risk_mask.shape[1],
    )
    return output_path


def _read_table(path: Optional[Union[str, Path]]) -> Optional[pd.DataFrame]:
    """Read a Parquet or CSV table; ``None`` passes through."""
    if path is None:
        return None
    table_path = resolve_project_path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"Input table not found: {table_path}")
    if table_path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(table_path)
    if table_path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(table_path)
    raise ValueError(
        f"Unsupported table format '{table_path.suffix}'. Use Parquet or CSV."
    )


def main(argv: Optional[list] = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="PRISM risk module: build the daily (T x N) boolean risk mask."
    )
    parser.add_argument(
        "--prices",
        type=str,
        default=str(default_price_matrix()),
        help="Adjusted close price matrix (Parquet or CSV).",
    )
    parser.add_argument(
        "--earnings", type=str, default=None, help="Earnings calendar (Parquet or CSV)."
    )
    parser.add_argument(
        "--sec-events", type=str, default=None, help="SEC 8-K event table (Parquet or CSV)."
    )
    parser.add_argument(
        "--news", type=str, default=None, help="News table (Parquet or CSV)."
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to strategy_config.yaml."
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_RISK_MASK_PATH),
        help="Output path for the risk mask Parquet file.",
    )
    args = parser.parse_args(argv)

    prices_close = _read_table(args.prices)
    if prices_close is None:  # pragma: no cover - argparse default is not None
        parser.error("--prices is required")

    risk_mask = build_risk_mask(
        prices_close=prices_close,
        earnings_cal=_read_table(args.earnings),
        sec_events=_read_table(args.sec_events),
        news=_read_table(args.news),
        config_path=args.config,
    )
    save_risk_mask(risk_mask, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
