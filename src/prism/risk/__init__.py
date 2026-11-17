"""
PRISM Risk-Control Package: Bidirectional Hard Purge Gatekeepers
File Path: src/prism/risk/__init__.py

Description:
    Shared internal utilities for the PRISM risk module.

    Every mask produced by this package is a daily boolean matrix with the
    following hard data contract (docx section 2):

        - shape   : (T trading days) x (N tickers)
        - index   : pd.DatetimeIndex of strictly ascending trading days
        - columns : ticker strings, identical AND in the same order as the
                    price matrix consumed by the signal layer
        - dtype   : bool (True = allowed to trade, False = hard-purged)

    Time discipline (docx section 3):
        The strategy takes its decision at 15:50 EST. All textual or regulatory
        information must therefore be available strictly before the 15:45 EST
        data-retrieval cutoff (config key ``gatekeepers.cutoff_time_est``).
        Anything published later is deferred to the next trading day.

    Public entry point (see ``prism.risk.filter``):
        from prism.risk.filter import build_risk_mask, save_risk_mask
"""

from __future__ import annotations

import logging
import re
import sys
from datetime import datetime
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------
MARKET_TIMEZONE: str = "America/New_York"
DEFAULT_STRATEGY_CONFIG: Path = Path("configs/strategy_config.yaml")
DEFAULT_CUTOFF: str = "15:45"

# The processed price matrices produced by the data module live inside the
# strategy repository, which sits one level below this submission root.
DATA_REPOSITORY_DIR: Path = Path("prism_strategy (jason)")
DEFAULT_DATA_DIR: Path = DATA_REPOSITORY_DIR / "data" / "processed"
DEFAULT_PRICE_MATRIX: Path = DEFAULT_DATA_DIR / "clean_close.parquet"

# Candidate locations for the processed close matrix. The first entry matches the
# data module's own layout, so the risk module keeps working when it is dropped
# into that repository; the second matches this submission's layout.
_PRICE_MATRIX_CANDIDATES: tuple = (
    Path("data") / "processed" / "clean_close.parquet",
    DEFAULT_PRICE_MATRIX,
)

# Deliverable path fixed by the module specification (docx section 1, file 5).
DEFAULT_RISK_MASK_PATH: Path = Path("data") / "processed" / "risk_mask.parquet"

# Repository root: src/prism/risk/__init__.py -> risk, prism, src, <root>
_PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

# Fallback gatekeeper parameters, used when strategy_config.yaml is unavailable.
# Values mirror strategy_config.yaml so the module never silently changes behaviour.
_DEFAULT_GATEKEEPERS: Dict[str, Any] = {
    "cutoff_time_est": DEFAULT_CUTOFF,
    "gap_filter_threshold": 0.035,
    "earnings_blackout_hours": 48,
    "nlp_distress_threshold": -0.60,
}


# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------
def _ensure_package_handler() -> logging.Logger:
    """Attach a single stream handler to the ``prism.risk`` package logger.

    Child loggers (``prism.risk.<module>``) intentionally carry no handler of
    their own so that every record is emitted exactly once through propagation.
    """
    package_logger = logging.getLogger(__package__ or "prism.risk")
    if not package_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
        package_logger.addHandler(handler)
        package_logger.setLevel(logging.INFO)
    return package_logger


def get_logger(name: str) -> logging.Logger:
    """Return a module logger that propagates to the package handler."""
    _ensure_package_handler()
    return logging.getLogger(name)


logger = get_logger(__name__)


# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
def _search_upwards(start: Path, relative: Path, max_levels: int = 6) -> Optional[Path]:
    """Return the first ``start/.../relative`` that exists, walking up parents."""
    for base in [start, *list(start.parents)[:max_levels]]:
        candidate = base / relative
        if candidate.is_file():
            return candidate
    return None


def resolve_strategy_config(config_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the path to ``strategy_config.yaml``.

    Resolution order:
        1. The explicitly supplied path (absolute, or relative to CWD).
        2. The explicitly supplied path relative to the repository root.
        3. ``configs/strategy_config.yaml`` found by walking upwards from CWD.
        4. The same file found by walking upwards from this package.

    Walking upwards (instead of only checking two fixed directories) lets the
    package work unchanged both at the submission root and when it is copied
    into the strategy repository under ``src/prism/risk``.
    """
    if config_path is not None:
        candidate = Path(config_path)
        if candidate.is_file():
            return candidate
        rooted = _PROJECT_ROOT / candidate
        if rooted.is_file():
            return rooted
        raise FileNotFoundError(f"strategy_config.yaml not found: {config_path}")

    for start in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        found = _search_upwards(start, DEFAULT_STRATEGY_CONFIG)
        if found is not None:
            return found

    logger.warning(
        "strategy_config.yaml not found; falling back to built-in gatekeeper defaults."
    )
    # Absolute, so ``resolve_strategy_config().is_file()`` gives the same answer
    # regardless of the caller's working directory.
    return _PROJECT_ROOT / DEFAULT_STRATEGY_CONFIG


def resolve_project_path(path: Union[str, Path]) -> Path:
    """Resolve a relative path against the current directory, then the submission root.

    This keeps the command line usable from any working directory without
    hard-coding absolute paths.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    rooted = _PROJECT_ROOT / candidate
    return rooted if rooted.exists() else candidate


def default_price_matrix() -> Path:
    """Return the first existing candidate close-price matrix.

    Preference order is the data module's own layout, then this submission's
    layout, so the command line works before and after the module is merged
    into the strategy repository.
    """
    for candidate in _PRICE_MATRIX_CANDIDATES:
        resolved = resolve_project_path(candidate)
        if resolved.is_file():
            return resolved
    return DEFAULT_PRICE_MATRIX


def load_gatekeeper_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the ``gatekeepers`` section of strategy_config.yaml.

    Missing keys are filled from ``_DEFAULT_GATEKEEPERS`` so callers always
    receive a complete mapping.
    """
    settings: Dict[str, Any] = dict(_DEFAULT_GATEKEEPERS)
    try:
        path = resolve_strategy_config(config_path)
        import yaml  # imported lazily: the risk module must work without PyYAML

        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        section = raw.get("gatekeepers") or {}
        if isinstance(section, Mapping):
            settings.update({key: value for key, value in section.items() if value is not None})
    except FileNotFoundError:
        logger.warning("Gatekeeper config missing; using built-in defaults.")
    except Exception as exc:  # pragma: no cover - defensive against malformed YAML
        logger.warning("Unable to parse gatekeeper config (%s); using defaults.", exc)
    return settings


def parse_cutoff_time(value: Union[str, dt_time]) -> dt_time:
    """Normalise a cutoff specification (``"15:45"``) into ``datetime.time``."""
    if isinstance(value, dt_time):
        return value
    text = str(value).strip()
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(text, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised cutoff time format: {value!r}")


# ------------------------------------------------------------------------------
# Time-zone normalisation
# ------------------------------------------------------------------------------
def _to_eastern_naive_scalar(value: Any) -> pd.Timestamp:
    """Convert a single value to a tz-naive timestamp expressed in Eastern time.

    Naive inputs are assumed to already be Eastern local time (the strategy is a
    US equity strategy), which matches the convention used across the repo.
    """
    if pd.isna(value):
        return pd.NaT
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(MARKET_TIMEZONE)
    else:
        timestamp = timestamp.tz_localize(MARKET_TIMEZONE)
    return timestamp.tz_localize(None)


def to_eastern_naive(values: Union[pd.Series, Sequence[Any]]) -> pd.Series:
    """Vectorised conversion of a column of timestamps to tz-naive Eastern time."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert(MARKET_TIMEZONE).dt.tz_localize(None)
    if pd.api.types.is_datetime64_any_dtype(parsed):
        # Already tz-naive: treated as Eastern local time without conversion.
        return parsed

    # Mixed UTC offsets (e.g. "2024-01-05T16:05:00-05:00" mixed with "...Z").
    return parsed.map(_to_eastern_naive_scalar).astype("datetime64[ns]")


def snap_forward_to_calendar(calendar: pd.DatetimeIndex, values: Any) -> np.ndarray:
    """Map timestamps onto the first trading day on or after each timestamp.

    Returns:
        Integer positions into ``calendar``; ``-1`` when the timestamp falls
        beyond the end of the calendar.
    """
    calendar = pd.DatetimeIndex(calendar)
    stamps = pd.to_datetime(pd.Series(values), errors="coerce").to_numpy()
    positions = calendar.searchsorted(stamps, side="left")
    return np.where(positions >= len(calendar), -1, positions)


def information_positions(
    calendar: pd.DatetimeIndex,
    timestamps: Any,
    cutoff: dt_time,
) -> np.ndarray:
    """Return the calendar position at which each timestamp becomes knowable.

    A timestamp published at or before the cutoff on day D is knowable on D.
    A timestamp published strictly after the cutoff is only knowable on the
    next trading day, which prevents any post-close leakage into day D.

    Args:
        calendar: Trading-day DatetimeIndex.
        timestamps: Publish / filing / announcement timestamps.
        cutoff: Hard data-retrieval cutoff (Eastern time).

    Returns:
        Integer calendar positions, ``-1`` for unusable or out-of-range entries.
    """
    calendar = pd.DatetimeIndex(calendar)
    local = to_eastern_naive(timestamps)
    session_date = local.dt.normalize()
    elapsed = local - session_date
    cutoff_delta = pd.Timedelta(
        hours=cutoff.hour, minutes=cutoff.minute, seconds=cutoff.second
    )
    effective = session_date.where(elapsed <= cutoff_delta, session_date + pd.Timedelta(days=1))
    return snap_forward_to_calendar(calendar, effective)


# ------------------------------------------------------------------------------
# DataFrame contract helpers
# ------------------------------------------------------------------------------
def validate_price_matrix(prices_close: pd.DataFrame) -> None:
    """Validate the reference price matrix used to anchor the risk masks."""
    if not isinstance(prices_close, pd.DataFrame):
        raise TypeError(
            f"prices_close must be a pandas DataFrame, received {type(prices_close).__name__}."
        )
    if not isinstance(prices_close.index, pd.DatetimeIndex):
        raise TypeError(
            f"prices_close.index must be a pd.DatetimeIndex, received {type(prices_close.index).__name__}."
        )
    if not prices_close.index.is_monotonic_increasing:
        raise ValueError("prices_close.index must be monotonically increasing.")
    if prices_close.index.has_duplicates:
        raise ValueError("prices_close.index contains duplicate trading days.")
    if isinstance(prices_close.columns, pd.MultiIndex):
        raise TypeError("prices_close.columns must be a flat pd.Index of ticker strings.")
    if prices_close.columns.has_duplicates:
        raise ValueError("prices_close.columns contains duplicate tickers.")
    non_numeric = [
        str(column)
        for column, dtype in prices_close.dtypes.items()
        if not pd.api.types.is_numeric_dtype(dtype)
    ]
    if non_numeric:
        raise TypeError(f"prices_close contains non-numeric columns: {non_numeric}")


def all_true_frame(index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    """Build an all-True boolean mask (no event / no data => allow trading)."""
    return pd.DataFrame(
        True,
        index=pd.DatetimeIndex(index),
        columns=pd.Index(columns),
        dtype=bool,
    )


def enforce_mask_contract(
    mask: Optional[pd.DataFrame],
    index: pd.DatetimeIndex,
    columns: pd.Index,
    name: str = "mask",
) -> pd.DataFrame:
    """Force any mask onto the output contract.

    Guarantees exact index/column alignment with the price matrix and a strict
    ``bool`` dtype: any cell that cannot be resolved (NaN, missing ticker,
    missing date) defaults to ``True`` rather than silently blocking trading.
    """
    index = pd.DatetimeIndex(index)
    columns = pd.Index(columns)

    if mask is None:
        frame = all_true_frame(index, columns)
    else:
        frame = pd.DataFrame(mask).reindex(index=index, columns=columns)

    frame = frame.astype("boolean").fillna(True).astype(bool)
    frame.index.name = "date"
    frame.columns.name = None

    blocked = int((~frame).to_numpy().sum())
    logger.debug(
        "[%s] contract enforced: shape=%s, blocked stock-days=%d.",
        name,
        frame.shape,
        blocked,
    )
    return frame


def resolve_ticker_columns(values: Any, tickers: pd.Index) -> pd.Series:
    """Map free-form ticker strings onto the exact price-matrix column labels.

    Event tables frequently arrive as ``"aapl"``, ``"Aapl"`` or ``" AAPL "``
    while the price matrix uses ``"AAPL"``. Comparing those directly with
    ``isin`` silently drops every event, which would leave the gates open
    forever without any error. Matching is therefore case- and
    whitespace-insensitive, with a second pass that ignores separators so
    ``"BRK-B"`` and ``"BRK.B"`` resolve to the same column. The returned values
    are the *actual* column labels, so they can be used directly in
    ``DataFrame.loc``.

    Unmatched tickers become ``NaN`` and must be dropped by the caller.
    """
    exact: Dict[str, Any] = {}
    loose: Dict[str, Any] = {}
    for column in tickers:
        key = str(column).strip().upper()
        if key in exact:
            # e.g. both "AAPL" and "aapl" in the price matrix: the first column
            # keeps the name and the second can never be matched by an event.
            logger.warning(
                "[ticker] columns %r and %r collide after case normalisation; "
                "events for this symbol will always resolve to %r.",
                exact[key],
                column,
                exact[key],
            )
        exact.setdefault(key, column)
        compact = re.sub(r"[^A-Z0-9]", "", key)
        if compact:
            if compact in loose and loose[compact] != exact.get(key):
                logger.warning(
                    "[ticker] columns %r and %r collide after separator removal; "
                    "events for this symbol will always resolve to %r.",
                    loose[compact],
                    column,
                    loose[compact],
                )
            loose.setdefault(compact, column)

    def _resolve(value: Any) -> Any:
        key = str(value).strip().upper()
        column = exact.get(key)
        if column is None:
            column = loose.get(re.sub(r"[^A-Z0-9]", "", key))
        return column if column is not None else np.nan

    series = values if isinstance(values, pd.Series) else pd.Series(values)
    return series.map(_resolve)


def match_event_tickers(
    frame: pd.DataFrame, tickers: pd.Index
) -> tuple:
    """Resolve ``frame["ticker"]`` to canonical column labels.

    Rows whose ticker is absent from the price matrix are dropped, and the count
    of those rows is returned so the caller can warn about a format mismatch.

    Rows with a missing or blank ticker are dropped *before* matching and are
    not counted as unmatched: a blank ticker is an incomplete event-table row,
    not a ticker-format mismatch. Stringifying NaN first would turn it into the
    literal text ``"NAN"`` and produce a misleading "tickers absent from the
    price matrix" warning.

    Returns:
        ``(matched_frame, unmatched_count)``.
    """
    raw = frame["ticker"]
    text = raw.astype("string").str.strip()
    usable = text.notna() & text.ne("")

    dropped = int((~usable).sum())
    if dropped:
        logger.info("[ticker] dropping %d event row(s) with a missing ticker.", dropped)

    matched = resolve_ticker_columns(raw[usable], tickers)
    unmatched = int(matched.isna().sum())
    resolved = frame.loc[usable].assign(ticker=matched)
    return resolved.dropna(subset=["ticker"]).copy(), unmatched


def find_column(frame: pd.DataFrame, aliases: Iterable[str]) -> Optional[str]:
    """Case-insensitive column lookup against a list of accepted aliases."""
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    for alias in aliases:
        match = lookup.get(alias.strip().lower())
        if match is not None:
            return str(match)
    return None


def coerce_event_frame(frame: Any, name: str) -> Optional[pd.DataFrame]:
    """Accept a DataFrame, a mapping, or a list of records and normalise to DataFrame."""
    if frame is None:
        return None
    if isinstance(frame, pd.DataFrame):
        return frame
    if isinstance(frame, Mapping):
        return pd.DataFrame(frame)
    if isinstance(frame, (list, tuple)):
        if len(frame) == 0:
            return pd.DataFrame()
        if isinstance(frame[0], Mapping):
            return pd.DataFrame(list(frame))
    raise TypeError(
        f"{name} must be a pandas DataFrame, a mapping, or a list of records; "
        f"received {type(frame).__name__}."
    )


def __getattr__(name: str) -> Any:
    """Lazily expose ``build_risk_mask`` without importing submodules eagerly."""
    if name in {"build_risk_mask", "save_risk_mask"}:
        from prism.risk import filter as _filter_module

        return getattr(_filter_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DATA_REPOSITORY_DIR",
    "DEFAULT_DATA_DIR",
    "DEFAULT_PRICE_MATRIX",
    "DEFAULT_RISK_MASK_PATH",
    "MARKET_TIMEZONE",
    "all_true_frame",
    "coerce_event_frame",
    "default_price_matrix",
    "enforce_mask_contract",
    "find_column",
    "get_logger",
    "information_positions",
    "load_gatekeeper_config",
    "match_event_tickers",
    "parse_cutoff_time",
    "resolve_project_path",
    "resolve_strategy_config",
    "resolve_ticker_columns",
    "snap_forward_to_calendar",
    "to_eastern_naive",
    "validate_price_matrix",
]
