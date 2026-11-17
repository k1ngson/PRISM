"""
PRISM Risk Module Test Suite
File Path: tests/test_risk_mask.py

Description:
    Unit and integration tests for the risk-control package:

      1. Data contract: every mask is (T x N) bool, indexed by the trading
         calendar and column-aligned with the price matrix.
      2. Gatekeeper logic: +/-3.5% gap, earnings +/-2 trading days, SEC 8-K
         Items 1.03 / 2.04 / 4.02, FinBERT distress below -0.60.
      3. Timestamp discipline: anything published after the 15:45 EST cutoff is
         deferred to the next trading day (docx section 3, pitfall 1).
      4. Default-open behaviour: absent events, unknown tickers, empty tables and
         missing returns must all resolve to True, never False or NaN.
      5. Failure tolerance: an all-False matrix emits a warning and is still
         returned as a DataFrame, never as None.
      6. Real-data integration: the full mask is built on the strategy
         repository's processed price matrix and persisted / reloaded from
         Parquet.

Usage:
    python -m pytest tests/test_risk_mask.py -v
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure 'src' is accessible on sys.path (mirrors tests/test_data_loader.py).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prism.risk import (  # noqa: E402
    default_price_matrix,
    load_gatekeeper_config,
    resolve_strategy_config,
)
from prism.risk.earnings import build_earnings_mask  # noqa: E402
from prism.risk.filter import build_risk_mask, save_risk_mask  # noqa: E402
from prism.risk.gap_detector import build_gap_mask, compute_close_to_close_returns  # noqa: E402
from prism.risk.nlp_sentiment import build_nlp_mask  # noqa: E402
from prism.risk.sec_8k import DOCX_BAN_ITEMS, build_sec_mask, parse_item_codes  # noqa: E402

REAL_PRICE_MATRIX = default_price_matrix()

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
SAMPLE_FILES = (
    "earnings_calendar.parquet",
    "sec_8k_events.parquet",
    "news_sentiment.parquet",
)
SAMPLE_DATA_AVAILABLE = REAL_PRICE_MATRIX.is_file() and all(
    (SAMPLE_DIR / name).is_file() for name in SAMPLE_FILES
)


# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------
def six_session_calendar() -> pd.DatetimeIndex:
    """Six consecutive business days: 2024-03-04 (Mon) .. 2024-03-11 (Mon)."""
    return pd.date_range("2024-03-04", periods=6, freq="B")


def four_session_calendar() -> pd.DatetimeIndex:
    """Four consecutive business days: 2024-03-04 (Mon) .. 2024-03-07 (Thu)."""
    return pd.date_range("2024-03-04", periods=4, freq="B")


def price_matrix() -> pd.DataFrame:
    """Small price matrix with one clean and one gap-prone ticker."""
    dates = four_session_calendar()
    return pd.DataFrame(
        {
            # Day 1: +3.4% (allowed), Day 2: -3.29% (allowed), Day 3: +3.6% (purged)
            "AAA": [100.0, 103.4, 100.0, 103.6],
            # Day 1: +4.0% (purged), Day 2: -13.46% (purged), Day 3: NaN (allowed)
            "BBB": [50.0, 52.0, 45.0, np.nan],
        },
        index=dates,
    )


class TestGapDetector(unittest.TestCase):
    """Tests for the +/-3.5% close-to-close gap hard purge."""

    def setUp(self) -> None:
        self.prices = price_matrix()

    def test_contract_shape_index_columns_and_dtype(self) -> None:
        mask = build_gap_mask(self.prices)

        self.assertIsInstance(mask, pd.DataFrame)
        self.assertEqual(mask.shape, self.prices.shape)
        self.assertTrue(mask.index.equals(self.prices.index))
        self.assertEqual(list(mask.columns), list(self.prices.columns))
        self.assertTrue(mask.index.equals(pd.DatetimeIndex(mask.index)))
        self.assertTrue(all(dtype == bool for dtype in mask.dtypes))

    def test_returns_are_close_to_close(self) -> None:
        returns = compute_close_to_close_returns(self.prices)

        self.assertTrue(np.isnan(returns.iloc[0]["AAA"]))
        self.assertAlmostEqual(returns.iloc[1]["AAA"], 0.034, places=10)

    def test_threshold_purges_large_moves_only(self) -> None:
        mask = build_gap_mask(self.prices)
        dates = self.prices.index

        # 3.4% move stays inside the threshold.
        self.assertTrue(mask.loc[dates[1], "AAA"])
        # -3.29% move stays inside the threshold.
        self.assertTrue(mask.loc[dates[2], "AAA"])
        # +3.6% move breaches the threshold.
        self.assertFalse(mask.loc[dates[3], "AAA"])

        # +4.0% and -13.46% both purge.
        self.assertFalse(mask.loc[dates[1], "BBB"])
        self.assertFalse(mask.loc[dates[2], "BBB"])

    def test_missing_return_is_allowed_not_blocked(self) -> None:
        mask = build_gap_mask(self.prices)

        # The last BBB price is NaN, so no return can be computed. The gate must
        # fall back to "allowed" rather than purging on missing data.
        self.assertTrue(mask.loc[self.prices.index[3], "BBB"])
        self.assertFalse(mask.isna().any().any())


    def test_exact_threshold_is_allowed_in_both_directions(self) -> None:
        # A move of exactly +/-3.5% must not be purged in either direction.
        # 103.5/100 - 1 and 96.5/100 - 1 land on opposite sides of 0.035 in
        # IEEE-754, so this pins the epsilon in build_gap_mask.
        dates = pd.date_range("2024-03-04", periods=2, freq="B")
        prices = pd.DataFrame(
            {"UP": [100.0, 103.5], "DOWN": [100.0, 96.5]}, index=dates
        )
        mask = build_gap_mask(prices, threshold=0.035)

        self.assertTrue(mask.loc[dates[1], "UP"])
        self.assertTrue(mask.loc[dates[1], "DOWN"])


class TestEarningsGate(unittest.TestCase):
    """Tests for the earnings blackout window (+/-2 trading days)."""

    def setUp(self) -> None:
        self.calendar = six_session_calendar()
        self.tickers = pd.Index(["AAA", "BBB"])

    def test_blackout_window_covers_two_trading_days_each_side(self) -> None:
        earnings_cal = pd.DataFrame(
            {"ticker": ["AAA"], "earnings_date": [self.calendar[2]]}
        )
        mask = build_earnings_mask(earnings_cal, self.calendar, self.tickers)

        # Purged on sessions 0..4 (two days before through two days after).
        for position in range(5):
            self.assertFalse(
                mask.loc[self.calendar[position], "AAA"],
                msg=f"session {position} should be inside the blackout window",
            )
        # Allowed once the window ends.
        self.assertTrue(mask.loc[self.calendar[5], "AAA"])
        # Untouched ticker stays tradable.
        self.assertTrue(mask["BBB"].all())

    def test_empty_calendar_and_unknown_tickers_default_to_true(self) -> None:
        empty_mask = build_earnings_mask(pd.DataFrame(), self.calendar, self.tickers)
        self.assertTrue(empty_mask.all().all())
        self.assertEqual(list(empty_mask.columns), list(self.tickers))

        none_mask = build_earnings_mask(None, self.calendar, self.tickers)
        self.assertTrue(none_mask.all().all())

        unknown = pd.DataFrame(
            {"ticker": ["ZZZ"], "earnings_date": [self.calendar[2]]}
        )
        unknown_mask = build_earnings_mask(unknown, self.calendar, self.tickers)
        self.assertTrue(unknown_mask.all().all())

    def test_announcement_after_cutoff_is_deferred(self) -> None:
        # 16:05 EST announcement is not knowable during the same session.
        earnings_cal = pd.DataFrame(
            {"ticker": ["AAA"], "announcement_datetime": ["2024-03-06 16:05:00"]}
        )
        mask = build_earnings_mask(earnings_cal, self.calendar, self.tickers)

        # 2024-03-06 is session 2, so the deferred window is 1..5.
        self.assertTrue(mask.loc[self.calendar[0], "AAA"])
        self.assertFalse(mask.loc[self.calendar[1], "AAA"])
        self.assertFalse(mask.loc[self.calendar[5], "AAA"])


class TestSecGate(unittest.TestCase):
    """Tests for the SEC Form 8-K material event gate."""

    def setUp(self) -> None:
        self.calendar = six_session_calendar()
        self.tickers = pd.Index(["AAA", "BBB", "CCC", "DDD"])

    def test_item_code_parsing(self) -> None:
        self.assertEqual(parse_item_codes(["1.03", "2.04"]), {"1.03", "2.04"})
        self.assertEqual(parse_item_codes("Item 1.03; Item 4.02"), {"1.03", "4.02"})
        self.assertEqual(parse_item_codes(2.04), {"2.04"})
        self.assertEqual(parse_item_codes(np.nan), set())
        self.assertEqual(parse_item_codes(None), set())

    def test_docx_scope_is_exactly_three_items(self) -> None:
        self.assertEqual(set(DOCX_BAN_ITEMS), {"1.03", "2.04", "4.02"})

    def test_banned_items_purge_the_filing_session(self) -> None:
        events = pd.DataFrame(
            {
                "ticker": ["AAA", "BBB", "CCC", "DDD"],
                "filing_datetime": [
                    "2024-03-05 10:00:00",
                    "2024-03-05 10:00:00",
                    "2024-03-05 10:00:00",
                    "2024-03-05 10:00:00",
                ],
                "items": [["1.03"], "Item 2.04", ["8.01"], ["1.01"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, self.tickers)

        self.assertFalse(mask.loc[self.calendar[1], "AAA"])
        self.assertFalse(mask.loc[self.calendar[1], "BBB"])
        self.assertTrue(mask.loc[self.calendar[0], "AAA"])

    def test_out_of_scope_items_do_not_purge(self) -> None:
        # 8.01 (legal proceedings) and 1.01/5.01 (M&A) are outside the docx scope.
        events = pd.DataFrame(
            {
                "ticker": ["CCC", "DDD"],
                "filing_datetime": ["2024-03-05 10:00:00", "2024-03-05 10:00:00"],
                "items": [["8.01"], ["1.01"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, pd.Index(["CCC", "DDD"]))
        self.assertTrue(mask.all().all())

    def test_after_cutoff_filing_is_deferred_to_next_session(self) -> None:
        events = pd.DataFrame(
            {
                "ticker": ["AAA"],
                "filing_datetime": ["2024-03-05 16:05:00"],
                "items": [["1.03"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, self.tickers)

        self.assertTrue(mask.loc[self.calendar[1], "AAA"])
        self.assertFalse(mask.loc[self.calendar[2], "AAA"])

    def test_weekend_filing_snaps_forward_to_monday(self) -> None:
        events = pd.DataFrame(
            {
                "ticker": ["AAA"],
                "filing_datetime": ["2024-03-09 10:00:00"],  # Saturday
                "items": [["4.02"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, self.tickers)

        self.assertFalse(mask.loc[self.calendar[5], "AAA"])  # Monday 2024-03-11
        self.assertTrue(mask.loc[self.calendar[4], "AAA"])  # Friday stays clean

    def test_absent_events_default_to_true(self) -> None:
        self.assertTrue(build_sec_mask(None, self.calendar, self.tickers).all().all())
        self.assertTrue(
            build_sec_mask(pd.DataFrame(), self.calendar, self.tickers).all().all()
        )


class TestTimeBoundary(unittest.TestCase):
    """Exact 15:45 cutoff semantics shared by every event gate."""

    def setUp(self) -> None:
        self.calendar = six_session_calendar()
        self.tickers = pd.Index(["AAA", "BBB", "CCC"])

    def test_cutoff_is_inclusive_at_15_45_00(self) -> None:
        events = pd.DataFrame(
            {
                "ticker": ["AAA", "BBB", "CCC"],
                "filing_datetime": [
                    "2024-03-05 15:44:59",
                    "2024-03-05 15:45:00",
                    "2024-03-05 15:45:01",
                ],
                "items": [["1.03"], ["1.03"], ["1.03"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, self.tickers)

        session = self.calendar[1]
        next_session = self.calendar[2]

        # Before the cutoff, and exactly on it, are both knowable that day.
        self.assertFalse(mask.loc[session, "AAA"])
        self.assertFalse(mask.loc[session, "BBB"])
        # One second later is not knowable until the next trading day.
        self.assertTrue(mask.loc[session, "CCC"])
        self.assertFalse(mask.loc[next_session, "CCC"])


    def test_dst_aware_timestamps_use_the_eastern_offset(self) -> None:
        # 2024-03-10 is the US DST switch. On 2024-03-11 the Eastern offset is
        # -04:00, so 19:45 UTC is exactly 15:45 EDT (knowable that day) while
        # 20:45 UTC is 16:45 EDT (deferred). A fixed -05:00 assumption would
        # treat 20:45 UTC as 15:45 and wrongly purge the same session. The
        # calendar carries one extra session so the deferral itself is asserted
        # rather than only the out-of-range skip.
        calendar = pd.date_range("2024-03-04", periods=7, freq="B")
        events = pd.DataFrame(
            {
                "ticker": ["AAA", "BBB"],
                "filing_datetime": [
                    "2024-03-11 19:45:00+00:00",
                    "2024-03-11 20:45:00+00:00",
                ],
                "items": [["1.03"], ["1.03"]],
            }
        )
        mask = build_sec_mask(events, calendar, self.tickers)

        monday, tuesday = calendar[5], calendar[6]
        self.assertFalse(mask.loc[monday, "AAA"])   # exactly 15:45 EDT
        self.assertTrue(mask.loc[monday, "BBB"])    # 16:45 EDT -> deferred
        self.assertFalse(mask.loc[tuesday, "BBB"])  # lands on 2024-03-12


class TestTickerMatching(unittest.TestCase):
    """Event tickers must match price columns regardless of case or padding.

    A silent ``isin`` mismatch would drop every event and leave the gates open
    forever, so these tests pin the behaviour explicitly.
    """

    def setUp(self) -> None:
        dates = four_session_calendar()
        self.prices = pd.DataFrame(
            {"aapl": [100.0, 101.0, 102.0, 103.0], "msft": [50.0, 51.0, 52.0, 53.0]},
            index=dates,
        )
        self.calendar = self.prices.index
        self.tickers = self.prices.columns

    def test_lowercase_price_columns_match_uppercase_events(self) -> None:
        earnings_cal = pd.DataFrame(
            {"ticker": ["AAPL"], "earnings_date": [self.calendar[1]]}
        )
        mask = build_earnings_mask(earnings_cal, self.calendar, self.tickers)

        self.assertFalse(mask.loc[self.calendar[1], "aapl"])
        self.assertTrue(mask["msft"].all())

    def test_mixed_case_and_whitespace_are_normalised(self) -> None:
        news = pd.DataFrame(
            {
                "ticker": ["  aApL "],
                "publish_datetime": [f"{self.calendar[1].date()} 10:00:00"],
                "score": [-0.90],
            }
        )
        mask = build_nlp_mask(news, self.calendar, self.tickers)

        self.assertFalse(mask.loc[self.calendar[1], "aapl"])

    def test_separator_variants_resolve_to_the_same_column(self) -> None:
        prices = pd.DataFrame(
            {"BRK.B": [1.0, 2.0, 3.0, 4.0]}, index=self.calendar
        )
        events = pd.DataFrame(
            {
                "ticker": ["BRK-B"],
                "filing_datetime": ["2024-03-05 10:00:00"],
                "items": [["2.04"]],
            }
        )
        mask = build_sec_mask(events, self.calendar, prices.columns)

        self.assertFalse(mask.loc[self.calendar[1], "BRK.B"])

    def test_unknown_ticker_warns_and_keeps_the_gate_open(self) -> None:
        events = pd.DataFrame(
            {
                "ticker": ["ZZZ"],
                "filing_datetime": ["2024-03-05 10:00:00"],
                "items": [["1.03"]],
            }
        )
        with self.assertLogs("prism.risk", level="WARNING") as captured:
            mask = build_sec_mask(events, self.calendar, self.tickers)

        self.assertTrue(mask.all().all())
        self.assertTrue(
            any("absent from the price matrix" in message for message in captured.output),
            msg=f"expected a ticker-mismatch warning, got: {captured.output}",
        )

    def test_blank_ticker_is_not_reported_as_a_format_mismatch(self) -> None:
        # A NaN ticker must not be stringified to "NAN" and counted as an
        # unknown symbol: that would emit a misleading "absent from the price
        # matrix" warning for what is really an incomplete row.
        events = pd.DataFrame(
            {
                "ticker": [None, "AAPL"],
                "filing_datetime": ["2024-03-05 10:00:00", "2024-03-05 10:00:00"],
                "items": [["1.03"], ["1.03"]],
            }
        )
        with self.assertNoLogs("prism.risk", level="WARNING"):
            mask = build_sec_mask(events, self.calendar, self.tickers)

        # The valid row still fires; the blank row is simply ignored.
        self.assertFalse(mask.loc[self.calendar[1], "aapl"])

    def test_case_colliding_price_columns_are_reported(self) -> None:
        # "AAPL" and "aapl" are distinct labels, so validate_price_matrix
        # accepts them, but only one can ever receive an event. That silent
        # ambiguity must surface as a warning rather than being swallowed.
        prices = pd.DataFrame(
            {"AAPL": [1.0, 2.0, 3.0, 4.0], "aapl": [1.0, 2.0, 3.0, 4.0]},
            index=self.calendar,
        )
        events = pd.DataFrame(
            {
                "ticker": ["AAPL"],
                "filing_datetime": ["2024-03-05 10:00:00"],
                "items": [["1.03"]],
            }
        )
        with self.assertLogs("prism.risk", level="WARNING") as captured:
            mask = build_sec_mask(events, self.calendar, prices.columns)

        self.assertFalse(mask.loc[self.calendar[1], "AAPL"])
        self.assertTrue(
            any("collide" in message for message in captured.output),
            msg=f"expected a column-collision warning, got: {captured.output}",
        )


class TestNlpGate(unittest.TestCase):
    """Tests for the FinBERT news distress gate."""

    def setUp(self) -> None:
        self.calendar = six_session_calendar()
        self.tickers = pd.Index(["AAA", "BBB"])

    def test_threshold_is_strictly_below_minus_0_60(self) -> None:
        news = pd.DataFrame(
            {
                "ticker": ["AAA", "BBB"],
                "publish_datetime": ["2024-03-05 10:00:00", "2024-03-05 10:00:00"],
                "score": [-0.61, -0.60],
            }
        )
        mask = build_nlp_mask(news, self.calendar, self.tickers)

        self.assertFalse(mask.loc[self.calendar[1], "AAA"])
        self.assertTrue(mask.loc[self.calendar[1], "BBB"])

    def test_multiple_headlines_aggregate_conservatively(self) -> None:
        news = pd.DataFrame(
            {
                "ticker": ["AAA", "AAA"],
                "publish_datetime": ["2024-03-05 10:00:00", "2024-03-05 11:00:00"],
                "score": [-0.20, -0.75],
            }
        )
        mask = build_nlp_mask(news, self.calendar, self.tickers, aggregation="min")
        self.assertFalse(mask.loc[self.calendar[1], "AAA"])

        mean_mask = build_nlp_mask(news, self.calendar, self.tickers, aggregation="mean")
        self.assertTrue(mean_mask.loc[self.calendar[1], "AAA"])

    def test_post_close_headline_is_deferred(self) -> None:
        news = pd.DataFrame(
            {
                "ticker": ["BBB"],
                "publish_datetime": ["2024-03-05 16:05:00"],
                "score": [-0.90],
            }
        )
        mask = build_nlp_mask(news, self.calendar, self.tickers)

        self.assertTrue(mask.loc[self.calendar[1], "BBB"])
        self.assertFalse(mask.loc[self.calendar[2], "BBB"])

    def test_absent_news_defaults_to_true(self) -> None:
        self.assertTrue(build_nlp_mask(None, self.calendar, self.tickers).all().all())
        self.assertTrue(
            build_nlp_mask(pd.DataFrame(), self.calendar, self.tickers).all().all()
        )

    def test_news_without_score_or_text_raises(self) -> None:
        news = pd.DataFrame(
            {"ticker": ["AAA"], "publish_datetime": ["2024-03-05 10:00:00"]}
        )
        with self.assertRaises(ValueError):
            build_nlp_mask(news, self.calendar, self.tickers)


class TestUnifiedFilter(unittest.TestCase):
    """Tests for the AND-composed global risk mask."""

    def setUp(self) -> None:
        self.prices = price_matrix()

    def test_gap_only_equals_default_build(self) -> None:
        gap_mask = build_gap_mask(self.prices)
        risk_mask = build_risk_mask(self.prices)

        pd.testing.assert_frame_equal(gap_mask, risk_mask)

    def test_layers_are_combined_with_logical_and(self) -> None:
        calendar = self.prices.index
        tickers = self.prices.columns

        earnings_cal = pd.DataFrame(
            {"ticker": ["AAA"], "earnings_date": [calendar[3]]}
        )
        news = pd.DataFrame(
            {
                "ticker": ["BBB"],
                "publish_datetime": [f"{calendar[1].date()} 10:00:00"],
                "score": [-0.90],
            }
        )

        gap = build_gap_mask(self.prices)
        earnings = build_earnings_mask(earnings_cal, calendar, tickers)
        nlp = build_nlp_mask(news, calendar, tickers)
        expected = gap & earnings & nlp

        risk_mask = build_risk_mask(self.prices, earnings_cal=earnings_cal, news=news)
        pd.testing.assert_frame_equal(risk_mask, expected)

        # Sanity check that both extra layers actually moved the result.
        self.assertFalse(risk_mask.loc[calendar[3], "AAA"])
        self.assertFalse(risk_mask.loc[calendar[1], "BBB"])

    def test_all_false_matrix_returns_frame_and_warns(self) -> None:
        calendar = self.prices.index
        tickers = self.prices.columns

        # Distress on every session for every ticker purges the entire matrix.
        records = [
            (ticker, f"{session.date()} 10:00:00", -1.0)
            for session in calendar
            for ticker in tickers
        ]
        news = pd.DataFrame(records, columns=["ticker", "publish_datetime", "score"])

        with self.assertLogs("prism.risk", level="WARNING") as captured:
            risk_mask = build_risk_mask(self.prices, news=news)

        self.assertIsInstance(risk_mask, pd.DataFrame)
        self.assertEqual(risk_mask.shape, self.prices.shape)
        self.assertFalse(risk_mask.to_numpy().any())
        self.assertTrue(
            any("entirely False" in message for message in captured.output),
            msg=f"expected an all-False warning, got: {captured.output}",
        )

    def test_optional_inputs_none_leave_every_gate_open(self) -> None:
        calendar, tickers = self.prices.index, self.prices.columns
        for builder in (build_earnings_mask, build_sec_mask, build_nlp_mask):
            mask = builder(None, calendar, tickers)
            self.assertTrue(mask.all().all(), msg=f"{builder.__name__} is not all True")

    def test_all_four_masks_obey_the_contract(self) -> None:
        calendar, tickers = self.prices.index, self.prices.columns
        masks = {
            "gap": build_gap_mask(self.prices),
            "earnings": build_earnings_mask(None, calendar, tickers),
            "sec_8k": build_sec_mask(None, calendar, tickers),
            "nlp": build_nlp_mask(None, calendar, tickers),
        }
        for name, mask in masks.items():
            self.assertEqual(mask.shape, self.prices.shape, msg=name)
            self.assertTrue(mask.index.equals(self.prices.index), msg=name)
            self.assertEqual(list(mask.columns), list(self.prices.columns), msg=name)
            self.assertTrue(all(dtype == bool for dtype in mask.dtypes), msg=name)
            self.assertFalse(mask.isna().any().any(), msg=name)

    def test_save_and_reload_roundtrip(self) -> None:
        risk_mask = build_risk_mask(self.prices)
        temp_dir = tempfile.mkdtemp()
        try:
            output_path = Path(temp_dir) / "risk_mask.parquet"
            resolved = save_risk_mask(risk_mask, output_path)
            self.assertEqual(resolved, output_path)
            self.assertTrue(output_path.is_file())

            reloaded = pd.read_parquet(output_path)
            # Parquet does not persist the DatetimeIndex frequency metadata.
            pd.testing.assert_frame_equal(reloaded, risk_mask, check_freq=False)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestConfigurationWiring(unittest.TestCase):
    """Every configurable gatekeeper parameter must come from strategy_config.yaml."""

    def setUp(self) -> None:
        self.prices = price_matrix()
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)

    def _write_config(self, body: str) -> Path:
        path = Path(self._temp_dir.name) / "strategy_config.yaml"
        path.write_text(body, encoding="utf-8")
        return path

    @unittest.skipUnless(
        resolve_strategy_config().is_file(), "strategy_config.yaml not found"
    )
    def test_strategy_config_is_discoverable_without_an_explicit_path(self) -> None:
        resolved = resolve_strategy_config()
        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.name, "strategy_config.yaml")

        # Only the presence of the keys is asserted here: the values belong to
        # strategy_config.yaml and are covered behaviourally by the two tests
        # below, so editing the yaml must not break this test.
        settings = load_gatekeeper_config()
        for key in (
            "cutoff_time_est",
            "gap_filter_threshold",
            "earnings_blackout_hours",
            "nlp_distress_threshold",
        ):
            self.assertIn(key, settings)

    def test_gap_threshold_is_read_from_yaml(self) -> None:
        config = self._write_config("gatekeepers:\n  gap_filter_threshold: 0.05\n")
        loose = build_gap_mask(self.prices, config_path=config)
        strict = build_gap_mask(self.prices)

        # The +4.0% move survives a 5% threshold and is purged by the 3.5% default.
        day = self.prices.index[1]
        self.assertTrue(loose.loc[day, "BBB"])
        self.assertFalse(strict.loc[day, "BBB"])

    def test_earnings_blackout_hours_are_read_from_yaml(self) -> None:
        config = self._write_config("gatekeepers:\n  earnings_blackout_hours: 24\n")
        calendar = six_session_calendar()
        tickers = pd.Index(["AAA"])
        earnings_cal = pd.DataFrame(
            {"ticker": ["AAA"], "earnings_date": [calendar[2]]}
        )

        narrow = build_earnings_mask(earnings_cal, calendar, tickers, config_path=config)
        wide = build_earnings_mask(earnings_cal, calendar, tickers)

        # 24 hours -> +/-1 trading day; the default 48 hours -> +/-2.
        self.assertTrue(narrow.loc[calendar[0], "AAA"])
        self.assertFalse(narrow.loc[calendar[1], "AAA"])
        self.assertTrue(narrow.loc[calendar[4], "AAA"])
        self.assertFalse(wide.loc[calendar[0], "AAA"])
        self.assertTrue(wide.loc[calendar[5], "AAA"])

    @unittest.skipUnless(
        default_price_matrix().is_file(), "processed price matrix not available"
    )
    def test_default_price_matrix_points_at_an_existing_file(self) -> None:
        self.assertTrue(default_price_matrix().is_file())


class TestSampleEventPipeline(unittest.TestCase):
    """End-to-end wiring check on the synthetic event tables.

    The synthetic tables come from ``scripts/generate_sample_data.py`` and are
    deliberately excluded from any reported result; this test only proves that
    all four gates fire and the output contract survives a full four-layer run.
    """

    @unittest.skipUnless(SAMPLE_DATA_AVAILABLE, "sample event tables not generated")
    def test_every_gate_fires_on_sample_data(self) -> None:
        prices = pd.read_parquet(REAL_PRICE_MATRIX)
        earnings = pd.read_parquet(SAMPLE_DIR / "earnings_calendar.parquet")
        sec_events = pd.read_parquet(SAMPLE_DIR / "sec_8k_events.parquet")
        news = pd.read_parquet(SAMPLE_DIR / "news_sentiment.parquet")

        risk_mask = build_risk_mask(prices, earnings, sec_events, news)

        self.assertEqual(risk_mask.shape, prices.shape)
        self.assertFalse(risk_mask.isna().any().any())
        self.assertGreater(int((~risk_mask).to_numpy().sum()), 0)
        self.assertTrue(risk_mask.any(axis=1).all())

        calendar, tickers = prices.index, prices.columns
        for name, mask in (
            ("earnings", build_earnings_mask(earnings, calendar, tickers)),
            ("sec_8k", build_sec_mask(sec_events, calendar, tickers)),
            ("nlp", build_nlp_mask(news, calendar, tickers)),
        ):
            self.assertFalse(
                mask.all().all(), msg=f"gate '{name}' never purged on sample data"
            )


class TestRealDataIntegration(unittest.TestCase):
    """Integration tests against the repository's own processed price matrix."""

    @unittest.skipUnless(REAL_PRICE_MATRIX.is_file(), "processed price matrix not available")
    def test_contract_on_real_price_matrix(self) -> None:
        prices_close = pd.read_parquet(REAL_PRICE_MATRIX)
        risk_mask = build_risk_mask(prices_close)

        self.assertEqual(risk_mask.shape, prices_close.shape)
        self.assertTrue(risk_mask.index.equals(prices_close.index))
        self.assertEqual(list(risk_mask.columns), list(prices_close.columns))
        self.assertTrue(all(dtype == bool for dtype in risk_mask.dtypes))
        self.assertFalse(risk_mask.isna().any().any())
        self.assertGreater(int(risk_mask.to_numpy().sum()), 0)

    @unittest.skipUnless(REAL_PRICE_MATRIX.is_file(), "processed price matrix not available")
    def test_no_session_is_fully_purged_by_the_gap_gate(self) -> None:
        prices_close = pd.read_parquet(REAL_PRICE_MATRIX)
        risk_mask = build_risk_mask(prices_close)

        # docx pitfall 3: a market-wide crash must never produce an all-False day.
        self.assertTrue(risk_mask.any(axis=1).all())

    @unittest.skipUnless(
        (PROJECT_ROOT / "data" / "processed" / "risk_mask.parquet").is_file(),
        "production risk mask not yet generated",
    )
    def test_production_risk_mask_integrity(self) -> None:
        """Verify the full 4-layer production risk mask against real prices."""
        prices = pd.read_parquet(REAL_PRICE_MATRIX)
        mask_path = PROJECT_ROOT / "data" / "processed" / "risk_mask.parquet"
        mask = pd.read_parquet(mask_path)

        self.assertEqual(mask.shape, prices.shape)
        self.assertTrue(mask.index.equals(prices.index))
        self.assertEqual(list(mask.columns), list(prices.columns))
        self.assertTrue(all(dtype == bool for dtype in mask.dtypes))
        self.assertFalse(mask.isna().any().any())

        # 確保四層過濾生效且保留合理流動性 (放行率介於 70% ~ 90% 之間)
        allowed_pct = mask.to_numpy().sum() / mask.size
        self.assertGreater(allowed_pct, 0.70)
        self.assertLess(allowed_pct, 0.90)
        self.assertTrue(mask.any(axis=1).all(), "No session should be 100% blocked")

if __name__ == "__main__":
    unittest.main()
