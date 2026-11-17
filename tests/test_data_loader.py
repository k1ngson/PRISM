"""
PRISM Quantitative Strategy: Data Loader & Preprocessor Test Suite
File Path: tests/test_data_loader.py

Description:
    Production-grade unit and integration tests verifying:
      1. Universe configuration and historical reconstitution registry validity.
      2. Strict adherence to PRISM Universal DataFrame Contract (shapes, dtypes, DatetimeIndex).
      3. Anti-lookahead bias guarantees (returns_close, returns_overnight, ADV20, forward-fill).
      4. Point-in-Time (PIT) universe mask boundary conditions (zero survivorship bias).
      5. Forward-fill price propagation and zero volume on halts/suspensions.

Usage:
    python -m unittest tests/test_data_loader.py
    or:
    pytest tests/test_data_loader.py -v
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Ensure 'src' is accessible on sys.path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prism.data.loader import DataLoader, UniverseConfig
from prism.data.preprocessor import DataPreprocessor


class TestUniverseConfigAndReconstitution(unittest.TestCase):
    """Test suite for configuration loading, event parsing, and super-universe metadata."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = Path("configs/universe_config.yaml")
        cls.reconstitution_path = Path("data/raw/reconstitution_events.csv")
        cls.loader = DataLoader(config_path=cls.config_path)

    def test_config_file_exists_and_parses(self) -> None:
        """Verify universe_config.yaml exists and parses benchmarks and sector ETFs."""
        self.assertTrue(self.config_path.exists(), f"Missing config at {self.config_path}")
        cfg = self.loader.config

        self.assertEqual(cfg.market_proxy, "SPY")
        self.assertEqual(cfg.volatility_proxy, "^VIX")
        self.assertGreaterEqual(len(cfg.sector_etfs), 11)

        expected_etfs = {
            "XLK", "XLF", "XLV", "XLY", "XLP",
            "XLC", "XLI", "XLE", "XLU", "XLB", "XLRE",
        }
        self.assertTrue(
            expected_etfs.issubset(set(cfg.sector_etfs)),
            f"Missing sector ETFs. Found: {cfg.sector_etfs}",
        )

    def test_reconstitution_events_schema_and_integrity(self) -> None:
        """Verify reconstitution_events.csv adheres to required schema and chronological order."""
        self.assertTrue(
            self.reconstitution_path.exists(),
            f"Missing reconstitution events at {self.reconstitution_path}",
        )
        df_events = self.loader.load_reconstitution_events()

        required_cols = {"ticker", "in_date", "out_date"}
        self.assertTrue(required_cols.issubset(set(df_events.columns)))

        # Assert chronological integrity: in_date <= out_date
        invalid_dates = df_events[df_events["in_date"] > df_events["out_date"]]
        self.assertTrue(
            invalid_dates.empty,
            f"Found reconstitution events where in_date > out_date:\n{invalid_dates}",
        )

    def test_super_universe_coverage(self) -> None:
        """Verify super universe has required constituent count (115-138) to eliminate survivorship bias."""
        super_tickers = self.loader.get_super_universe_tickers()
        self.assertGreaterEqual(
            len(super_tickers),
            115,
            f"Expected at least 115 super universe tickers, found {len(super_tickers)}",
        )

        # Check key corporate actions & historical constituents are present
        historical_cases = ["TWX", "TWTR", "SIVB", "FRC", "ATVI", "PLTR", "MRNA", "CEG"]
        for ticker in historical_cases:
            self.assertIn(
                ticker,
                super_tickers,
                f"Historical constituent '{ticker}' must be in super universe.",
            )

    def test_ticker_sanitization_and_restoration(self) -> None:
        """Verify ticker symbol sanitization for Yahoo Finance and internal round-trip."""
        self.assertEqual(DataLoader._sanitize_ticker_for_yfinance("BRK.B"), "BRK-B")
        self.assertEqual(DataLoader._sanitize_ticker_for_yfinance("AAPL"), "AAPL")
        self.assertEqual(DataLoader._restore_ticker_from_yfinance("BRK-B"), "BRK.B")


class TestAntiLookaheadAndCalculations(unittest.TestCase):
    """
    Test suite for mathematical definitions and strict anti-lookahead compliance:
      - Close-to-Close returns
      - Overnight returns (Close-to-Open with prior close denominator)
      - ADV20 rolling average volume
      - Forward-fill price propagation and zero volume on halts
    """

    def setUp(self) -> None:
        self.dates = pd.date_range("2021-01-01", periods=25, freq="B")
        self.tickers = ["TEST_A", "TEST_B"]
        self.preprocessor = DataPreprocessor(config_path="configs/universe_config.yaml")

    def _create_synthetic_equities(
        self,
        close_data: np.ndarray,
        adj_close_data: np.ndarray,
        open_data: np.ndarray,
        volume_data: np.ndarray,
        dates: Optional[pd.DatetimeIndex] = None,
    ) -> pd.DataFrame:
        """Helper to create a multi-index raw equities DataFrame with custom dates."""
        target_dates = self.dates if dates is None else dates
        tuples = []
        data_blocks = []

        fields = [
            ("Close", close_data),
            ("Adj Close", adj_close_data),
            ("Open", open_data),
            ("Volume", volume_data),
        ]
        for field, arr in fields:
            for t_idx, ticker in enumerate(self.tickers):
                tuples.append((field, ticker))
                data_blocks.append(arr[:, t_idx])

        cols = pd.MultiIndex.from_tuples(tuples, names=["Attributes", "Ticker"])
        df = pd.DataFrame(np.column_stack(data_blocks), index=target_dates, columns=cols)
        return df

    def test_returns_close_formula_and_causality(self) -> None:
        """Verify R_{i,t}^{close} = Close_{i,t} / Close_{i,t-1} - 1 with NaN at t=0."""
        n_days = len(self.dates)
        close_vals = np.linspace(100.0, 150.0, n_days)[:, None].repeat(2, axis=1)
        open_vals = close_vals * 0.99
        vol_vals = np.full((n_days, 2), 1_000_000.0)

        raw_df = self._create_synthetic_equities(close_vals, close_vals, open_vals, vol_vals)
        res = self.preprocessor.process_equities(raw_df, self.dates, self.tickers)
        _, _, _, returns_close, _, _ = res

        # Day 0 must be NaN (no prior day available)
        self.assertTrue(np.isnan(returns_close.iloc[0, 0]))

        # Check exact ratio for day 1
        expected_ret_1 = close_vals[1, 0] / close_vals[0, 0] - 1.0
        self.assertAlmostEqual(returns_close.iloc[1, 0], expected_ret_1, places=7)

    def test_returns_overnight_strict_anti_lookahead(self) -> None:
        """
        Verify R_{i,t}^{overnight} = Open_{i,t} / Close_{i,t-1} - 1.
        CRITICAL: Ensure denominator is strictly Close_{t-1}, never Close_{t}.
        """
        n_days = len(self.dates)
        # Day 0: Close = 100
        # Day 1: Open = 102, Close = 120 (large intraday jump)
        close_vals = np.ones((n_days, 2)) * 100.0
        close_vals[1, 0] = 120.0
        adj_close_vals = close_vals.copy()

        open_vals = np.ones((n_days, 2)) * 100.0
        open_vals[1, 0] = 102.0  # +2% overnight gap on Day 1
        vol_vals = np.full((n_days, 2), 1_000_000.0)

        raw_df = self._create_synthetic_equities(close_vals, adj_close_vals, open_vals, vol_vals)
        res = self.preprocessor.process_equities(raw_df, self.dates, self.tickers)
        _, _, _, _, returns_overnight, _ = res

        # Expected overnight return on Day 1: 102 / 100 - 1 = +0.02 (+2%)
        # If lookahead occurred using Day 1 Close: 102 / 120 - 1 = -15%
        self.assertAlmostEqual(returns_overnight.iloc[1, 0], 0.02, places=6)

        # Perturb Day 1 Close (future relative to morning open): overnight return MUST NOT change
        close_vals_perturbed = close_vals.copy()
        close_vals_perturbed[1, 0] = 200.0
        raw_df_perturbed = self._create_synthetic_equities(
            close_vals_perturbed, close_vals_perturbed, open_vals, vol_vals
        )
        res_perturbed = self.preprocessor.process_equities(raw_df_perturbed, self.dates, self.tickers)
        _, _, _, _, returns_overnight_perturbed, _ = res_perturbed

        self.assertAlmostEqual(
            returns_overnight.iloc[1, 0],
            returns_overnight_perturbed.iloc[1, 0],
            places=7,
            msg="Overnight return must be strictly invariant to same-day closing price changes!",
        )

    def test_adv20_rolling_window_and_no_forward_leak(self) -> None:
        """
        Verify ADV20:
          - Days 0 to 18 (first 19 trading days) must be NaN.
          - Day 19 must equal the exact arithmetic average of days 0 through 19.
          - Modifying future volume (day 24) must NOT affect ADV20 at day 19.
        """
        n_days = len(self.dates)  # 25 days
        close_vals = np.full((n_days, 2), 100.0)
        open_vals = np.full((n_days, 2), 100.0)
        vol_vals = np.linspace(100_000.0, 340_000.0, n_days)[:, None].repeat(2, axis=1)

        raw_df = self._create_synthetic_equities(close_vals, close_vals, open_vals, vol_vals)
        res = self.preprocessor.process_equities(raw_df, self.dates, self.tickers)
        _, _, _, _, _, adv20 = res

        for day_idx in range(19):
            self.assertTrue(
                np.isnan(adv20.iloc[day_idx, 0]),
                f"Day {day_idx} should be NaN for ADV20, got {adv20.iloc[day_idx, 0]}",
            )

        self.assertFalse(np.isnan(adv20.iloc[19, 0]))
        expected_adv20_day19 = np.mean(vol_vals[:20, 0])
        self.assertAlmostEqual(adv20.iloc[19, 0], expected_adv20_day19, places=6)

        # Mutate day 24 volume (future date)
        vol_vals_mutated = vol_vals.copy()
        vol_vals_mutated[24, 0] = 999_999_999.0
        raw_df_mutated = self._create_synthetic_equities(close_vals, close_vals, open_vals, vol_vals_mutated)
        res_mutated = self.preprocessor.process_equities(raw_df_mutated, self.dates, self.tickers)
        _, _, _, _, _, adv20_mutated = res_mutated

        self.assertEqual(
            adv20.iloc[19, 0],
            adv20_mutated.iloc[19, 0],
            msg="Future volume at day 24 leaked backwards into day 19 ADV20!",
        )

    def test_halt_and_suspension_handling_forward_fill_only(self) -> None:
        """
        Verify Rule 3.2:
          - Suspended stock prices forward-fill from previous close.
          - Suspended volume fills with 0.0.
          - Back-filling is strictly forbidden.
        """
        n_days = 5
        dates = self.dates[:n_days]
        close_vals = np.array([
            [100.0, 50.0],
            [105.0, 50.0],
            [np.nan, 50.0],
            [np.nan, 50.0],
            [110.0, 50.0],
        ])
        open_vals = np.array([
            [100.0, 50.0],
            [104.0, 50.0],
            [np.nan, 50.0],
            [np.nan, 50.0],
            [109.0, 50.0],
        ])
        vol_vals = np.array([
            [1_000_000.0, 500_000.0],
            [1_200_000.0, 500_000.0],
            [np.nan, 500_000.0],
            [np.nan, 500_000.0],
            [800_000.0, 500_000.0],
        ])

        raw_df = self._create_synthetic_equities(
            close_vals, close_vals, open_vals, vol_vals, dates=dates
        )
        res = self.preprocessor.process_equities(raw_df, dates, self.tickers)
        clean_close, clean_open, clean_volume, returns_close, returns_overnight, _ = res

        # On halted days (Day 2 and 3), Close must be forward-filled from Day 1 (105.0)
        self.assertEqual(clean_close.loc[dates[2], "TEST_A"], 105.0)
        self.assertEqual(clean_close.loc[dates[3], "TEST_A"], 105.0)

        # Clean Volume must be filled with 0.0
        self.assertEqual(clean_volume.loc[dates[2], "TEST_A"], 0.0)
        self.assertEqual(clean_volume.loc[dates[3], "TEST_A"], 0.0)

        # Returns on halted days must be exactly 0.0
        self.assertEqual(returns_close.loc[dates[2], "TEST_A"], 0.0)
        self.assertEqual(returns_close.loc[dates[3], "TEST_A"], 0.0)
        self.assertEqual(returns_overnight.loc[dates[2], "TEST_A"], 0.0)
        self.assertEqual(returns_overnight.loc[dates[3], "TEST_A"], 0.0)


class TestPITUniverseMask(unittest.TestCase):
    """Test suite verifying Point-in-Time (PIT) constituent mask accuracy and boundary conditions."""

    def test_pit_mask_boundary_inclusions_and_exclusions(self) -> None:
        """
        Verify that stocks are active (True) strictly within [in_date, out_date],
        and inactive (False) before in_date and after out_date.
        """
        temp_dir = tempfile.mkdtemp()
        try:
            reconstitution_csv = Path(temp_dir) / "reconstitution_events.csv"
            events_csv_content = (
                "ticker,in_date,out_date\n"
                "STOCK_EVERGREEN,2020-01-01,2099-12-31\n"
                "STOCK_DELISTED,2020-01-01,2021-01-05\n"
                "STOCK_NEWBIE,2021-01-06,2099-12-31\n"
            )
            with open(reconstitution_csv, "w", encoding="utf-8") as f:
                f.write(events_csv_content)

            config_yaml = Path(temp_dir) / "universe_config.yaml"
            yaml_content = f"""version: "1.0.0"
benchmarks:
  market_proxy:
    ticker: "SPY"
  volatility_proxy:
    ticker: "^VIX"
sectors:
  XLK:
    etf_ticker: "XLK"
universe_settings:
  reconstitution_events_path: "{reconstitution_csv}"
  raw_data_dir: "{temp_dir}/raw"
  processed_data_dir: "{temp_dir}/processed"
  burn_in_days: 60
ticker_sector_mapping:
  STOCK_EVERGREEN: "XLK"
  STOCK_DELISTED: "XLK"
  STOCK_NEWBIE: "XLK"
"""
            with open(config_yaml, "w", encoding="utf-8") as f:
                f.write(yaml_content)

            preprocessor = DataPreprocessor(config_path=config_yaml)
            calendar = pd.date_range("2021-01-04", "2021-01-08", freq="B")
            # 2021-01-04 (Mon), 05 (Tue), 06 (Wed), 07 (Thu), 08 (Fri)
            super_tickers = ["STOCK_EVERGREEN", "STOCK_DELISTED", "STOCK_NEWBIE"]

            mask = preprocessor.generate_pit_universe_mask(calendar, super_tickers)

            # Contract verification
            self.assertEqual(mask.dtypes["STOCK_EVERGREEN"], bool)
            self.assertEqual(mask.shape, (5, 3))

            # Evergreen stock: True across all 5 trading days
            self.assertTrue(mask["STOCK_EVERGREEN"].all())

            # Delisted stock: True on Mon (04) & Tue (05), False on Wed (06), Thu (07), Fri (08)
            self.assertTrue(mask.loc[pd.Timestamp("2021-01-04"), "STOCK_DELISTED"])
            self.assertTrue(mask.loc[pd.Timestamp("2021-01-05"), "STOCK_DELISTED"])
            self.assertFalse(mask.loc[pd.Timestamp("2021-01-06"), "STOCK_DELISTED"])
            self.assertFalse(mask.loc[pd.Timestamp("2021-01-07"), "STOCK_DELISTED"])
            self.assertFalse(mask.loc[pd.Timestamp("2021-01-08"), "STOCK_DELISTED"])

            # New constituent stock: False on Mon (04) & Tue (05), True on Wed (06), Thu (07), Fri (08)
            self.assertFalse(mask.loc[pd.Timestamp("2021-01-04"), "STOCK_NEWBIE"])
            self.assertFalse(mask.loc[pd.Timestamp("2021-01-05"), "STOCK_NEWBIE"])
            self.assertTrue(mask.loc[pd.Timestamp("2021-01-06"), "STOCK_NEWBIE"])
            self.assertTrue(mask.loc[pd.Timestamp("2021-01-07"), "STOCK_NEWBIE"])
            self.assertTrue(mask.loc[pd.Timestamp("2021-01-08"), "STOCK_NEWBIE"])

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestUniversalDataFrameContract(unittest.TestCase):
    """Test suite validating strict adherence to the PRISM Universal DataFrame Contract."""

    def setUp(self) -> None:
        self.preprocessor = DataPreprocessor(config_path="configs/universe_config.yaml")
        self.calendar = pd.date_range("2021-01-01", periods=10, freq="B")
        self.tickers = ["AAPL", "MSFT"]

    def test_contract_validator_accepts_valid_matrix(self) -> None:
        """Verify validator accepts compliant 2D matrix."""
        df_valid = pd.DataFrame(
            np.ones((10, 2), dtype=np.float64),
            index=self.calendar,
            columns=pd.Index(self.tickers, dtype=str),
        )
        self.preprocessor.validate_processed_matrix(
            name="test_valid",
            df=df_valid,
            expected_index=self.calendar,
            expected_cols=self.tickers,
            expected_dtype=np.float64,
        )

    def test_contract_validator_rejects_non_datetime_index(self) -> None:
        """Verify validator raises TypeError if index is not pd.DatetimeIndex."""
        df_invalid = pd.DataFrame(
            np.ones((10, 2)),
            index=list(range(10)),
            columns=self.tickers,
        )
        with self.assertRaises(TypeError):
            self.preprocessor.validate_processed_matrix(
                name="test_bad_index",
                df=df_invalid,
                expected_index=self.calendar,
            )

    def test_contract_validator_rejects_non_monotonic_index(self) -> None:
        """Verify validator raises ValueError if dates are not strictly ascending."""
        shuffled_calendar = list(self.calendar)
        shuffled_calendar[0], shuffled_calendar[1] = shuffled_calendar[1], shuffled_calendar[0]
        df_invalid = pd.DataFrame(
            np.ones((10, 2)),
            index=pd.DatetimeIndex(shuffled_calendar),
            columns=self.tickers,
        )
        with self.assertRaises(ValueError):
            self.preprocessor.validate_processed_matrix(
                name="test_shuffled_index",
                df=df_invalid,
                expected_index=self.calendar,
            )

    def test_contract_validator_rejects_duplicate_dates(self) -> None:
        """Verify validator raises ValueError if duplicate dates exist."""
        dup_calendar = list(self.calendar)
        dup_calendar[1] = dup_calendar[0]
        df_invalid = pd.DataFrame(
            np.ones((10, 2)),
            index=pd.DatetimeIndex(dup_calendar),
            columns=self.tickers,
        )
        with self.assertRaises(ValueError):
            self.preprocessor.validate_processed_matrix(
                name="test_duplicate_dates",
                df=df_invalid,
                expected_index=self.calendar,
            )

    def test_contract_validator_rejects_multiindex_columns(self) -> None:
        """Verify validator raises TypeError if columns are MultiIndex."""
        multi_cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "MSFT")])
        df_invalid = pd.DataFrame(
            np.ones((10, 2)),
            index=self.calendar,
            columns=multi_cols,
        )
        with self.assertRaises(TypeError):
            self.preprocessor.validate_processed_matrix(
                name="test_multiindex_cols",
                df=df_invalid,
                expected_index=self.calendar,
            )

    def test_contract_validator_rejects_incorrect_dtype(self) -> None:
        """Verify validator raises TypeError if dtype does not match expected_dtype."""
        df_int = pd.DataFrame(
            np.ones((10, 2), dtype=np.int32),
            index=self.calendar,
            columns=self.tickers,
        )
        with self.assertRaises(TypeError):
            self.preprocessor.validate_processed_matrix(
                name="test_wrong_dtype",
                df=df_int,
                expected_index=self.calendar,
                expected_dtype=np.float64,
            )


if __name__ == "__main__":
    unittest.main()
