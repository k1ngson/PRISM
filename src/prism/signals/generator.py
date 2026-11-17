"""
PRISM Strategy - Composite Signal Generator
File: src/prism/signals/generator.py

Implementation of Section 2.2 (Revised per Phase 0 Empirical Revisions):
- 2-day rolling cumulative idiosyncratic residual: S_{i,t} = e_{i,t} + e_{i,t-1}
- Stock-specific rolling volatility normalization: Z_{i,t} = S_{i,t} / sigma_{e,i,t}
- Continuous volume multiplier: min(sqrt(AVR_{i,t}), 1.5)
- Microstructure noise floor filter (|S_{i,t}| >= 1.0%)
"""

from typing import Tuple, Optional
import numpy as np
import pandas as pd


class PrismSignalGenerator:
    """
    Constructs normalized, volume-augmented mean-reversion signals (Z-tilde).
    
    Parameters
    ----------
    accumulation_days : int, default=2
        Window for cumulative idiosyncratic residual (k=2).
    rolling_vol_lookback : int, default=60
        Lookback window for individual stock residual volatility (sigma_{e,i,t}).
    volume_multiplier_cap : float, default=1.5
        Upper ceiling for the square-root volume multiplier.
    min_cumulative_res_abs : float, default=0.010
        Minimum absolute 2-day residual threshold (1.0% noise floor).
    """

    def __init__(
        self,
        accumulation_days: int = 2,
        rolling_vol_lookback: int = 60,
        volume_multiplier_cap: float = 1.5,
        min_cumulative_res_abs: float = 0.010,
    ):
        self.accumulation_days = accumulation_days
        self.rolling_vol_lookback = rolling_vol_lookback
        self.volume_multiplier_cap = volume_multiplier_cap
        self.min_cumulative_res_abs = min_cumulative_res_abs

    def generate_signals(
        self,
        residuals: pd.DataFrame,
        volumes: pd.DataFrame,
        adv20: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Computes composite standardized signals Z_tilde from residual and volume data.

        Parameters
        ----------
        residuals : pd.DataFrame
            Shape (T, N), strictly out-of-sample idiosyncratic residuals output by OrthogonalResidualExtractor.
        volumes : pd.DataFrame
            Shape (T, N), raw daily share trading volume.
        adv20 : pd.DataFrame
            Shape (T, N), 20-day rolling average daily volume.

        Returns
        -------
        z_scores : pd.DataFrame
            Shape (T, N), final volume-augmented standardized scores Z_tilde_{i,t}.
        """
        common_index = residuals.index.intersection(volumes.index).intersection(adv20.index)
        common_columns = residuals.columns.intersection(volumes.columns).intersection(adv20.columns)
        
        res = residuals.loc[common_index, common_columns]
        vol = volumes.loc[common_index, common_columns]
        adv = adv20.loc[common_index, common_columns]

        # 1. 2-Day Rolling Cumulative Idiosyncratic Residual S_{i,t} = e_{i,t} + e_{i,t-1}
        cumulative_res = res.rolling(window=self.accumulation_days, min_periods=self.accumulation_days).sum()

        # 2. Time-Series Volatility Normalization over 60 trading days
        rolling_res_std = res.rolling(
            window=self.rolling_vol_lookback, 
            min_periods=self.rolling_vol_lookback
        ).std(ddof=1)

        safe_std = rolling_res_std.replace(0.0, np.nan)
        z_ts = cumulative_res / safe_std

        # 3. Continuous Volume Multiplier: min(sqrt(AVR), 1.5)
        safe_adv = adv.replace(0.0, np.nan)
        avr = vol / safe_adv
        vol_multiplier = np.sqrt(np.maximum(avr, 0.0)).clip(upper=self.volume_multiplier_cap)
        vol_multiplier = vol_multiplier.fillna(1.0)

        # 4. Composite Signal Calculation
        raw_z_tilde = z_ts * vol_multiplier

        # 5. Microstructure Noise Floor Filter
        # Only zero-out valid numerical signals; never overwrite warm-up NaNs with 0.0
        z_tilde = raw_z_tilde.copy()
        is_valid_num = raw_z_tilde.notna()
        is_sub_threshold = cumulative_res.abs() < self.min_cumulative_res_abs
        
        noise_to_zero = is_valid_num & is_sub_threshold
        z_tilde[noise_to_zero] = 0.0

        return z_tilde

    def get_candidate_pools(
        self,
        z_scores_row: pd.Series,
        n_candidates: int = 10,
    ) -> Tuple[pd.Index, pd.Index]:
        """
        Extracts raw extreme quantile candidates for a single trading day (Q1 & Q5).
        """
        valid_scores = z_scores_row.dropna()
        if len(valid_scores) < 2 * n_candidates:
            return pd.Index([]), pd.Index([])

        # Q1: Lowest Z scores (most oversold -> Long)
        long_pool = valid_scores.nsmallest(n_candidates).index
        # Q5: Highest Z scores (most overbought -> Short)
        short_pool = valid_scores.nlargest(n_candidates).index

        return long_pool, short_pool