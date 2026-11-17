"""
PRISM Strategy - Orthogonal Residual Extraction Engine
File: src/prism/signals/orthogonal.py

Implementation of Section 2.1: Two-Step EWMA WLS Residual Extraction.
Decomposes daily stock returns into market beta, pure sector factor, 
and idiosyncratic residual returns with zero look-ahead bias.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd


class OrthogonalResidualExtractor:
    """
    Two-Step EWMA Weighted Least Squares (WLS) Orthogonalization Pipeline.
    
    Parameters
    ----------
    lookback_days : int, default=60
        Rolling regression lookback window (L_reg).
    ewma_half_life : int, default=30
        Exponential decay half-life in trading days (H).
    ridge_penalty : float, default=1e-6
        Tikhonov L2 regularization added to the normal equation inversion.
    """

    def __init__(
        self,
        lookback_days: int = 60,
        ewma_half_life: int = 30,
        ridge_penalty: float = 1e-6,
    ):
        self.lookback_days = lookback_days
        self.ewma_half_life = ewma_half_life
        self.ridge_penalty = ridge_penalty
        self.decay_factor = 0.5 ** (1.0 / self.ewma_half_life)
        
        # Precompute normalized EWMA weight kernel (size: L_reg,)
        # Window points from tau = t - L_reg (oldest) to tau = t - 1 (newest)
        # Weight for lag: w_tau = lambda^(t - 1 - tau)
        lags = np.arange(self.lookback_days - 1, -1, -1)  # [59, 58, ..., 0]
        self._weights = self.decay_factor ** lags

    def extract_residuals(
        self,
        stock_returns: pd.DataFrame,
        market_returns: pd.Series,
        sector_returns: pd.DataFrame,
        stock_sector_map: Dict[str, str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Executes the two-step rolling WLS regression over the historical panel.

        Parameters
        ----------
        stock_returns : pd.DataFrame
            Shape (T, N), daily close-to-close returns of S&P 100 candidate stocks.
            Index must be pd.DatetimeIndex, Columns are tickers.
        market_returns : pd.Series
            Shape (T,), daily close-to-close returns of market benchmark (SPY).
            Index must be identical to stock_returns.
        sector_returns : pd.DataFrame
            Shape (T, K), daily close-to-close returns of the 11 GICS sector ETFs.
            Index must be identical to stock_returns.
        stock_sector_map : Dict[str, str]
            Mapping from ticker string to its corresponding sector ETF symbol.
            Example: {'AAPL': 'XLK', 'JPM': 'XLF', ...}

        Returns
        -------
        residuals : pd.DataFrame
            Shape (T, N), strictly out-of-sample idiosyncratic residuals epsilon_{i,t}.
        market_betas : pd.DataFrame
            Shape (T, N), rolling market exposure beta_{i,m,t} (for QP beta-neutrality).
        """
        # 1. Alignment and validation
        common_index = stock_returns.index.intersection(market_returns.index).intersection(sector_returns.index)
        if len(common_index) < self.lookback_days + 1:
            raise ValueError(
                f"Insufficient sample length ({len(common_index)}). "
                f"Requires at least lookback_days + 1 ({self.lookback_days + 1}) observations."
            )

        stocks_df = stock_returns.loc[common_index]
        mkt_series = market_returns.loc[common_index]
        sec_df = sector_returns.loc[common_index]

        dates = common_index
        T_len = len(dates)
        tickers = stocks_df.columns.tolist()
        N_len = len(tickers)

        # Output containers
        residuals_arr = np.full((T_len, N_len), np.nan, dtype=np.float64)
        market_betas_arr = np.full((T_len, N_len), np.nan, dtype=np.float64)

        # Pre-group stocks by sector for vectorized regression execution
        sector_to_stocks: Dict[str, list] = {}
        for ticker in tickers:
            sec = stock_sector_map.get(ticker)
            if sec and sec in sec_df.columns:
                sector_to_stocks.setdefault(sec, []).append(ticker)
            else:
                # Fallback to first sector ETF if ticker mapping is unassigned
                fallback_sec = sec_df.columns[0]
                sector_to_stocks.setdefault(fallback_sec, []).append(ticker)

        ticker_to_idx = {ticker: idx for idx, ticker in enumerate(tickers)}
        W = self._weights  # (L_reg,)

        # 2. Rolling Estimation Loop (Starts from index L_reg)
        # For evaluation date t, historical fitting window is [t - L_reg, t - 1]
        for t_idx in range(self.lookback_days, T_len):
            hist_slice = slice(t_idx - self.lookback_days, t_idx)

            # --- Market & Sector Return Data ---
            R_m_hist = mkt_series.iloc[hist_slice].to_numpy(dtype=np.float64)  # (L_reg,)
            R_m_curr = float(mkt_series.iloc[t_idx])                           # Scalar (Day t)

            # Construct Market Design Matrix: X_m = [1, R_m] (L_reg, 2)
            X_m = np.column_stack([np.ones(self.lookback_days), R_m_hist])
            X_m_weighted = X_m * W[:, None]  # W_t @ X_m
            
            # Solve Stage 1: All sector regressions on SPY simultaneously
            # Normal equation: (X_m^T W X_m + lambda I)
            XtWX_m = X_m.T @ X_m_weighted
            if self.ridge_penalty > 0:
                XtWX_m += np.eye(2) * self.ridge_penalty
            
            inv_XtWX_m = np.linalg.pinv(XtWX_m)
            inv_XtWX_m_XtW = inv_XtWX_m @ X_m_weighted.T  # (2, L_reg)

            # R_ind_hist for all sectors: (L_reg, K)
            R_sec_hist = sec_df.iloc[hist_slice].to_numpy(dtype=np.float64)
            # Sector parameters: (2, K) -> Row 0: c_ind, Row 1: gamma_ind
            sec_params = inv_XtWX_m_XtW @ R_sec_hist
            
            # Fitted historical sector values and pure sector residuals: (L_reg, K)
            sec_fitted_hist = X_m @ sec_params
            R_sec_orth_hist = R_sec_hist - sec_fitted_hist

            # Current day t sector orthogonal returns: (K,)
            R_sec_curr = sec_df.iloc[t_idx].to_numpy(dtype=np.float64)
            R_sec_orth_curr = R_sec_curr - (sec_params[0, :] + sec_params[1, :] * R_m_curr)

            sec_col_to_idx = {col: i for i, col in enumerate(sec_df.columns)}

            # --- Stage 2: Dual Orthogonal Decomposition per Sector Group ---
            for sec_name, group_tickers in sector_to_stocks.items():
                k_idx = sec_col_to_idx[sec_name]
                r_sec_orth_k_hist = R_sec_orth_hist[:, k_idx]     # (L_reg,)
                r_sec_orth_k_curr = R_sec_orth_curr[k_idx]        # Scalar

                # Single-stock design matrix: X_k = [1, R_m, R_ind_orth] (L_reg, 3)
                X_k = np.column_stack([np.ones(self.lookback_days), R_m_hist, r_sec_orth_k_hist])
                X_k_weighted = X_k * W[:, None]  # W_t @ X_k

                XtWX_k = X_k.T @ X_k_weighted
                if self.ridge_penalty > 0:
                    XtWX_k += np.eye(3) * self.ridge_penalty

                inv_XtWX_k = np.linalg.pinv(XtWX_k)
                inv_XtWX_k_XtW = inv_XtWX_k @ X_k_weighted.T  # (3, L_reg)

                # Group stock historical returns: (L_reg, N_k)
                group_indices = [ticker_to_idx[tk] for tk in group_tickers]
                Y_group_hist = stocks_df.iloc[hist_slice, group_indices].to_numpy(dtype=np.float64)

                # Stock parameters: (3, N_k)
                # Row 0: alpha_i, Row 1: beta_m_i, Row 2: beta_ind_i
                stock_params = inv_XtWX_k_XtW @ Y_group_hist

                # Current Day t out-of-sample realization: (N_k,)
                Y_group_curr = stocks_df.iloc[t_idx, group_indices].to_numpy(dtype=np.float64)

                # Predicted return based strictly on t-1 parameters
                # y_pred = alpha + beta_m * R_m_curr + beta_ind * R_sec_orth_curr
                y_pred = (
                    stock_params[0, :]
                    + stock_params[1, :] * R_m_curr
                    + stock_params[2, :] * r_sec_orth_k_curr
                )

                # Out-of-sample idiosyncratic residual epsilon_{i,t}
                eps_curr = Y_group_curr - y_pred

                # Store into preallocated matrices
                residuals_arr[t_idx, group_indices] = eps_curr
                market_betas_arr[t_idx, group_indices] = stock_params[1, :]

        residuals_df = pd.DataFrame(residuals_arr, index=dates, columns=tickers)
        market_betas_df = pd.DataFrame(market_betas_arr, index=dates, columns=tickers)

        return residuals_df, market_betas_df