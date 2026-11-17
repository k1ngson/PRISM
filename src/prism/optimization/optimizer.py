"""
PRISM Strategy - Convex Portfolio Optimizer
File: src/prism/optimization/optimizer.py

Implementation of Chapter 3: Single-Period Convex Quadratic Programming (QP).
Solves for optimal target portfolio weights w_t* incorporating:
- Ledoit-Wolf covariance shrinkage
- L1 turnover penalty (gamma = 2 bps) for sparsity
- Dollar-neutrality, Beta-neutrality, Sector caps, Gross leverage, and Single-stock caps
- Automatic fallback to all-cash protection mode on solver infeasibility
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import cvxpy as cp

try:
    from sklearn.covariance import LedoitWolf
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class PrismOptimizer:
    """
    Convex Quadratic Programming (QP) Portfolio Optimizer for PRISM.

    Parameters
    ----------
    risk_aversion : float, default=0.75
        Risk-aversion trade-off parameter lambda.
    turnover_penalty : float, default=0.0002
        L1 turnover penalty gamma (2 bps one-way transaction cost).
    single_stock_cap : float, default=0.05
        Maximum absolute weight allocated to any individual stock (5.0%).
    sector_cap : float, default=0.05
        Maximum net exposure allowed per GICS sector (5.0%).
    gross_leverage_max : float, default=1.00
        Maximum total gross portfolio leverage (100.0%).
    """

    def __init__(
        self,
        risk_aversion: float = 0.75,
        turnover_penalty: float = 0.0002,
        single_stock_cap: float = 0.05,
        sector_cap: float = 0.05,
        gross_leverage_max: float = 1.00,
    ):
        self.risk_aversion = risk_aversion
        self.turnover_penalty = turnover_penalty
        self.single_stock_cap = single_stock_cap
        self.sector_cap = sector_cap
        self.gross_leverage_max = gross_leverage_max

    def estimate_covariance(self, historical_residuals: np.ndarray) -> np.ndarray:
        """
        Computes shrinkage covariance matrix Sigma_t with positive semi-definite guarantee.
        """
        T_obs, N_assets = historical_residuals.shape

        if HAS_SKLEARN and T_obs >= 5:
            lw = LedoitWolf(assume_centered=True)
            Sigma = lw.fit(historical_residuals).covariance_
        else:
            # Fallback to standard sample covariance with diagonal shrinkage
            sample_cov = np.cov(historical_residuals, rowvar=False)
            if sample_cov.ndim == 0:
                sample_cov = np.array([[sample_cov]])
            diag_mean = np.trace(sample_cov) / N_assets if N_assets > 0 else 1.0
            Sigma = 0.8 * sample_cov + 0.2 * np.eye(N_assets) * diag_mean

        # Symmetrize
        Sigma = 0.5 * (Sigma + Sigma.T)

        # Numerical PSD adjustment for cvxpy quad_form
        eigvals = np.linalg.eigvalsh(Sigma)
        min_eig = np.min(eigvals)
        if min_eig < 1e-6:
            Sigma += np.eye(N_assets) * (1e-6 - min_eig)

        return Sigma

    def optimize_cross_section(
        self,
        z_scores: pd.Series,
        market_betas: pd.Series,
        historical_residuals: pd.DataFrame,
        stock_sector_map: Dict[str, str],
        prev_weights: Optional[pd.Series] = None,
        risk_mask: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Solves the single-period QP for a single trading day t (15:50 EST).

        Parameters
        ----------
        z_scores : pd.Series
            Cross-sectional Z_tilde scores for day t.
        market_betas : pd.Series
            Estimated market sensitivities beta_{i,m,t} for day t.
        historical_residuals : pd.DataFrame
            Historical idiosyncratic residuals over the lookback window (e.g. 60 days).
        stock_sector_map : Dict[str, str]
            Mapping of ticker to its sector identifier (e.g. {'AAPL': 'XLK'}).
        prev_weights : Optional[pd.Series]
            Previous portfolio weights w_{t-1}. Defaults to zero vector.
        risk_mask : Optional[pd.Series]
            Boolean mask for day t. True = eligible, False = hard purge (w_i = 0).

        Returns
        -------
        target_weights : pd.Series
            Optimal weight vector w_t* satisfying all constraints.
        """
        tickers = z_scores.index.tolist()
        N = len(tickers)

        if N == 0:
            return pd.Series(dtype=np.float64)

        # Align previous weights
        if prev_weights is not None:
            w_prev_arr = prev_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=np.float64)
        else:
            w_prev_arr = np.zeros(N, dtype=np.float64)

        # Align betas and Z-scores
        z_arr = z_scores.to_numpy(dtype=np.float64)
        beta_arr = market_betas.reindex(tickers).fillna(1.0).to_numpy(dtype=np.float64)

        # -------------------------------------------------------------
        # 1. 啟用 Q1 / Q5 極端分位數候選池 (徹底剔除 Q2~Q4 中間雜訊)
        # -------------------------------------------------------------
        valid_signal_mask = ~np.isnan(z_arr)
        if risk_mask is not None:
            aligned_risk = risk_mask.reindex(tickers).fillna(False).to_numpy(dtype=bool)
            eligible_pool = valid_signal_mask & aligned_risk
        else:
            eligible_pool = valid_signal_mask

        # Phase 0 & PRISM 規格書第 1.3 節：將年化換手率約束在 1200%~1800% 區間
        eligible_indices = np.where(eligible_pool)[0]
        candidate_mask = np.zeros(N, dtype=bool)

        if len(eligible_indices) >= 2:
            eligible_z = z_arr[eligible_indices]
            sorted_order = np.argsort(eligible_z)

            # 挑選最極端候選 (最多 2 檔多頭、2 檔空頭，維持高度聚焦)
            n_select = min(2, len(eligible_indices) // 2)
            q1_indices = eligible_indices[sorted_order[:n_select]]
            q5_indices = eligible_indices[sorted_order[-n_select:]]

            # 依據 TABLE 3 實證診斷：鎖定全截面 Alpha 峰值門檻 (|Z| >= 2.40)
            q1_valid = [idx for idx in q1_indices if z_arr[idx] <= -2.40]
            q5_valid = [idx for idx in q5_indices if z_arr[idx] >= 2.40]

            # 必須長短雙向皆有顯著失衡才成對建倉，確保市場中性
            if len(q1_valid) > 0 and len(q5_valid) > 0:
                candidate_mask[q1_valid] = True
                candidate_mask[q5_valid] = True

        # -------------------------------------------------------------
        # 2. 方案 2：量綱校準 (將無量綱 Z 映射為真實預期收益率 mu)
        # -------------------------------------------------------------
        # 估算每檔股票的日殘差波動率 sigma_e
        hist_res_aligned = historical_residuals.reindex(columns=tickers).fillna(0.0).to_numpy(dtype=np.float64)
        sigma_e = np.std(hist_res_aligned, axis=0, ddof=1)
        sigma_e = np.where(sigma_e < 1e-4, 0.012, sigma_e)

        # 預期均值回歸收益率 mu_i = - kappa * sigma_e * Z (kappa = 0.35 預期修復強度)
        # Oversold (Z < 0) -> mu > 0 (預期上漲); Overbought (Z > 0) -> mu < 0 (預期下跌)
        kappa = 0.35
        expected_returns = np.where(candidate_mask, -kappa * sigma_e * z_arr, 0.0)

        # Estimate Covariance Matrix Sigma_t
        Sigma = self.estimate_covariance(hist_res_aligned)

        # Group sectors into boolean masks
        unique_sectors = sorted(list(set(stock_sector_map.values())))
        sector_matrix = []
        for sec in unique_sectors:
            sec_mask = np.array([stock_sector_map.get(tk, "") == sec for tk in tickers], dtype=np.float64)
            if np.any(sec_mask):
                sector_matrix.append(sec_mask)

        # -------------------------------------------------------------
        # 3. cvxpy 目標函數構建 (量綱完全平衡)
        # -------------------------------------------------------------
        w = cp.Variable(N)

        # Maximize: w.T @ mu - 0.5 * lambda * w.T @ Sigma @ w - gamma * ||w - w_prev||_1
        # 等價於 Minimize: 0.5 * lambda * quad_form(w, Sigma) - (w @ mu) + gamma * norm1(w - w_prev)
        risk_term = 0.5 * self.risk_aversion * cp.quad_form(w, Sigma)
        alpha_term = - (w @ expected_returns)
        turnover_term = self.turnover_penalty * cp.norm1(w - w_prev_arr)

        objective = cp.Minimize(risk_term + alpha_term + turnover_term)

        constraints = [
            cp.abs(cp.sum(w)) <= 0.02,                      # Dollar Neutrality (容許 <= 2% 敞口)
            cp.abs(beta_arr @ w) <= 0.03,                   # Beta Neutrality (容許 <= 0.03 敞口)
            cp.norm1(w) <= self.gross_leverage_max,          # Gross Leverage Cap
            w >= -self.single_stock_cap,                    # Single Stock Lower Bound
            w <= self.single_stock_cap,                     # Single Stock Upper Bound
        ]

        # Sector Exposure Caps
        for sec_vec in sector_matrix:
            constraints.append(sec_vec @ w <= self.sector_cap)
            constraints.append(sec_vec @ w >= -self.sector_cap)

        # 非 Q1/Q5 候選池標的強制鎖定為 0 (徹底杜絕中間雜訊交易)
        non_candidate_indices = np.where(~candidate_mask)[0]
        if len(non_candidate_indices) > 0:
            constraints.append(w[non_candidate_indices] == 0.0)

        # Solve QP
        prob = cp.Problem(objective, constraints)

        # 優先選用內點法求解器 CLARABEL / ECOS (對 137 維度 + L1 懲罰 + 1e-4 共變異數矩陣極快且精確)
        installed_solvers = cp.installed_solvers()
        if "CLARABEL" in installed_solvers:
            solver = cp.CLARABEL
            solver_kwargs = {"verbose": False}
        elif "ECOS" in installed_solvers:
            solver = cp.ECOS
            solver_kwargs = {"verbose": False}
        else:
            solver = cp.OSQP
            solver_kwargs = {"verbose": False, "max_iter": 4000, "eps_abs": 1e-4, "eps_rel": 1e-4}

        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                prob.solve(solver=solver, warm_start=True, **solver_kwargs)

            if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and w.value is not None:
                optimal_w = np.array(w.value).flatten()
                # Zero-out precision residual noise (< 1e-5)
                optimal_w[np.abs(optimal_w) < 1e-5] = 0.0
                return pd.Series(optimal_w, index=tickers)
            else:
                # Degenerate Protection Mechanism: Return all-cash zero vector
                return pd.Series(0.0, index=tickers)
        except Exception:
            # Fallback to zero vector on numerical failure
            return pd.Series(0.0, index=tickers)

    def optimize_panel(
        self,
        z_scores_df: pd.DataFrame,
        market_betas_df: pd.DataFrame,
        residuals_df: pd.DataFrame,
        stock_sector_map: Dict[str, str],
        risk_mask_df: Optional[pd.DataFrame] = None,
        lookback_days: int = 60,
    ) -> pd.DataFrame:
        """
        Executes daily QP optimization sequentially over the full historical panel.
        """
        dates = z_scores_df.index
        tickers = z_scores_df.columns
        weights_panel = pd.DataFrame(0.0, index=dates, columns=tickers)

        prev_w = pd.Series(0.0, index=tickers)
        total_days = len(dates)

        for i, dt in enumerate(dates):
            if i < lookback_days:
                continue

            if i % 200 == 0 or i == total_days - 1:
                print(f"     -> Optimizing day {i:4d}/{total_days} ({dt.strftime('%Y-%m-%d')})...")

            z_row = z_scores_df.loc[dt]
            beta_row = market_betas_df.loc[dt]
            res_slice = residuals_df.iloc[i - lookback_days:i]
            r_mask_row = risk_mask_df.loc[dt] if risk_mask_df is not None else None

            opt_w = self.optimize_cross_section(
                z_scores=z_row,
                market_betas=beta_row,
                historical_residuals=res_slice,
                stock_sector_map=stock_sector_map,
                prev_weights=prev_w,
                risk_mask=r_mask_row,
            )

            weights_panel.loc[dt] = opt_w
            prev_w = opt_w

        return weights_panel