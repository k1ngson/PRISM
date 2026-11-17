"""
PRISM Strategy - Performance Metrics, Statistical Validation & Stress Testing
File: src/prism/analytics/metrics.py

Implementation of Production Evaluation & Chapter 5 Statistical Verification:
1. Portfolio Account Performance (CAGR, Sharpe, Sortino, Calmar, MDD, Turnover, Frictions)
2. Section 5.1: Deflated Sharpe Ratio (DSR) & Haircut Sharpe (Bailey & Lopez de Prado)
3. Section 5.1: Combinatorial Purged Cross-Validation (CPCV) with 3-Day Embargo Window
4. Section 5.1: Point-in-Time (PIT) Universe Compliance Auditor
5. Section 5.2: Stationary Block Bootstrap Monte Carlo (B=5 trades, N_sim=10,000 paths)
6. Section 2.5: Dual-Track Pre-Trade Factor Diagnostics (Q1-Q5 Spread & Conditional Rank IC)
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class BootstrapMCResult:
    """Results from Section 5.2 Block Bootstrap Monte Carlo Stress Test."""
    n_simulations: int
    block_length: int
    n_trades_per_path: int
    mdd_95_confidence: float          # 95th percentile worst-case drawdown
    mdd_99_confidence: float          # 99th percentile worst-case drawdown
    median_simulated_mdd: float
    underwater_95_trades: float       # 95th percentile longest underwater period (in trades)
    underwater_99_trades: float       # 99th percentile longest underwater period (in trades)
    simulated_terminal_navs: np.ndarray
    simulated_max_drawdowns: np.ndarray


class PrismAnalyticsEngine:
    """
    Production Analytics, Statistical Verification, and Risk Auditing Engine for PRISM.

    Parameters
    ----------
    trading_days_per_year : int, default=252
        Annualization factor for daily return series.
    cpcv_embargo_days : int, default=3
        Mandatory embargo window (in trading days) inserted after each test fold in CPCV.
    cpcv_purge_days : int, default=2
        Purge window before each test fold to prevent 2-day signal/holding overlap leakage.
    """

    def __init__(
        self,
        trading_days_per_year: int = 252,
        cpcv_embargo_days: int = 3,
        cpcv_purge_days: int = 2,
    ):
        self.ann_factor = int(trading_days_per_year)
        self.cpcv_embargo_days = int(cpcv_embargo_days)
        self.cpcv_purge_days = int(cpcv_purge_days)

    # =========================================================================
    # 1. Portfolio Strategy Performance Metrics
    # =========================================================================
    def compute_portfolio_metrics(
        self,
        daily_ledger: pd.DataFrame,
        closed_trades: pd.DataFrame,
        trade_fills: Optional[pd.DataFrame] = None,
        n_trials: int = 10,
        trials_sr_variance: float = 0.25,
    ) -> Dict[str, float]:
        """
        Computes comprehensive account-level performance, trade stats, friction drag, and DSR.
        """
        if daily_ledger.empty:
            raise ValueError("daily_ledger cannot be empty.")

        rets = daily_ledger["daily_return"].dropna().to_numpy(dtype=np.float64)
        navs = daily_ledger["nav"].to_numpy(dtype=np.float64)
        T_days = len(rets)

        # Return & Volatility
        total_ret = (navs[-1] / navs[0]) - 1.0 if navs[0] > 0 else 0.0
        years = max(T_days / float(self.ann_factor), 1.0 / float(self.ann_factor))
        cagr = (navs[-1] / navs[0]) ** (1.0 / years) - 1.0 if (navs[0] > 0 and navs[-1] > 0) else 0.0

        daily_mean = float(np.mean(rets)) if T_days > 0 else 0.0
        daily_std = float(np.std(rets, ddof=1)) if T_days > 1 else 0.0
        ann_vol = daily_std * np.sqrt(self.ann_factor)

        # Standard Sharpe & Sortino (0% risk-free benchmark for dollar-neutral self-financing book)
        sharpe = (daily_mean / daily_std) * np.sqrt(self.ann_factor) if daily_std > 1e-12 else 0.0
        downside_rets = rets[rets < 0.0]
        downside_std = float(np.std(downside_rets, ddof=1)) * np.sqrt(self.ann_factor) if len(downside_rets) > 1 else 0.0
        sortino = (daily_mean * self.ann_factor) / downside_std if downside_std > 1e-12 else 0.0

        # Drawdown & Longest Underwater Period
        running_max = np.maximum.accumulate(navs)
        drawdowns = 1.0 - (navs / np.maximum(running_max, 1e-12))
        max_dd = float(np.max(drawdowns))
        calmar = cagr / max_dd if max_dd > 1e-12 else 0.0
        longest_underwater_days = self._compute_longest_underwater(navs)

        # Section 5.1: Deflated Sharpe Ratio (DSR) & Haircut Sharpe
        dsr_prob, haircut_sr = self.compute_deflated_sharpe_ratio(
            daily_returns=rets,
            n_trials=n_trials,
            trials_sr_variance=trials_sr_variance,
        )

        # Trade-Level Statistics
        n_trades = len(closed_trades)
        if n_trades > 0 and "net_return" in closed_trades.columns:
            t_rets = closed_trades["net_return"].to_numpy(dtype=np.float64)
            wins = t_rets[t_rets > 0.0]
            losses = t_rets[t_rets <= 0.0]
            win_rate = float(len(wins)) / float(n_trades)
            avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
            avg_loss = float(abs(np.mean(losses))) if len(losses) > 0 else 0.0
            profit_loss_ratio = avg_win / avg_loss if avg_loss > 1e-12 else 0.0
            avg_holding_days = float(closed_trades["days_held"].mean())

            reasons = closed_trades["exit_reason"].value_counts(normalize=True).to_dict()
            t1_moo_ratio = float(reasons.get("T1_MOO_PROFIT_TAKE", 0.0))
            t2_moo_ratio = float(reasons.get("T2_MOO_LIQUIDATION", 0.0))
            stop_ratio = float(
                reasons.get("EMERGENCY_3.5SIGMA_STOP", 0.0)
                + reasons.get("T2_MOC_HARD_DEADLINE", 0.0)
            )
        else:
            win_rate = 0.0
            profit_loss_ratio = 0.0
            avg_holding_days = 0.0
            t1_moo_ratio = 0.0
            t2_moo_ratio = 0.0
            stop_ratio = 0.0

        # Friction & Microstructure Accounting
        total_borrow_cost = float(daily_ledger["short_borrow_cost"].sum()) if "short_borrow_cost" in daily_ledger else 0.0
        if trade_fills is not None and not trade_fills.empty:
            total_execution_friction = float(trade_fills["total_friction_cost"].sum())
            total_traded_notional = float(trade_fills["notional_value"].sum())
            avg_nav = float(np.mean(navs))
            annualized_turnover = (total_traded_notional / max(avg_nav, 1.0)) / years
        else:
            total_execution_friction = 0.0
            annualized_turnover = 0.0

        # Neutrality Audit
        avg_abs_net_exp_pct = float((daily_ledger["net_exposure"].abs() / daily_ledger["nav"]).mean())
        avg_gross_leverage = float(daily_ledger["gross_leverage"].mean())

        return {
            "total_return": float(total_ret),
            "cagr": float(cagr),
            "annualized_volatility": float(ann_vol),
            "sharpe_ratio": float(sharpe),
            "deflated_sharpe_prob": float(dsr_prob),
            "haircut_sharpe_ratio": float(haircut_sr),
            "sortino_ratio": float(sortino),
            "max_drawdown": float(max_dd),
            "calmar_ratio": float(calmar),
            "longest_underwater_days": float(longest_underwater_days),
            "total_closed_trades": int(n_trades),
            "win_rate": float(win_rate),
            "profit_loss_ratio": float(profit_loss_ratio),
            "avg_holding_days": float(avg_holding_days),
            "exit_t1_moo_pct": float(t1_moo_ratio),
            "exit_t2_moo_pct": float(t2_moo_ratio),
            "exit_stop_or_moc_pct": float(stop_ratio),
            "annualized_turnover": float(annualized_turnover),
            "total_execution_friction_usd": float(total_execution_friction),
            "total_short_borrow_usd": float(total_borrow_cost),
            "avg_abs_net_exposure_pct": float(avg_abs_net_exp_pct),
            "avg_gross_leverage": float(avg_gross_leverage),
        }

    # =========================================================================
    # 2. Section 5.1: Deflated Sharpe Ratio (DSR) & Haircut Penalty
    # =========================================================================
    def compute_deflated_sharpe_ratio(
        self,
        daily_returns: np.ndarray,
        n_trials: int = 10,
        trials_sr_variance: float = 0.25,
    ) -> Tuple[float, float]:
        """
        Implements Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
        Adjusts for non-Normality (skewness gamma_3, kurtosis gamma_4) and
        multiple parameter testing bias (N_trials).

        Returns
        -------
        dsr_probability : float
            Probability in [0, 1] that the true Sharpe Ratio is strictly positive after haircut.
        haircut_sharpe : float
            Annualized Sharpe Ratio excess above the false-positive hurdle SR_0.
        """
        rets = np.asarray(daily_returns, dtype=np.float64)
        rets = rets[~np.isnan(rets)]
        T = len(rets)
        if T < 5:
            return 0.0, 0.0

        std = float(np.std(rets, ddof=1))
        if std <= 1e-12:
            return 0.0, 0.0

        # Non-annualized sample Sharpe Ratio
        sr_daily = float(np.mean(rets)) / std
        sr_annual = sr_daily * np.sqrt(self.ann_factor)

        # Sample skewness (gamma_3) and Pearson kurtosis (gamma_4, Normal = 3.0)
        skew = float(stats.skew(rets, bias=False))
        kurt = float(stats.kurtosis(rets, fisher=False, bias=False))

        # Expected maximum Sharpe Ratio under null hypothesis across N_trials (False Strategy Theorem)
        if n_trials > 1:
            euler_mascheroni = 0.5772156649015329
            z1 = stats.norm.ppf(1.0 - (1.0 / float(n_trials)))
            z2 = stats.norm.ppf(1.0 - (1.0 / (float(n_trials) * np.e)))
            sr0_annual = np.sqrt(trials_sr_variance) * ((1.0 - euler_mascheroni) * z1 + euler_mascheroni * z2)
            sr0_daily = sr0_annual / np.sqrt(self.ann_factor)
        else:
            sr0_annual = 0.0
            sr0_daily = 0.0

        # Denominator adjusting for skewness and fat tails
        variance_term = 1.0 - (skew * sr_daily) + (((kurt - 1.0) / 4.0) * (sr_daily ** 2))
        variance_term = max(variance_term, 1e-8)

        test_stat = ((sr_daily - sr0_daily) * np.sqrt(T - 1.0)) / np.sqrt(variance_term)
        dsr_prob = float(stats.norm.cdf(test_stat))
        haircut_sharpe = float(max(sr_annual - sr0_annual, 0.0)) if sr_annual > sr0_annual else float(sr_annual - sr0_annual)

        return dsr_prob, haircut_sharpe

    # =========================================================================
    # 3. Section 5.1: Combinatorial Purged Cross-Validation (CPCV)
    # =========================================================================
    def generate_cpcv_splits(
        self,
        n_samples: int,
        n_groups: int = 6,
        n_test_groups: int = 2,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generates Combinatorial Purged Cross-Validation (CPCV) train/test index splits
        with mandatory Purging and 3-Day Embargo Windows (Lopez de Prado, 2018).

        Parameters
        ----------
        n_samples : int
            Total number of trading days T.
        n_groups : int, default=6
            Number of contiguous chronological sub-periods (N).
        n_test_groups : int, default=2
            Number of groups selected for out-of-sample testing in each combination (k).
            Yields C(N, k) splits (e.g., C(6,2) = 15 splits).

        Returns
        -------
        splits : List[Tuple[np.ndarray, np.ndarray]]
            List of (train_indices, test_indices) strictly purged and embargoed.
        """
        if n_samples < n_groups * 5:
            raise ValueError(f"Insufficient sample length ({n_samples}) for {n_groups} CPCV groups.")

        all_indices = np.arange(n_samples)
        group_Arrays = np.array_split(all_indices, n_groups)

        splits: List[Tuple[np.ndarray, np.ndarray]] = []

        for test_group_ids in combinations(range(n_groups), n_test_groups):
            test_mask = np.zeros(n_samples, dtype=bool)
            banned_train_mask = np.zeros(n_samples, dtype=bool)

            for g_id in test_group_ids:
                g_idx = group_Arrays[g_id]
                start_i, end_i = int(g_idx[0]), int(g_idx[-1])
                test_mask[start_i : end_i + 1] = True

                # Purge window before test block + test block + 3-Day Embargo window after test block
                purge_start = max(0, start_i - self.cpcv_purge_days)
                embargo_end = min(n_samples - 1, end_i + self.cpcv_embargo_days)
                banned_train_mask[purge_start : embargo_end + 1] = True

            train_indices = all_indices[~banned_train_mask]
            test_indices = all_indices[test_mask]
            splits.append((train_indices, test_indices))

        return splits

    def evaluate_cpcv_stability(
        self,
        daily_returns: pd.Series,
        n_groups: int = 6,
        n_test_groups: int = 2,
    ) -> Dict[str, float]:
        """
        Evaluates strategy out-of-sample Sharpe Ratio distribution across all C(N, k) CPCV combinations.
        """
        rets = daily_returns.dropna().to_numpy(dtype=np.float64)
        splits = self.generate_cpcv_splits(len(rets), n_groups=n_groups, n_test_groups=n_test_groups)

        oos_sharpes: List[float] = []
        for _, test_idx in splits:
            test_r = rets[test_idx]
            std = float(np.std(test_r, ddof=1)) if len(test_r) > 1 else 0.0
            sr = (float(np.mean(test_r)) / std) * np.sqrt(self.ann_factor) if std > 1e-12 else 0.0
            oos_sharpes.append(sr)

        sr_arr = np.array(oos_sharpes, dtype=np.float64)
        return {
            "cpcv_n_combinations": len(splits),
            "cpcv_mean_sharpe": float(np.mean(sr_arr)),
            "cpcv_median_sharpe": float(np.median(sr_arr)),
            "cpcv_std_sharpe": float(np.std(sr_arr, ddof=1)),
            "cpcv_5pct_sharpe": float(np.percentile(sr_arr, 5)),
            "cpcv_positive_path_ratio": float(np.mean(sr_arr > 0.0)),
        }

    # =========================================================================
    # 4. Section 5.1: Point-in-Time (PIT) Universe Survivorship Compliance Audit
    # =========================================================================
    @staticmethod
    def audit_pit_survivorship_compliance(
        target_weights: pd.DataFrame,
        pit_universe_mask: pd.DataFrame,
    ) -> Dict[str, object]:
        """
        Verifies zero spatial survivorship bias: checks that no non-zero target weight
        was ever assigned to a stock outside the official Point-in-Time S&P 100 snapshot U_t.
        """
        common_idx = target_weights.index.intersection(pit_universe_mask.index)
        common_cols = target_weights.columns.intersection(pit_universe_mask.columns)

        w_df = target_weights.loc[common_idx, common_cols]
        u_df = pit_universe_mask.loc[common_idx, common_cols].astype(bool)

        active_positions = w_df.abs() > 1e-6
        illegal_allocations = active_positions & (~u_df)
        n_violations = int(illegal_allocations.sum().sum())

        return {
            "is_pit_compliant": (n_violations == 0),
            "total_violation_count": n_violations,
        }

    # =========================================================================
    # 5. Section 5.2: Stationary Block Bootstrap Monte Carlo (B=5, N=10,000)
    # =========================================================================
    def run_block_bootstrap_mc(
        self,
        closed_trades: pd.DataFrame,
        block_length: int = 5,
        n_simulations: int = 10_000,
        position_weight_scale: float = 0.05,
        random_seed: int = 42,
    ) -> BootstrapMCResult:
        """
        Implements Section 5.2 Block Bootstrap Monte Carlo Stress Test:
        1. Extracts K closed-trade net return series r_trade = [r_1, ..., r_K].
        2. Resamples blocks of average length B=5 trades (preserving volatility clustering)
           N_sim = 10,000 times to construct 10,000 synthetic equity paths.
        3. Computes 95% and 99% Worst-Case Drawdown and Longest Underwater Period.
        """
        if closed_trades.empty or "net_return" not in closed_trades.columns:
            raise ValueError("closed_trades must contain non-empty 'net_return' series.")

        trade_rets = closed_trades["net_return"].dropna().to_numpy(dtype=np.float64)
        K = len(trade_rets)
        if K == 0:
            raise ValueError("Zero valid trade returns available for bootstrap.")

        # Portfolio-level capital impact per trade (scaled by single-stock cap w_i)
        scaled_rets = trade_rets * float(position_weight_scale)

        rng = np.random.default_rng(random_seed)
        n_blocks = int(np.ceil(K / float(block_length)))

        # Circular block indexing to avoid edge undersampling
        extended_rets = np.concatenate([scaled_rets, scaled_rets[:block_length]])
        block_starts = rng.integers(0, K, size=(n_simulations, n_blocks))
        offsets = np.arange(block_length)[None, None, :]

        # Shape: (n_simulations, n_blocks, block_length) -> reshape and truncate to K trades
        sampled_indices = block_starts[:, :, None] + offsets
        sim_rets = extended_rets[sampled_indices].reshape(n_simulations, -1)[:, :K]

        # Construct compounded equity paths starting at 1.0
        equity_curves = np.cumprod(1.0 + sim_rets, axis=1)
        equity_with_init = np.hstack([np.ones((n_simulations, 1)), equity_curves])

        # Compute Maximum Drawdown for all 10,000 paths vectorized
        running_peaks = np.maximum.accumulate(equity_with_init, axis=1)
        drawdown_matrix = 1.0 - (equity_with_init / np.maximum(running_peaks, 1e-12))
        sim_max_dds = np.max(drawdown_matrix, axis=1)

        # Compute Longest Underwater Period (in trade counts) per path
        is_underwater = drawdown_matrix[:, 1:] > 1e-9
        sim_underwater = np.array([self._max_consecutive_true(row) for row in is_underwater], dtype=np.float64)

        return BootstrapMCResult(
            n_simulations=int(n_simulations),
            block_length=int(block_length),
            n_trades_per_path=int(K),
            mdd_95_confidence=float(np.percentile(sim_max_dds, 95)),
            mdd_99_confidence=float(np.percentile(sim_max_dds, 99)),
            median_simulated_mdd=float(np.median(sim_max_dds)),
            underwater_95_trades=float(np.percentile(sim_underwater, 95)),
            underwater_99_trades=float(np.percentile(sim_underwater, 99)),
            simulated_terminal_navs=equity_curves[:, -1],
            simulated_max_drawdowns=sim_max_dds,
        )

    # =========================================================================
    # 6. Section 2.5: Dual-Track Pre-Trade Alpha Factor Diagnostics
    # =========================================================================
    def evaluate_dual_track_diagnostics(
        self,
        z_scores_df: pd.DataFrame,
        forward_overnight_returns_df: pd.DataFrame,
        risk_mask_df: Optional[pd.DataFrame] = None,
        n_quantiles: int = 5,
    ) -> Dict[str, object]:
        """
        Implements Revised Section 2.5 Dual-Track Diagnostic Protocol:
        - Track 1 (Non-Linear Tail Spread): Annualized Q1 (most oversold) minus Q5 (most overbought)
          overnight return spread. Hurdle >= +1.0% (+0.010).
        - Track 2 (Conditional Rank IC): Cross-sectional Spearman correlation after risk filtering.
          Hurdle < 0.0 (confirming mean-reversion direction).
        """
        common_idx = z_scores_df.index.intersection(forward_overnight_returns_df.index)
        common_cols = z_scores_df.columns.intersection(forward_overnight_returns_df.columns)

        z_panel = z_scores_df.loc[common_idx, common_cols].copy()
        r_panel = forward_overnight_returns_df.loc[common_idx, common_cols].copy()

        if risk_mask_df is not None:
            m_panel = risk_mask_df.loc[common_idx, common_cols].astype(bool)
            z_panel = z_panel.where(m_panel, np.nan)

        daily_rank_ics: List[float] = []
        quantile_daily_rets: Dict[int, List[float]] = {q: [] for q in range(1, n_quantiles + 1)}

        for dt in common_idx:
            z_row = z_panel.loc[dt].dropna()
            r_row = r_panel.loc[dt].reindex(z_row.index).dropna()
            z_row = z_row.reindex(r_row.index)

            if len(z_row) < n_quantiles * 2:
                continue

            # Track 2: Conditional Spearman Rank IC
            if z_row.nunique() > 1 and r_row.nunique() > 1:
                ic_val, _ = stats.spearmanr(z_row.to_numpy(), r_row.to_numpy())
                if not np.isnan(ic_val):
                    daily_rank_ics.append(float(ic_val))

            # Track 1: 5-Quantile Partitioning (Q1 = lowest Z / oversold, Q5 = highest Z / overbought)
            ranks = z_row.rank(method="first")
            q_labels = pd.qcut(ranks, q=n_quantiles, labels=range(1, n_quantiles + 1))
            for q in range(1, n_quantiles + 1):
                q_tickers = q_labels[q_labels == q].index
                if len(q_tickers) > 0:
                    quantile_daily_rets[q].append(float(r_row.loc[q_tickers].mean()))

        ic_arr = np.array(daily_rank_ics, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0
        se_ic = float(np.std(ic_arr, ddof=1) / np.sqrt(len(ic_arr))) if len(ic_arr) > 1 else 1.0
        t_stat_ic = mean_ic / se_ic if se_ic > 1e-12 else 0.0

        ann_quantile_rets: Dict[str, float] = {}
        for q in range(1, n_quantiles + 1):
            q_arr = np.array(quantile_daily_rets[q], dtype=np.float64)
            ann_quantile_rets[f"Q{q}"] = float(np.mean(q_arr) * self.ann_factor) if len(q_arr) > 0 else 0.0

        q1_q5_spread = ann_quantile_rets["Q1"] - ann_quantile_rets[f"Q{n_quantiles}"]

        return {
            "mean_conditional_rank_ic": mean_ic,
            "rank_ic_t_stat": t_stat_ic,
            "annualized_quantile_returns": ann_quantile_rets,
            "annualized_q1_q5_spread": q1_q5_spread,
            "track1_spread_passed": bool(q1_q5_spread >= 0.010),
            "track2_negative_ic_passed": bool(mean_ic < 0.0),
            "dual_track_go_decision": bool((q1_q5_spread >= 0.010) and (mean_ic < 0.0)),
        }

    @staticmethod
    def _compute_longest_underwater(nav_series: np.ndarray) -> int:
        peaks = np.maximum.accumulate(nav_series)
        underwater = nav_series < (peaks - 1e-9)
        return PrismAnalyticsEngine._max_consecutive_true(underwater)

    @staticmethod
    def _max_consecutive_true(bool_arr: np.ndarray) -> int:
        if len(bool_arr) == 0 or not np.any(bool_arr):
            return 0
        padded = np.concatenate([[False], bool_arr, [False]])
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0]
        return int(np.max(ends - starts))