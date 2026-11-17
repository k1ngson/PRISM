"""
Unit Test: tests/test_analytics.py
Validates Chapter 5 Statistical Verification & Analytics Suite:
- Deflated Sharpe Ratio (DSR) haircut penalty
- CPCV 3-day embargo window & zero train/test leakage
- PIT Universe survivorship bias auditor
- Block Bootstrap Monte Carlo (B=5, N=10,000) tail risk statistics
- Dual-Track Q1-Q5 spread diagnostics & tearsheet plotting
"""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from prism.analytics.metrics import PrismAnalyticsEngine
from prism.analytics.visualizer import PrismVisualizer


def test_analytics_and_chapter5_verification():
    np.random.seed(42)
    engine = PrismAnalyticsEngine(trading_days_per_year=252, cpcv_embargo_days=3, cpcv_purge_days=2)

    # 1. Test Deflated Sharpe Ratio (DSR) Penalty
    daily_rets = np.random.normal(0.0006, 0.005, size=252)
    raw_sharpe = (np.mean(daily_rets) / np.std(daily_rets, ddof=1)) * np.sqrt(252)
    dsr_prob, haircut_sr = engine.compute_deflated_sharpe_ratio(daily_rets, n_trials=20, trials_sr_variance=0.25)
    assert 0.0 <= dsr_prob <= 1.0, "DSR probability must lie in [0, 1]"
    assert haircut_sr < raw_sharpe, "Haircut Sharpe must be strictly penalized below raw Sharpe for N_trials > 1"

    # 2. Test CPCV (Combinatorial Purged Cross-Validation) with 3-Day Embargo
    T_len = 120
    splits = engine.generate_cpcv_splits(n_samples=T_len, n_groups=6, n_test_groups=2)
    assert len(splits) == 15, f"C(6, 2) must produce exactly 15 splits, got {len(splits)}"

    for train_idx, test_idx in splits:
        # Verify zero overlap
        overlap = np.intersect1d(train_idx, test_idx)
        assert len(overlap) == 0, "Train and test sets must never overlap"
        # Verify 3-day embargo after every test index (unless at sample boundary)
        test_set = set(test_idx)
        train_set = set(train_idx)
        for t_i in test_idx:
            for emb in range(1, 4):  # +1, +2, +3 days after test point
                if (t_i + emb < T_len) and ((t_i + emb) not in test_set):
                    assert (t_i + emb) not in train_set, f"3-day embargo violated at index {t_i + emb}"

    # 3. Test PIT Universe Survivorship Bias Auditor
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    tickers = ["AAPL", "LEHMQ"]
    weights = pd.DataFrame(0.0, index=dates, columns=tickers)
    pit_mask = pd.DataFrame(True, index=dates, columns=tickers)
    pit_mask.loc[dates[-1], "LEHMQ"] = False  # Delisted on last day

    audit_clean = engine.audit_pit_survivorship_compliance(weights, pit_mask)
    assert audit_clean["is_pit_compliant"] is True

    weights.loc[dates[-1], "LEHMQ"] = 0.03  # Illegal allocation to delisted stock
    audit_dirty = engine.audit_pit_survivorship_compliance(weights, pit_mask)
    assert audit_dirty["is_pit_compliant"] is False
    assert audit_dirty["total_violation_count"] == 1

    # 4. Test Stationary Block Bootstrap Monte Carlo (B=5, N=10,000)
    closed_trades = pd.DataFrame({
        "ticker": ["AAPL"] * 60,
        "days_held": [1] * 48 + [2] * 12,
        "net_return": np.random.normal(0.004, 0.012, size=60),
        "exit_reason": ["T1_MOO_PROFIT_TAKE"] * 48 + ["T2_MOO_LIQUIDATION"] * 12,
    })
    mc_res = engine.run_block_bootstrap_mc(closed_trades, block_length=5, n_simulations=10_000)
    assert len(mc_res.simulated_max_drawdowns) == 10_000
    assert mc_res.mdd_99_confidence >= mc_res.mdd_95_confidence >= mc_res.median_simulated_mdd

    # 5. Test Dual-Track Pre-Trade Diagnostics (Q1-Q5 Spread & Rank IC)
    diag_dates = pd.date_range("2024-01-01", periods=30, freq="B")
    diag_tickers = [f"STK_{i}" for i in range(20)]
    z_df = pd.DataFrame(np.random.normal(0, 1.5, size=(30, 20)), index=diag_dates, columns=diag_tickers)
    # Construct mean-reverting overnight returns negatively correlated with Z
    fwd_ret_df = -0.005 * z_df + np.random.normal(0, 0.002, size=(30, 20))
    diag_res = engine.evaluate_dual_track_diagnostics(z_df, fwd_ret_df)
    assert diag_res["mean_conditional_rank_ic"] < 0.0
    assert diag_res["annualized_q1_q5_spread"] > 0.010
    assert diag_res["dual_track_go_decision"] is True

    # 6. Test Portfolio Summary & Visualizer Tearsheet Export
    ledger_dates = pd.date_range("2024-01-01", periods=252, freq="B")
    nav_path = 10_000_000.0 * np.cumprod(1.0 + daily_rets)
    peaks = np.maximum.accumulate(nav_path)
    daily_ledger = pd.DataFrame({
        "nav": nav_path,
        "daily_return": daily_rets,
        "drawdown": 1.0 - (nav_path / peaks),
        "net_exposure": np.zeros(252),
        "gross_leverage": np.full(252, 0.8),
        "short_borrow_cost": np.full(252, 50.0),
    }, index=ledger_dates)

    summary = engine.compute_portfolio_metrics(daily_ledger, closed_trades, n_trials=10)
    assert summary["total_closed_trades"] == 60
    assert np.isclose(summary["exit_t1_moo_pct"], 0.80)

    visualizer = PrismVisualizer()
    with tempfile.TemporaryDirectory() as tmpdir:
        out_png = Path(tmpdir) / "tearsheet.png"
        fig = visualizer.plot_strategy_tearsheet(
            daily_ledger=daily_ledger,
            mc_result=mc_res,
            quantile_returns=diag_res["annualized_quantile_returns"],
            output_path=out_png,
        )
        assert out_png.exists() and out_png.stat().st_size > 0
        import matplotlib.pyplot as plt
        plt.close(fig)

    print("All Analytics, DSR, CPCV, PIT Audit, and Bootstrap MC tests passed successfully.")


if __name__ == "__main__":
    test_analytics_and_chapter5_verification()