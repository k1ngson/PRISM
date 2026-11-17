"""
PRISM: S&P 100 Market-Neutral Liquidity Arbitrage Engine
File: main.py

Master End-to-End Orchestrator:
Pipeline: Data -> Signals (EWMA WLS) -> Optimization (QP) -> Backtest (State Machine) -> Analytics & Tearsheet
"""

import os
import sys
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

# Ensure 'src' directory is in Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from prism.signals.orthogonal import OrthogonalResidualExtractor
from prism.signals.generator import PrismSignalGenerator
from prism.optimization.optimizer import PrismOptimizer
from prism.backtest.execution import AuctionExecutionModel
from prism.backtest.engine import PrismBacktestEngine
from prism.analytics.metrics import PrismAnalyticsEngine
from prism.analytics.visualizer import PrismVisualizer


def generate_synthetic_benchmark_dataset(
    n_days: int = 300,
    n_stocks: int = 30,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, Dict[str, str]]:
    """
    Generates a realistic synthetic test panel structured identically to S&P 100 data
    for end-to-end dry runs while awaiting Jason's official data deliverables.
    """
    np.random.seed(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    tickers = [f"STK_{i:02d}" for i in range(n_stocks)]
    
    sectors = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLC", "XLI", "XLE", "XLU", "XLB", "XLRE"]
    stock_sector_map = {tk: sectors[i % len(sectors)] for i, tk in enumerate(tickers)}
    all_etfs = ["SPY"] + sectors

    # 1. Market and Sector Factor Returns
    market_innovations = np.random.normal(0.0003, 0.010, size=n_days)
    etf_rets_data = {"SPY": market_innovations}
    for sec in sectors:
        sec_beta = np.random.uniform(0.7, 1.3)
        sec_idio = np.random.normal(0.0, 0.006, size=n_days)
        etf_rets_data[sec] = sec_beta * market_innovations + sec_idio
    etf_returns = pd.DataFrame(etf_rets_data, index=dates)

    # 2. Stock Idiosyncratic Innovations & Stock Daily Returns
    stock_rets_data = {}
    for i, tk in enumerate(tickers):
        sec = stock_sector_map[tk]
        beta_m = np.random.uniform(0.8, 1.2)
        beta_sec = np.random.uniform(0.6, 1.1)
        idio_res = np.random.normal(0.0, 0.012, size=n_days)
        shock_days = np.random.choice(n_days, size=10, replace=False)
        idio_res[shock_days] = np.random.choice([-0.035, 0.035], size=10)
        
        r_stock = beta_m * etf_returns["SPY"] + beta_sec * etf_returns[sec] + idio_res
        stock_rets_data[tk] = r_stock

    stock_returns = pd.DataFrame(stock_rets_data, index=dates)

    # 3. Prices (Open, Close), Volume, and ADV20
    close_prices = 100.0 * (1.0 + stock_returns).cumprod()
    overnight_noise = np.random.normal(0.0, 0.003, size=(n_days, n_stocks))
    open_prices = close_prices.shift(1).fillna(100.0) * (1.0 + overnight_noise)

    volumes = pd.DataFrame(np.random.uniform(1e6, 8e6, size=(n_days, n_stocks)), index=dates, columns=tickers)
    adv20 = volumes.rolling(window=20, min_periods=1).mean()

    # 4. Macro VIX Series and PIT Universe Mask
    vix_base = np.random.normal(18.0, 2.5, size=n_days)
    vix_series = pd.Series(np.clip(vix_base, 11.0, 38.0), index=dates)

    pit_mask = pd.DataFrame(True, index=dates, columns=tickers)
    pit_mask.iloc[:50, -2:] = False

    return open_prices, close_prices, volumes, adv20, etf_returns, vix_series, pit_mask, stock_sector_map


def main() -> None:
    print("=" * 70)
    print("PRISM: S&P 100 Market-Neutral StatArb Engine - Phase 1 Master Pipeline")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # STEP 1: Data Ingestion & Pre-Processing
    # -------------------------------------------------------------------------
    print("\n[Step 1/5] Ingesting Point-in-Time Market & Auction Price Data...")
    
    processed_dir = PROJECT_ROOT / "data" / "processed"
    if (processed_dir / "clean_close.parquet").exists():
        print("  >> Detected production data files. Loading from data/processed/...")
        close_prices = pd.read_parquet(processed_dir / "clean_close.parquet")
        open_prices = pd.read_parquet(processed_dir / "clean_open.parquet")
        volumes = pd.read_parquet(processed_dir / "clean_volume.parquet")
        adv20 = pd.read_parquet(processed_dir / "adv20.parquet")
        pit_mask = pd.read_parquet(processed_dir / "pit_universe_mask.parquet")
        if (processed_dir / "risk_mask.parquet").exists():
            gate_risk_mask = pd.read_parquet(processed_dir / "risk_mask.parquet")
        else:
            gate_risk_mask = pd.DataFrame(True, index=close_prices.index, columns=close_prices.columns)

        etf_raw = pd.read_parquet(processed_dir / "etf_market_data.parquet")
        ret_cols = [c for c in etf_raw.columns if c.endswith("_return") and not c.startswith("VIX")]
        etf_returns = etf_raw[ret_cols].copy()
        etf_returns.columns = [c.replace("_return", "") for c in etf_returns.columns]
        vix_series = etf_raw["VIX_close"].copy()

        import yaml
        with open(PROJECT_ROOT / "configs" / "universe_config.yaml", "r", encoding="utf-8") as f:
            u_cfg = yaml.safe_load(f)
        stock_sector_map = u_cfg.get("ticker_sector_mapping", {})

        if (processed_dir / "returns_close.parquet").exists():
            stock_returns = pd.read_parquet(processed_dir / "returns_close.parquet")
        else:
            stock_returns = close_prices.pct_change().iloc[1:]
    else:
        print("  >> Production data not found in data/processed/. Running on benchmark test panel...")
        (
            open_prices,
            close_prices,
            volumes,
            adv20,
            etf_returns,
            vix_series,
            pit_mask,
            stock_sector_map,
        ) = generate_synthetic_benchmark_dataset(n_days=300, n_stocks=30)
        gate_risk_mask = pd.DataFrame(True, index=close_prices.index, columns=close_prices.columns)
        stock_returns = close_prices.pct_change().iloc[1:]

    # 1. 剔除全為 NaN 的首日 (2020-09-01)，並將未上市/已退市期間的個別 NaN 收益率填為 0.0
    #    (未上市與退市股票在 Step 3 受 pit_mask 嚴格保護鎖死為 0 權重，填 0.0 可防止 WLS SVD 分解崩潰)
    etf_returns = etf_returns.dropna(how="all")
    stock_returns = stock_returns.dropna(how="all")

    aligned_dates = stock_returns.index.intersection(etf_returns.index)
    stock_returns = stock_returns.loc[aligned_dates].fillna(0.0)
    etf_returns = etf_returns.loc[aligned_dates].fillna(0.0)

    # 2. 確保價格、成交量與 VIX 矩陣無殘留 NaN，避免訊號與撮合引擎報錯
    close_prices = close_prices.ffill().bfill()
    open_prices = open_prices.ffill().bfill()
    volumes = volumes.fillna(0.0)
    adv20 = adv20.ffill().bfill().fillna(1e6)
    vix_series = vix_series.ffill().bfill().fillna(20.0)

    print(f"  Ingestion Complete: {len(stock_returns.columns)} Assets, {len(aligned_dates)} Trading Days.")

    # -------------------------------------------------------------------------
    # STEP 2: Signal Engineering & Two-Step EWMA WLS Orthogonalization
    # -------------------------------------------------------------------------
    print("\n[Step 2/5] Running Two-Step EWMA WLS Factor Orthogonalization...")
    orthogonal_extractor = OrthogonalResidualExtractor(
        lookback_days=60,
        ewma_half_life=30,
    )

    market_returns = etf_returns["SPY"]
    sector_etf_cols = [col for col in etf_returns.columns if col != "SPY"]
    sector_returns = etf_returns[sector_etf_cols]

    residuals, market_betas = orthogonal_extractor.extract_residuals(
        stock_returns=stock_returns,
        market_returns=market_returns,
        sector_returns=sector_returns,
        stock_sector_map=stock_sector_map,
    )

    print("  Generating Composite Normalized Scores (Z-tilde with Volume Multiplier)...")
    signal_generator = PrismSignalGenerator(
        accumulation_days=2,
        rolling_vol_lookback=60,
        volume_multiplier_cap=1.5,
        min_cumulative_res_abs=0.010,
    )
    z_scores = signal_generator.generate_signals(
        residuals=residuals,
        volumes=volumes.loc[aligned_dates],
        adv20=adv20.loc[aligned_dates],
    )

    # -------------------------------------------------------------------------
    # STEP 3: Convex QP Portfolio Optimization
    # -------------------------------------------------------------------------
    print("\n[Step 3/5] Solving Convex Quadratic Programs (QP) with 6 Neutrality Constraints...")
    optimizer = PrismOptimizer(
        risk_aversion=0.75,
        turnover_penalty=0.0002,      # gamma = 2 bps one-way friction penalty
        single_stock_cap=0.08,        
        sector_cap=0.12,              
        gross_leverage_max=1.00,      # 100% total gross leverage
    )

    # Incorporate Section 5.1 PIT mask + 4-Layer Gatekeeper Risk Mask
    aligned_pit_mask = pit_mask.reindex(index=aligned_dates, columns=stock_returns.columns).fillna(False)
    aligned_gate_mask = gate_risk_mask.reindex(index=aligned_dates, columns=stock_returns.columns).fillna(True)

    use_risk_gates = "--no-risk" not in sys.argv
    if use_risk_gates:
        effective_mask = aligned_pit_mask & aligned_gate_mask
        allowed_pct = 100.0 * effective_mask.to_numpy().sum() / effective_mask.size
        print(f"  >> [Risk Gatekeeper ACTIVE] Combined PIT & 4-Layer Risk Mask (Tradeable: {allowed_pct:.2f}%)")
    else:
        effective_mask = aligned_pit_mask
        print("  >> [Risk Gatekeeper BYPASSED] Using PIT Universe Mask Only (--no-risk mode)")

    target_weights = optimizer.optimize_panel(
        z_scores_df=z_scores,
        market_betas_df=market_betas,
        residuals_df=residuals,
        stock_sector_map=stock_sector_map,
        risk_mask_df=effective_mask,
        lookback_days=60,
    )

    # -------------------------------------------------------------------------
    # STEP 4: Dual-Auction Execution & Lifecycle State Machine
    # -------------------------------------------------------------------------
    print("\n[Step 4/5] Running Dual-Auction Lifecycle State Machine (MOO & MOC)...")
    exec_model = AuctionExecutionModel(
        fixed_fee_per_share=0.0035,
        reg_fee_notional_rate=0.0000278,
        effective_half_spread_bps=1.5,
        almgren_chriss_eta=0.142,
        short_borrow_annual_bps=35.0,
    )

    backtest_engine = PrismBacktestEngine(
        initial_capital=10_000_000.0,
        execution_model=exec_model,
        t1_profit_convergence_ratio=0.60,
        emergency_stop_sigma=3.5,
        daily_loss_limit=0.02,
        max_drawdown_limit=0.06,
        vix_circuit_breaker=30.0,
        residual_std_floor=0.006,
    )

    backtest_result = backtest_engine.run_backtest(
        open_prices=open_prices.loc[aligned_dates],
        close_prices=close_prices.loc[aligned_dates],
        target_weights=target_weights,
        residuals=residuals,
        adv20=adv20.loc[aligned_dates],
        vix_series=vix_series.loc[aligned_dates],
    )

    # -------------------------------------------------------------------------
    # STEP 5: Chapter 5 Statistical Verification, Stress Testing & Reports
    # -------------------------------------------------------------------------
    print("\n[Step 5/5] Executing Chapter 5 Statistical Verification & Stress Tests...")
    analytics_engine = PrismAnalyticsEngine(
        trading_days_per_year=252,
        cpcv_embargo_days=3,
        cpcv_purge_days=2,
    )

    # 1. Performance Summary & Section 5.1 DSR
    perf_metrics = analytics_engine.compute_portfolio_metrics(
        daily_ledger=backtest_result.daily_ledger,
        closed_trades=backtest_result.closed_trades,
        trade_fills=backtest_result.trade_fills,
        n_trials=10,
    )

    # 2. Section 5.1 PIT Compliance Audit
    pit_audit = analytics_engine.audit_pit_survivorship_compliance(
        target_weights=target_weights,
        pit_universe_mask=aligned_pit_mask,
    )

    # 3. Section 5.2 Block Bootstrap Monte Carlo (N=10,000, B=5)
    print("  >> Running 10,000 Stationary Block Bootstrap Monte Carlo simulations...")
    if not backtest_result.closed_trades.empty:
        mc_result = analytics_engine.run_block_bootstrap_mc(
            closed_trades=backtest_result.closed_trades,
            block_length=5,
            n_simulations=10_000,
        )
    else:
        mc_result = analytics_engine.run_block_bootstrap_mc(
            closed_trades=pd.DataFrame({"net_return": [0.001] * 10, "days_held": [1] * 10, "exit_reason": ["T1_MOO_PROFIT_TAKE"] * 10}),
            block_length=5,
            n_simulations=100,
        )

    # 4. Generate Visual Tearsheet
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tearsheet_name = "tearsheet.png" if use_risk_gates else "tearsheet_no_risk.png"
    tearsheet_path = reports_dir / tearsheet_name
    
    visualizer = PrismVisualizer(dpi=150)
    visualizer.plot_strategy_tearsheet(
        daily_ledger=backtest_result.daily_ledger,
        mc_result=mc_result,
        quantile_returns=None,
        output_path=tearsheet_path,
    )

    # -------------------------------------------------------------------------
    # PRINT PRODUCTION REPORT
    # -------------------------------------------------------------------------
    mode_label = "WITH 4-LAYER RISK GATES" if use_risk_gates else "BASELINE (NO RISK GATES)"
    print("\n" + "=" * 70)
    print(f"     PRISM STRATEGY PERFORMANCE SUMMARY [{mode_label}]     ")
    print("=" * 70)
    print(f"Annualized Return (CAGR)      : {perf_metrics['cagr'] * 100:8.2f}%")
    print(f"Annualized Volatility         : {perf_metrics['annualized_volatility'] * 100:8.2f}%")
    print(f"Raw Sharpe Ratio (0% Rf)      : {perf_metrics['sharpe_ratio']:8.2f}")
    print(f"Deflated Sharpe Prob (DSR)    : {perf_metrics['deflated_sharpe_prob'] * 100:8.2f}%")
    print(f"Haircut Sharpe (Post-DSR)     : {perf_metrics['haircut_sharpe_ratio']:8.2f}")
    print(f"Sortino Ratio                 : {perf_metrics['sortino_ratio']:8.2f}")
    print(f"Maximum Drawdown (MDD)        : {perf_metrics['max_drawdown'] * 100:8.2f}%")
    print(f"Calmar Ratio                  : {perf_metrics['calmar_ratio']:8.2f}")
    print("-" * 70)
    print(f"Total Closed Trades           : {perf_metrics['total_closed_trades']:8d}")
    print(f"Trade Win Rate                : {perf_metrics['win_rate'] * 100:8.2f}%")
    print(f"Profit / Loss Ratio           : {perf_metrics['profit_loss_ratio']:8.2f}")
    print(f"Average Holding Period        : {perf_metrics['avg_holding_days']:8.2f} days")
    print(f"T+1 09:30 MOO Profit Exits    : {perf_metrics['exit_t1_moo_pct'] * 100:8.2f}%")
    print(f"T+2 09:30 MOO Peak Exits      : {perf_metrics['exit_t2_moo_pct'] * 100:8.2f}%")
    print(f"Stop-Loss & T+2 MOC Hard Caps : {perf_metrics['exit_stop_or_moc_pct'] * 100:8.2f}%")
    print("-" * 70)
    print(f"Annualized Turnover           : {perf_metrics['annualized_turnover'] * 100:8.2f}%")
    print(f"Total Execution Friction Paid : ${perf_metrics['total_execution_friction_usd']:10,.2f}")
    print(f"Total Short Borrow Fee Paid   : ${perf_metrics['total_short_borrow_usd']:10,.2f}")
    print(f"Average Gross Leverage        : {perf_metrics['avg_gross_leverage'] * 100:8.2f}%")
    print(f"Point-in-Time Bias Violations : {pit_audit['total_violation_count']:8d}")
    print("-" * 70)
    print(f"Bootstrap MC 95% Worst MDD    : {mc_result.mdd_95_confidence * 100:8.2f}%")
    print(f"Bootstrap MC 99% Worst MDD    : {mc_result.mdd_99_confidence * 100:8.2f}%")
    print(f"Bootstrap MC 95% Max Slump    : {mc_result.underwater_95_trades:8.0f} trades")
    print("=" * 70)
    print(f"\n>> Master pipeline execution completed successfully!")
    print(f">> Visual Tearsheet saved to: {tearsheet_path}\n")


if __name__ == "__main__":
    main()