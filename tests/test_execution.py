"""
Unit Test: tests/test_execution.py
Validates microstructure friction pricing, Almgren-Chriss impact, and borrow costs.
"""

import numpy as np
import pandas as pd
from prism.backtest.execution import AuctionExecutionModel


def test_execution_friction_mechanics():
    exec_model = AuctionExecutionModel(
        fixed_fee_per_share=0.0035,
        reg_fee_notional_rate=0.0000278,
        effective_half_spread_bps=1.5,
        almgren_chriss_eta=0.142,
        short_borrow_annual_bps=35.0,
    )
    dt = pd.Timestamp("2024-05-01")

    # 1. Test Buy Order (MOC) -> Fill price must be strictly higher than benchmark
    buy_fill = exec_model.execute_order(
        timestamp=dt,
        ticker="AAPL",
        signed_shares=1000.0,
        benchmark_price=200.0,
        daily_volatility=0.015,
        adv20_shares=50_000_000.0,
        auction_type="MOC",
    )
    assert buy_fill is not None
    assert buy_fill.side == "BUY"
    assert buy_fill.fill_price > 200.0, "Buy fill price must include positive spread + impact"
    assert buy_fill.net_cash_flow < -200_000.0, "Buy cash outflow must exceed raw notional"

    # 2. Test Sell Order (MOO) -> Fill price must be strictly lower than benchmark
    sell_fill = exec_model.execute_order(
        timestamp=dt,
        ticker="AAPL",
        signed_shares=-1000.0,
        benchmark_price=200.0,
        daily_volatility=0.015,
        adv20_shares=50_000_000.0,
        auction_type="MOO",
    )
    assert sell_fill is not None
    assert sell_fill.side == "SELL"
    assert sell_fill.fill_price < 200.0, "Sell fill price must deduct spread + impact"
    assert sell_fill.net_cash_flow < 200_000.0, "Sell cash inflow must be less than raw notional"

    # 3. Test Almgren-Chriss Square-Root Monotonicity (Larger order = higher unit impact)
    large_buy = exec_model.execute_order(
        timestamp=dt,
        ticker="AAPL",
        signed_shares=100_000.0,
        benchmark_price=200.0,
        daily_volatility=0.015,
        adv20_shares=50_000_000.0,
        auction_type="MOC",
    )
    assert large_buy.fill_price > buy_fill.fill_price, "Larger participation rate must incur greater price impact"

    # 4. Test Short Borrow Fee Accrual
    holdings = {"AAPL": 500.0, "MSFT": -1000.0}  # Short $400,000 of MSFT
    prices = pd.Series({"AAPL": 200.0, "MSFT": 400.0})
    borrow_fee = exec_model.calculate_daily_short_borrow_cost(holdings, prices, n_days=1)
    expected_fee = 400_000.0 * (0.0035 / 252.0)
    assert np.isclose(borrow_fee, expected_fee, rtol=1e-5), "Short borrow fee calculation mismatch"

    print("Execution friction model unit test passed successfully.")


if __name__ == "__main__":
    test_execution_friction_mechanics()