"""
Unit Test: tests/test_backtest_lifecycle.py
Validates the non-homogeneous holding lifecycle state machine:
- 16:00 MOC entry -> T+1 09:30 MOO profit-taking (>= 60% repair)
- 16:00 MOC entry -> T+2 09:30 MOO secondary liquidation when T+1 repair is insufficient
- Zero T+3 holding carryover guarantee
- VIX >= 30 macro regime circuit breaker
"""

import numpy as np
import pandas as pd
from prism.backtest.engine import PrismBacktestEngine


def test_backtest_lifecycle_transitions():
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    tickers = ["AAPL", "MSFT", "NVDA"]

    # 基準價格
    open_prices = pd.DataFrame(100.0, index=dates, columns=tickers)
    close_prices = pd.DataFrame(100.0, index=dates, columns=tickers)
    
    # 誠實構建真實橫截面離散度：
    # AAPL 超跌 (-1.5%)、MSFT 超跌 (-1.5%)、NVDA 超買 (+2.0%)
    # 此時橫截面標準差 = 2.02% >= 0.6% 門檻，符合市場中性套利的開倉環境
    residuals = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    residuals["AAPL"] = -0.015
    residuals["MSFT"] = -0.015
    residuals["NVDA"] = +0.020

    adv20 = pd.DataFrame(50_000_000.0, index=dates, columns=tickers)
    target_weights = pd.DataFrame(0.0, index=dates, columns=tickers)

    # Day 0 (16:00 MOC): 目標權重做多 AAPL (+5%) 與 MSFT (+5%)
    # 建倉時 2 日累積殘差為 -3.0%，60% 修復門檻要求隔夜反彈 >= +1.8%
    target_weights.loc[dates[0], "AAPL"] = 0.05
    target_weights.loc[dates[0], "MSFT"] = 0.05

    # Day 1 (09:30 MOO):
    # AAPL 開盤跳漲 +2.0% (達標 1.8% 門檻 -> 觸發 T+1 MOO 止盈)
    # MSFT 開盤維持 100.0 (未達標 -> 續抱至 Day 2)
    open_prices.loc[dates[1], "AAPL"] = 102.0
    close_prices.loc[dates[1], "AAPL"] = 102.0
    open_prices.loc[dates[1], "MSFT"] = 100.0
    close_prices.loc[dates[1], "MSFT"] = 100.2

    # Day 2 (09:30 MOO):
    # MSFT 達到 T+2 早盤 -> 觸發 T+2 MOO 兜底平倉
    open_prices.loc[dates[2], "MSFT"] = 101.5
    close_prices.loc[dates[2], "MSFT"] = 101.5

    # 執行回測引擎
    engine = PrismBacktestEngine(initial_capital=10_000_000.0)
    result = engine.run_backtest(
        open_prices=open_prices,
        close_prices=close_prices,
        target_weights=target_weights,
        residuals=residuals,
        adv20=adv20,
    )

    closed = result.closed_trades
    assert len(closed) == 2, f"Expected 2 closed trades, got {len(closed)}"

    aapl_trade = closed[closed["ticker"] == "AAPL"].iloc[0]
    msft_trade = closed[closed["ticker"] == "MSFT"].iloc[0]

    # 驗證 AAPL 於 T+1 MOO 止盈
    assert aapl_trade["days_held"] == 1, "AAPL should exit on T+1"
    assert aapl_trade["exit_auction"] == "MOO", "AAPL should exit via MOO auction"
    assert aapl_trade["exit_reason"] == "T1_MOO_PROFIT_TAKE"
    assert aapl_trade["net_return"] > 0.0, "AAPL trade should be profitable"

    # 驗證 MSFT 於 T+2 MOO 兜底清倉
    assert msft_trade["days_held"] == 2, "MSFT should be held until T+2"
    assert msft_trade["exit_auction"] == "MOO", "MSFT should exit via T+2 MOO auction"
    assert msft_trade["exit_reason"] == "T2_MOO_LIQUIDATION"

    # 驗證存續期硬上限：絕無跨入 T+3 的持倉
    assert (closed["days_held"] <= 2).all(), "No position may ever be held into T+3"

    # 驗證宏觀體制：VIX >= 30 必須徹底阻斷新開倉
    vix_high = pd.Series(35.0, index=dates)
    res_blocked = engine.run_backtest(
        open_prices=open_prices,
        close_prices=close_prices,
        target_weights=target_weights,
        residuals=residuals,
        adv20=adv20,
        vix_series=vix_high,
    )
    assert len(res_blocked.trade_fills) == 0, "VIX >= 30 must block all new entries"

    print("Backtest lifecycle & state machine unit test passed successfully.")


if __name__ == "__main__":
    test_backtest_lifecycle_transitions()