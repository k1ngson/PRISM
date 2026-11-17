"""
PRISM Strategy - Auction Execution & Microstructure Friction Engine
File: src/prism/backtest/execution.py

Implementation of Section 4.1 & 4.2:
- Closing Cross (16:00 MOC) and Opening Cross (09:30 MOO) auction fill simulation
- Fixed clearing & SEC/FINRA regulatory fee accounting
- Effective half-spread adjustment (1.5 bps baseline for S&P 100)
- Almgren-Chriss square-root market impact model (eta = 0.142)
- General Collateral (GC) short borrow fee accrual
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class OrderFill:
    """Represents a completed auction or emergency market execution."""
    timestamp: pd.Timestamp
    ticker: str
    auction_type: str          # "MOC", "MOO", or "INTRADAY_STOP"
    side: str                  # "BUY" or "SELL"
    shares: float              # Positive share quantity executed
    benchmark_price: float     # Official unadjusted auction price (Open or Close)
    fill_price: float          # Post-friction adjusted execution price
    notional_value: float      # benchmark_price * shares
    fixed_fee: float           # Per-share + regulatory notional fee ($)
    spread_cost: float         # Effective half-spread dollar cost ($)
    impact_cost: float         # Almgren-Chriss market impact dollar cost ($)
    total_friction_cost: float # fixed_fee + spread_cost + impact_cost ($)
    net_cash_flow: float       # Cash change: negative for BUY, positive for SELL ($)


class AuctionExecutionModel:
    """
    Microstructure Friction & Auction Fill Simulator for S&P 100 Equities.

    Parameters
    ----------
    fixed_fee_per_share : float, default=0.0035
        Exchange and clearing fee per share ($0.0035).
    reg_fee_notional_rate : float, default=0.0000278
        SEC/FINRA regulatory fee rate on gross notional value.
    effective_half_spread_bps : float, default=1.5
        Effective half-spread in basis points (1.5 bps = 0.00015).
    almgren_chriss_eta : float, default=0.142
        Square-root market impact calibration constant (eta).
    short_borrow_annual_bps : float, default=35.0
        Annualized General Collateral (GC) short borrow rate in bps (25-50 bps range).
    trading_days_per_year : int, default=252
        Day-count convention for daily short borrow fee accrual.
    """

    def __init__(
        self,
        fixed_fee_per_share: float = 0.0035,
        reg_fee_notional_rate: float = 0.0000278,
        effective_half_spread_bps: float = 1.5,
        almgren_chriss_eta: float = 0.142,
        short_borrow_annual_bps: float = 35.0,
        trading_days_per_year: int = 252,
    ):
        self.fixed_fee_per_share = fixed_fee_per_share
        self.reg_fee_notional_rate = reg_fee_notional_rate
        self.half_spread_rate = effective_half_spread_bps * 1e-4
        self.eta = almgren_chriss_eta
        self.short_borrow_rate_annual = short_borrow_annual_bps * 1e-4
        self.trading_days_per_year = trading_days_per_year

    def execute_order(
        self,
        timestamp: pd.Timestamp,
        ticker: str,
        signed_shares: float,
        benchmark_price: float,
        daily_volatility: float,
        adv20_shares: float,
        auction_type: str = "MOC",
    ) -> Optional[OrderFill]:
        """
        Simulates order execution in NYSE/NASDAQ official auctions with full friction pricing.

        Parameters
        ----------
        timestamp : pd.Timestamp
            Execution date.
        ticker : str
            Stock symbol.
        signed_shares : float
            Signed order quantity (+ for BUY, - for SELL).
        benchmark_price : float
            Official auction clearing price (P_close for MOC, P_open for MOO).
        daily_volatility : float
            Historical daily return volatility (sigma_i^daily).
        adv20_shares : float
            20-day Average Daily Volume in shares (V_ADV20).
        auction_type : str, default="MOC"
            Execution venue type ("MOC", "MOO", or "INTRADAY_STOP").

        Returns
        -------
        OrderFill or None
            Detailed accounting fill object, or None if order size is zero.
        """
        if np.isclose(signed_shares, 0.0, atol=1e-6):
            return None

        if benchmark_price <= 0.0 or np.isnan(benchmark_price):
            raise ValueError(f"Invalid benchmark price ({benchmark_price}) for {ticker} on {timestamp}.")

        side = "BUY" if signed_shares > 0 else "SELL"
        abs_shares = float(abs(signed_shares))
        notional = abs_shares * benchmark_price

        # 1. Fixed Brokerage & Regulatory Fee ($)
        # Fee_fixed = $0.0035 * shares + 0.0000278 * Notional
        fixed_fee = (self.fixed_fee_per_share * abs_shares) + (self.reg_fee_notional_rate * notional)

        # 2. Effective Half-Spread Cost
        # Cost_spread = 1.5 bps of price per share
        unit_spread = benchmark_price * self.half_spread_rate
        spread_cost = unit_spread * abs_shares

        # 3. Almgren-Chriss Square-Root Market Impact Law
        # relative_impact = eta * sigma_daily * sqrt(V_order / V_ADV20)
        safe_vol = max(float(daily_volatility), 0.005) if not np.isnan(daily_volatility) else 0.015
        safe_adv = max(float(adv20_shares), abs_shares * 10.0) if (not np.isnan(adv20_shares) and adv20_shares > 0) else 1e7

        participation_rate = abs_shares / safe_adv
        rel_impact = self.eta * safe_vol * np.sqrt(participation_rate)
        # Cap single-order market impact at 5% to guard against extreme data outliers
        rel_impact = min(rel_impact, 0.05)

        unit_impact = benchmark_price * rel_impact
        impact_cost = unit_impact * abs_shares

        # 4. Post-Trade Accounting Fill Price Adjustment
        # Buy: P_fill = P_benchmark + Cost_spread + Delta_P_impact
        # Sell: P_fill = P_benchmark - Cost_spread - Delta_P_impact
        if side == "BUY":
            fill_price = benchmark_price + unit_spread + unit_impact
            net_cash_flow = -(abs_shares * fill_price) - fixed_fee
        else:
            fill_price = max(benchmark_price - unit_spread - unit_impact, 0.01)
            net_cash_flow = (abs_shares * fill_price) - fixed_fee

        total_friction = fixed_fee + spread_cost + impact_cost

        return OrderFill(
            timestamp=timestamp,
            ticker=ticker,
            auction_type=auction_type,
            side=side,
            shares=abs_shares,
            benchmark_price=float(benchmark_price),
            fill_price=float(fill_price),
            notional_value=float(notional),
            fixed_fee=float(fixed_fee),
            spread_cost=float(spread_cost),
            impact_cost=float(impact_cost),
            total_friction_cost=float(total_friction),
            net_cash_flow=float(net_cash_flow),
        )

    def calculate_daily_short_borrow_cost(
        self,
        short_positions_shares: Dict[str, float],
        close_prices: pd.Series,
        n_days: int = 1,
    ) -> float:
        """
        Calculates overnight General Collateral (GC) short borrow fee to deduct from cash.

        Formula: Fee_borrow = sum(|w_short| * Notional) * (Annual_Rate / 252) * n_days

        Parameters
        ----------
        short_positions_shares : Dict[str, float]
            Dictionary mapping ticker to current signed share holdings (negative for shorts).
        close_prices : pd.Series
            Current day closing prices indexed by ticker.
        n_days : int, default=1
            Number of holding days accrued.

        Returns
        -------
        total_borrow_fee : float
            Total dollar borrow cost to deduct from cash balance (>= 0.0).
        """
        total_short_notional = 0.0
        for ticker, shares in short_positions_shares.items():
            if shares < 0.0 and ticker in close_prices and not np.isnan(close_prices[ticker]):
                total_short_notional += abs(shares) * float(close_prices[ticker])

        daily_rate = self.short_borrow_rate_annual / float(self.trading_days_per_year)
        return float(total_short_notional * daily_rate * n_days)