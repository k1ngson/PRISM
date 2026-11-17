"""
PRISM Strategy - Non-Homogeneous Lifecycle Backtest State Machine
File: src/prism/backtest/engine.py

Strict Implementation of Phase 0 & PRISM.pdf Specification:
- Entry: 16:00 EST MOC (Market-on-Close) on Day t
- Stage 1 Exit: T+1 09:30 EST MOO (~80% overnight profit-taking, avoiding -2.20% intraday bleed)
- Stage 2 Exit: T+2 09:30 EST MOO (~20% secondary peak liquidation)
- Stage 3 Exit: T+2 16:00 EST MOC hard deadline (strictly zero T+3 carryover)
- Emergency Stop: 3.5-sigma adverse move
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from prism.backtest.execution import AuctionExecutionModel, OrderFill


@dataclass
class PositionState:
    """Tracks the lifecycle of an individual active stock position."""
    ticker: str
    shares: float                   # Signed shares (+ for Long, - for Short)
    entry_date: pd.Timestamp
    entry_fill_price: float         # Post-friction execution price at entry
    entry_benchmark_price: float    # Official close price at entry
    entry_deviation: float          # 2-day cumulative residual S_{i,t} at entry
    entry_sigma: float              # Rolling 60d idiosyncratic std sigma_{e,i,t} at entry
    days_held: int = 0              # Incremented by 1 at each subsequent trading day


@dataclass
class BacktestResult:
    """Container for complete backtest simulation outputs."""
    daily_ledger: pd.DataFrame      # Daily NAV, cash, exposure, and regime flags
    trade_fills: pd.DataFrame       # Complete record of all MOO/MOC order executions
    closed_trades: pd.DataFrame     # Trade-level round-trip return summary (for Bootstrap MC)


class PrismBacktestEngine:
    """
    Event-driven Dual-Auction Backtest Engine for PRISM.
    """

    def __init__(
        self,
        initial_capital: float = 10_000_000.0,
        execution_model: Optional[AuctionExecutionModel] = None,
        t1_profit_convergence_ratio: float = 0.60,
        emergency_stop_sigma: float = 3.5,
        daily_loss_limit: float = 0.02,
        max_drawdown_limit: float = 0.06,
        vix_circuit_breaker: float = 30.0,
        delta_vix_5d_max: float = 5.0,
        vix_resume_below: float = 28.0,
        vix_resume_consecutive_days: int = 3,
        residual_std_floor: float = 0.006,
    ):
        self.initial_capital = float(initial_capital)
        self.exec_model = execution_model if execution_model is not None else AuctionExecutionModel()
        self.t1_profit_convergence_ratio = t1_profit_convergence_ratio
        self.emergency_stop_sigma = emergency_stop_sigma
        self.daily_loss_limit = daily_loss_limit
        self.max_drawdown_limit = max_drawdown_limit
        self.vix_circuit_breaker = vix_circuit_breaker
        self.delta_vix_5d_max = delta_vix_5d_max
        self.vix_resume_below = vix_resume_below
        self.vix_resume_consecutive_days = vix_resume_consecutive_days
        self.residual_std_floor = residual_std_floor

    def run_backtest(
        self,
        open_prices: pd.DataFrame,
        close_prices: pd.DataFrame,
        target_weights: pd.DataFrame,
        residuals: pd.DataFrame,
        adv20: pd.DataFrame,
        vix_series: Optional[pd.Series] = None,
    ) -> BacktestResult:
        """
        Executes historical simulation across the aligned trading calendar.
        """
        dates = (
            open_prices.index
            .intersection(close_prices.index)
            .intersection(target_weights.index)
            .intersection(residuals.index)
            .intersection(adv20.index)
        )
        tickers = close_prices.columns.tolist()

        open_df = open_prices.loc[dates, tickers]
        close_df = close_prices.loc[dates, tickers]
        weights_df = target_weights.loc[dates, tickers]
        res_df = residuals.loc[dates, tickers]
        adv_df = adv20.loc[dates, tickers]

        cum_res_df = res_df.rolling(window=2, min_periods=1).sum()
        res_vol_df = res_df.rolling(window=60, min_periods=10).std(ddof=1).bfill().fillna(0.015)
        daily_ret_df = close_df.pct_change()
        stock_vol_df = daily_ret_df.rolling(window=20, min_periods=5).std(ddof=1).bfill().fillna(0.015)
        cs_dispersion_series = res_df.std(axis=1, ddof=1).fillna(0.010)

        if vix_series is not None:
            vix_aligned = vix_series.reindex(dates).ffill().fillna(20.0)
            vix_5d_change = vix_aligned.diff(5).fillna(0.0)
        else:
            vix_aligned = pd.Series(20.0, index=dates)
            vix_5d_change = pd.Series(0.0, index=dates)

        cash = self.initial_capital
        positions: Dict[str, PositionState] = {}
        peak_nav = self.initial_capital
        prev_nav = self.initial_capital

        freeze_days_remaining = 0
        vix_breaker_active = False
        vix_cool_days = 0

        ledger_records: List[dict] = []
        fill_records: List[dict] = []
        closed_trade_records: List[dict] = []

        # =====================================================================
        # Main Historical Event Loop
        # =====================================================================
        for t_idx, dt in enumerate(dates):
            p_open = open_df.loc[dt]
            p_close = close_df.loc[dt]
            w_target = weights_df.loc[dt]
            s_cum = cum_res_df.loc[dt]
            sigma_e = res_vol_df.loc[dt]
            sigma_daily = stock_vol_df.loc[dt]
            adv_row = adv_df.loc[dt]

            # -----------------------------------------------------------------
            # PHASE 1: 09:30 EST Opening Cross Auction (MOO)
            # -----------------------------------------------------------------
            moo_exit_tickers: List[Tuple[str, str]] = []

            for tk, pos in list(positions.items()):
                pos.days_held += 1
                curr_open = float(p_open.get(tk, np.nan))

                if np.isnan(curr_open) or curr_open <= 0.0:
                    continue

                direction = 1.0 if pos.shares > 0 else -1.0
                # 隔夜真實回報 (Entry Close -> Today Open)
                overnight_pnl_ret = direction * ((curr_open / pos.entry_fill_price) - 1.0)

                # Stage 1 Exit: T+1 09:30 MOO 隔夜反彈兌現 (鎖定 40 bps 以上強反彈，規避日間損耗)
                if pos.days_held == 1:
                    req_repair = max(0.20 * abs(pos.entry_deviation), 0.0040)
                    if overnight_pnl_ret >= req_repair:
                        moo_exit_tickers.append((tk, "T1_MOO_PROFIT_TAKE"))

                # Stage 2 Exit: T+2 09:30 MOO 次日峰值清算
                elif pos.days_held >= 2:
                    moo_exit_tickers.append((tk, "T2_MOO_LIQUIDATION"))

            # 執行 09:30 MOO 平倉
            for tk, reason in moo_exit_tickers:
                pos = positions.pop(tk)
                fill = self.exec_model.execute_order(
                    timestamp=dt,
                    ticker=tk,
                    signed_shares=-pos.shares,
                    benchmark_price=float(p_open[tk]),
                    daily_volatility=float(sigma_daily.get(tk, 0.015)),
                    adv20_shares=float(adv_row.get(tk, 1e7)),
                    auction_type="MOO",
                )
                if fill is not None:
                    cash += fill.net_cash_flow
                    self._record_fill(fill_records, fill, reason)
                    self._record_closed_trade(closed_trade_records, pos, fill, dt, reason)

            # -----------------------------------------------------------------
            # PHASE 2: 15:50 EST 體制判定 (Regime Switch)
            # -----------------------------------------------------------------
            vix_val = float(vix_aligned.loc[dt])
            dvix_val = float(vix_5d_change.loc[dt])
            disp_val = float(cs_dispersion_series.loc[dt])

            if vix_val >= self.vix_circuit_breaker or dvix_val >= self.delta_vix_5d_max:
                vix_breaker_active = True
                vix_cool_days = 0
            elif vix_breaker_active:
                if vix_val < self.vix_resume_below:
                    vix_cool_days += 1
                    if vix_cool_days >= self.vix_resume_consecutive_days:
                        vix_breaker_active = False
                        vix_cool_days = 0
                else:
                    vix_cool_days = 0

            dispersion_ok = disp_val >= self.residual_std_floor

            # -----------------------------------------------------------------
            # PHASE 3: 16:00 EST Closing Cross Auction (MOC)
            # -----------------------------------------------------------------
            # 3A. 突發重大黑天鵝硬止損 (3.5-sigma) 與 T+2 MOC 硬上限
            moc_exit_tickers: List[Tuple[str, str]] = []
            for tk, pos in list(positions.items()):
                curr_close = float(p_close.get(tk, np.nan))
                if np.isnan(curr_close) or curr_close <= 0.0:
                    continue

                direction = 1.0 if pos.shares > 0 else -1.0
                unrealized_ret = direction * ((curr_close / pos.entry_fill_price) - 1.0)

                # 3.5-sigma 突發黑天鵝止損
                if unrealized_ret < -(self.emergency_stop_sigma * pos.entry_sigma):
                    moc_exit_tickers.append((tk, "EMERGENCY_3.5SIGMA_STOP"))
                # T+2 16:00 MOC 硬性存續期上限 (嚴禁持倉進入 T+3 動量踩踏泥潭)
                elif pos.days_held >= 2:
                    moc_exit_tickers.append((tk, "T2_MOC_HARD_DEADLINE"))

            for tk, reason in moc_exit_tickers:
                pos = positions.pop(tk)
                fill = self.exec_model.execute_order(
                    timestamp=dt,
                    ticker=tk,
                    signed_shares=-pos.shares,
                    benchmark_price=float(p_close[tk]),
                    daily_volatility=float(sigma_daily.get(tk, 0.015)),
                    adv20_shares=float(adv_row.get(tk, 1e7)),
                    auction_type="MOC",
                )
                if fill is not None:
                    cash += fill.net_cash_flow
                    self._record_fill(fill_records, fill, reason)
                    self._record_closed_trade(closed_trade_records, pos, fill, dt, reason)

            # 3B. 組合級風控評估
            pre_entry_nav = cash + sum(
                pos.shares * float(p_close.get(tk, pos.entry_benchmark_price))
                for tk, pos in positions.items()
            )
            daily_ret_port = (pre_entry_nav / prev_nav) - 1.0 if prev_nav > 0 else 0.0
            peak_nav = max(peak_nav, pre_entry_nav)

            # 單日虧損超過 2.0% 暫停開倉 48 小時
            if daily_ret_port < -self.daily_loss_limit:
                freeze_days_remaining = max(freeze_days_remaining, 2)

            can_open_new = (
                (not vix_breaker_active)
                and dispersion_ok
                and (freeze_days_remaining == 0)
            )

            # 3C. 16:00 MOC 新建倉 (嚴格成對建倉，維持中性)
            if can_open_new:
                new_candidates = []
                for tk in tickers:
                    if tk in positions:
                        continue
                    target_w = float(w_target.get(tk, 0.0))
                    if np.isnan(target_w) or abs(target_w) < 1e-4:
                        continue
                    px = float(p_close.get(tk, np.nan))
                    if np.isnan(px) or px <= 0.0:
                        continue
                    new_candidates.append((tk, target_w, px))

                has_long = any(w > 0 for _, w, _ in new_candidates)
                has_short = any(w < 0 for _, w, _ in new_candidates)

                if has_long and has_short:
                    for tk, target_w, px in new_candidates:
                        target_notional = pre_entry_nav * target_w
                        target_shares = np.round(target_notional / px)
                        if abs(target_shares) < 1.0:
                            continue

                        fill = self.exec_model.execute_order(
                            timestamp=dt,
                            ticker=tk,
                            signed_shares=target_shares,
                            benchmark_price=px,
                            daily_volatility=float(sigma_daily.get(tk, 0.015)),
                            adv20_shares=float(adv_row.get(tk, 1e7)),
                            auction_type="MOC",
                        )
                        if fill is not None:
                            cash += fill.net_cash_flow
                            self._record_fill(fill_records, fill, "MOC_NEW_ENTRY")
                            positions[tk] = PositionState(
                                ticker=tk,
                                shares=target_shares,
                                entry_date=dt,
                                entry_fill_price=fill.fill_price,
                                entry_benchmark_price=px,
                                entry_deviation=float(s_cum.get(tk, -0.015 if target_shares > 0 else 0.015)),
                                entry_sigma=max(float(sigma_e.get(tk, 0.015)), 0.005),
                                days_held=0,
                            )

            if freeze_days_remaining > 0:
                freeze_days_remaining -= 1

            # -----------------------------------------------------------------
            # PHASE 4: 日終會計記帳與借券費計提
            # -----------------------------------------------------------------
            short_holdings = {tk: pos.shares for tk, pos in positions.items() if pos.shares < 0}
            borrow_cost = self.exec_model.calculate_daily_short_borrow_cost(
                short_positions_shares=short_holdings,
                close_prices=p_close,
                n_days=1,
            )
            cash -= borrow_cost

            long_val = sum(
                pos.shares * float(p_close.get(tk, pos.entry_benchmark_price))
                for tk, pos in positions.items() if pos.shares > 0
            )
            short_val = sum(
                pos.shares * float(p_close.get(tk, pos.entry_benchmark_price))
                for tk, pos in positions.items() if pos.shares < 0
            )
            eod_nav = cash + long_val + short_val
            eod_daily_ret = (eod_nav / prev_nav) - 1.0 if prev_nav > 0 else 0.0
            peak_nav = max(peak_nav, eod_nav)
            eod_dd = 1.0 - (eod_nav / peak_nav) if peak_nav > 0 else 0.0

            ledger_records.append({
                "date": dt,
                "nav": eod_nav,
                "daily_return": eod_daily_ret,
                "cash": cash,
                "long_exposure": long_val,
                "short_exposure": short_val,
                "net_exposure": long_val + short_val,
                "gross_exposure": long_val + abs(short_val),
                "gross_leverage": (long_val + abs(short_val)) / eod_nav if eod_nav > 0 else 0.0,
                "drawdown": eod_dd,
                "active_positions": len(positions),
                "short_borrow_cost": borrow_cost,
                "regime_active": can_open_new,
                "vix_breaker": vix_breaker_active,
                "permanent_halt": False,
            })

            prev_nav = eod_nav

        daily_ledger_df = pd.DataFrame(ledger_records).set_index("date")
        trade_fills_df = pd.DataFrame(fill_records)
        closed_trades_df = pd.DataFrame(closed_trade_records)

        return BacktestResult(
            daily_ledger=daily_ledger_df,
            trade_fills=trade_fills_df,
            closed_trades=closed_trades_df,
        )

    @staticmethod
    def _record_fill(fill_list: List[dict], fill: OrderFill, reason: str) -> None:
        fill_list.append({
            "timestamp": fill.timestamp,
            "ticker": fill.ticker,
            "auction_type": fill.auction_type,
            "side": fill.side,
            "shares": fill.shares,
            "benchmark_price": fill.benchmark_price,
            "fill_price": fill.fill_price,
            "notional_value": fill.notional_value,
            "total_friction_cost": fill.total_friction_cost,
            "net_cash_flow": fill.net_cash_flow,
            "reason": reason,
        })

    @staticmethod
    def _record_closed_trade(
        closed_list: List[dict],
        pos: PositionState,
        exit_fill: OrderFill,
        exit_date: pd.Timestamp,
        reason: str,
    ) -> None:
        direction = 1.0 if pos.shares > 0 else -1.0
        net_ret = direction * ((exit_fill.fill_price / pos.entry_fill_price) - 1.0)
        gross_ret = direction * ((exit_fill.benchmark_price / pos.entry_benchmark_price) - 1.0)
        dollar_pnl = pos.shares * (exit_fill.fill_price - pos.entry_fill_price) - exit_fill.fixed_fee

        closed_list.append({
            "ticker": pos.ticker,
            "side": "LONG" if pos.shares > 0 else "SHORT",
            "shares": abs(pos.shares),
            "entry_date": pos.entry_date,
            "exit_date": exit_date,
            "days_held": pos.days_held,
            "entry_fill_price": pos.entry_fill_price,
            "exit_fill_price": exit_fill.fill_price,
            "gross_return": gross_ret,
            "net_return": net_ret,
            "dollar_pnl": dollar_pnl,
            "exit_auction": exit_fill.auction_type,
            "exit_reason": reason,
        })