"""
PRISM Risk Module: Real Event Gates Verification Script
File Path: scripts/check_event_stats.py
"""
from pathlib import Path
import pandas as pd

from prism.risk.earnings import build_earnings_mask
from prism.risk.sec_8k import build_sec_mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CLOSE_PATH = PROJECT_ROOT / "data" / "processed" / "clean_close.parquet"
SEC_PATH = PROJECT_ROOT / "data" / "raw" / "sec_8k_events.parquet"
EARN_PATH = PROJECT_ROOT / "data" / "raw" / "earnings_calendar.parquet"


def main() -> None:
    print("=" * 70)
    print("PRISM: Real SEC 8-K & Earnings Gates Verification")
    print("=" * 70)

    # 1. 讀取基準價格矩陣
    prices = pd.read_parquet(CLEAN_CLOSE_PATH)
    calendar = prices.index
    tickers = prices.columns
    total_cells = len(calendar) * len(tickers)
    print(f"Matrix Dimension: {len(calendar)} Trading Days x {len(tickers)} Equities ({total_cells:,} Stock-Days)")

    # 2. 檢驗官方財報黑窗
    earn_df = pd.read_parquet(EARN_PATH)
    earn_mask = build_earnings_mask(earn_df, calendar, tickers)
    earn_blocked = int((~earn_mask).to_numpy().sum())
    earn_rate = 100.0 * earn_blocked / total_cells
    print(f"\n[Earnings Gate (Item 2.02)]")
    print(f"  - Total Ingested Events : {len(earn_df):,}")
    print(f"  - Purged Stock-Days     : {earn_blocked:,} sessions ({earn_rate:.2f}%)")

    # 3. 檢驗官方 SEC 8-K 重大風險 (1.03, 2.04, 4.02)
    sec_df = pd.read_parquet(SEC_PATH)
    sec_mask = build_sec_mask(sec_df, calendar, tickers, cooldown_days=20)
    sec_blocked = int((~sec_mask).to_numpy().sum())
    sec_rate = 100.0 * sec_blocked / total_cells
    print(f"\n[SEC 8-K Gate (1.03 / 2.04 / 4.02)]")
    print(f"  - Total Ingested Filings: {len(sec_df):,}")
    print(f"  - Purged Stock-Days     : {sec_blocked:,} sessions ({sec_rate:.2f}%)")

    # 4. 兩層真實事件閘門交集檢驗
    combined_event_mask = earn_mask & sec_mask
    combined_blocked = int((~combined_event_mask).to_numpy().sum())
    combined_rate = 100.0 * combined_blocked / total_cells
    print(f"\n[Combined Real Event Impact]")
    print(f"  - Total Unique Purged   : {combined_blocked:,} sessions ({combined_rate:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()