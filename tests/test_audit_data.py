"""
PRISM Quantitative Strategy: Production Data Quality & Contract Audit Suite
File Path: tests/test_audit_data.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def audit_production_data() -> None:
    print("=" * 70)
    print("PRISM PRODUCTION DATASET AUDIT (data/processed/)")
    print("=" * 70)

    # 1. 檢查 8 大標準檔案是否存在
    required_files = [
        "clean_close.parquet",
        "clean_open.parquet",
        "clean_volume.parquet",
        "returns_close.parquet",
        "returns_overnight.parquet",
        "adv20.parquet",
        "pit_universe_mask.parquet",
        "etf_market_data.parquet",
    ]
    for fname in required_files:
        fpath = PROCESSED_DIR / fname
        assert fpath.exists(), f"Missing required file: {fname}"
        print(f"  [File Check] {fname:<30} -> EXISTS")

    # 2. 讀取數據
    close_df = pd.read_parquet(PROCESSED_DIR / "clean_close.parquet")
    open_df = pd.read_parquet(PROCESSED_DIR / "clean_open.parquet")
    vol_df = pd.read_parquet(PROCESSED_DIR / "clean_volume.parquet")
    ret_close = pd.read_parquet(PROCESSED_DIR / "returns_close.parquet")
    ret_overnight = pd.read_parquet(PROCESSED_DIR / "returns_overnight.parquet")
    adv20_df = pd.read_parquet(PROCESSED_DIR / "adv20.parquet")
    pit_mask = pd.read_parquet(PROCESSED_DIR / "pit_universe_mask.parquet")
    etf_df = pd.read_parquet(PROCESSED_DIR / "etf_market_data.parquet")

    # 3. 矩陣維度與對齊審計
    T, N = close_df.shape
    assert T >= 1000, f"Expected T >= 1000, got {T}"
    assert N == 137, f"Expected 7 Super Universe stocks, got {N}"
    assert open_df.shape == (T, N), "open_df shape mismatch"
    assert vol_df.shape == (T, N), "vol_df shape mismatch"
    assert ret_close.shape == (T, N), "ret_close shape mismatch"
    assert ret_overnight.shape == (T, N), "ret_overnight shape mismatch"
    assert adv20_df.shape == (T, N), "adv20 shape mismatch"
    assert pit_mask.shape == (T, N), "pit_mask shape mismatch"
    print(f"  [Audit 1/5] Universal Shapes & Alignments: PASSED ({T} Days x {N} Equities)")

    # 4. ETF 與基準完整性審計
    assert "SPY_close" in etf_df.columns and "SPY_return" in etf_df.columns
    assert "VIX_close" in etf_df.columns
    expected_sectors = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLC", "XLI", "XLE", "XLU", "XLB", "XLRE"]
    for sec in expected_sectors:
        assert f"{sec}_close" in etf_df.columns, f"Missing sector ETF: {sec}"
        assert f"{sec}_return" in etf_df.columns, f"Missing sector return: {sec}"
    print("  [Audit 2/5] Benchmarks (SPY, VIX) & 11 Sector ETFs: PASSED")

    # 5. 時點動態標的池 (PIT) 橫截面活躍數量審計
    daily_active = pit_mask.sum(axis=1)
    min_active, max_active = daily_active.min(), daily_active.max()
    assert min_active >= 98 and max_active <= 130, f"Invalid active counts: min={min_active}, max={max_active}"
    print(f"  [Audit 3/5] PIT Universe Active Range: PASSED (Daily Active: {min_active} to {max_active} Stocks)")

    # 6. ADV20 因果滾動與防稀釋審計
    assert adv20_df.iloc[:19].isna().all().all(), "ADV20 leakage: First 19 days must be entirely NaN"

    active_adv = adv20_df[pit_mask].to_numpy().flatten()
    valid_active_adv = active_adv[~np.isnan(active_adv) & (active_adv > 0)]
    assert len(valid_active_adv) > 0, "No positive active ADV20 found!"
    min_active_adv = np.min(valid_active_adv)
    median_active_adv = np.median(valid_active_adv)
    assert min_active_adv > 100.0, f"Suspiciously tiny active ADV20 detected ({min_active_adv}), check noise!"
    assert median_active_adv > 1_000_000, f"Median active ADV20 too low: {median_active_adv}"
    print(f"  [Audit 4/5] ADV20 Rolling Causality & Liquidity: PASSED (Min Active: {min_active_adv:,.0f} | Median: {median_active_adv:,.0f})")

    # 7. 時點價格連續性審計 (在榜活躍期間絕不允許 NaN)
    active_close_nans = (close_df.isna() & pit_mask).sum().sum()
    assert active_close_nans == 0, f"Detected {active_close_nans} unhandled NaNs in clean_close during active PIT membership!"
    print("  [Audit 5/5] PIT Price Continuity & Forward-fill Integrity: PASSED")

    print("=" * 70)
    print("OVERALL AUDIT VERDICT: PASSED - DATA IS PRODUCTION READY")
    print("=" * 70)


if __name__ == "__main__":
    audit_production_data()