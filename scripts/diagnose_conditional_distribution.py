"""
PRISM: Empirical Conditional Distribution Diagnostic Tool
Analyzes forward return distributions conditional on idiosyncratic residual scores (Z).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from prism.signals.orthogonal import OrthogonalResidualExtractor

def main():
    print("=" * 75)
    print("  PRISM: Idiosyncratic Residual Conditional Expectation Diagnostic  ")
    print("=" * 75)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    close_prices = pd.read_parquet(processed_dir / "clean_close.parquet").dropna(how="all")
    open_prices = pd.read_parquet(processed_dir / "clean_open.parquet").dropna(how="all")
    
    if (processed_dir / "returns_close.parquet").exists():
        stock_returns = pd.read_parquet(processed_dir / "returns_close.parquet").dropna(how="all")
    else:
        stock_returns = close_prices.pct_change().iloc[1:]

    etf_raw = pd.read_parquet(processed_dir / "etf_market_data.parquet")
    ret_cols = [c for c in etf_raw.columns if c.endswith("_return") and not c.startswith("VIX")]
    etf_returns = etf_raw[ret_cols].dropna(how="all").copy()
    etf_returns.columns = [c.replace("_return", "") for c in etf_returns.columns]

    with open(PROJECT_ROOT / "configs" / "universe_config.yaml", "r", encoding="utf-8") as f:
        u_cfg = yaml.safe_load(f)
    stock_sector_map = u_cfg.get("ticker_sector_mapping", {})

    aligned_dates = stock_returns.index.intersection(etf_returns.index).intersection(open_prices.index).intersection(close_prices.index)
    stock_returns = stock_returns.loc[aligned_dates].fillna(0.0)
    etf_returns = etf_returns.loc[aligned_dates].fillna(0.0)
    open_prices = open_prices.loc[aligned_dates].ffill().bfill()
    close_prices = close_prices.loc[aligned_dates].ffill().bfill()

    print(f">> Extracting Orthogonal Residuals for {len(stock_returns.columns)} assets over {len(aligned_dates)} days...")
    extractor = OrthogonalResidualExtractor(lookback_days=60, ewma_half_life=30)
    market_returns = etf_returns["SPY"]
    sector_returns = etf_returns[[c for c in etf_returns.columns if c != "SPY"]]

    residuals, _ = extractor.extract_residuals(
        stock_returns=stock_returns,
        market_returns=market_returns,
        sector_returns=sector_returns,
        stock_sector_map=stock_sector_map,
    )

    # 1. 2-Day Cumulative Residual S_{i,t} = e_{i,t} + e_{i,t-1}
    cum_res = residuals.rolling(window=2, min_periods=2).sum()
    # 2. Rolling 60d Idiosyncratic Std sigma_{e,i,t}
    res_std = residuals.rolling(window=60, min_periods=20).std(ddof=1).replace(0.0, np.nan)
    # 3. Z-Score
    z_scores = cum_res / res_std

    # Forward Returns from Day t Close:
    # (a) T+1 Overnight (Close_t -> Open_{t+1})
    fwd_open_t1 = open_prices.shift(-1)
    ret_overnight_t1 = (fwd_open_t1 / close_prices) - 1.0

    # (b) T+1 Close (Close_t -> Close_{t+1})
    fwd_close_t1 = close_prices.shift(-1)
    ret_close_t1 = (fwd_close_t1 / close_prices) - 1.0

    # (c) T+2 Open (Close_t -> Open_{t+2})
    fwd_open_t2 = open_prices.shift(-2)
    ret_open_t2 = (fwd_open_t2 / close_prices) - 1.0

    # Flatten matrices into tradeable observational pairs
    records = []
    # Drop warm-up window
    eval_dates = aligned_dates[65:-2]

    for dt in eval_dates:
        z_row = z_scores.loc[dt]
        s_row = cum_res.loc[dt]
        sig_row = res_std.loc[dt]
        r_on = ret_overnight_t1.loc[dt]
        r_c1 = ret_close_t1.loc[dt]
        r_o2 = ret_open_t2.loc[dt]

        for tk in z_row.index:
            z_val = z_row[tk]
            s_val = s_row[tk]
            if np.isnan(z_val) or np.isnan(s_val):
                continue

            direction = 0
            if z_val <= -1.0:
                direction = 1  # Oversold -> Long
            elif z_val >= 1.0:
                direction = -1 # Overbought -> Short
            else:
                continue

            signed_on = direction * r_on[tk]
            signed_c1 = direction * r_c1[tk]
            signed_o2 = direction * r_o2[tk]
            repair_ratio_on = signed_on / abs(s_val) if abs(s_val) > 1e-4 else np.nan
            repair_ratio_o2 = signed_o2 / abs(s_val) if abs(s_val) > 1e-4 else np.nan

            records.append({
                "date": dt,
                "ticker": tk,
                "z_score": z_val,
                "abs_z": abs(z_val),
                "cum_res": s_val,
                "abs_s": abs(s_val),
                "direction": "LONG" if direction == 1 else "SHORT",
                "ret_overnight_t1": signed_on,
                "ret_close_t1": signed_c1,
                "ret_open_t2": signed_o2,
                "repair_ratio_t1_open": repair_ratio_on,
                "repair_ratio_t2_open": repair_ratio_o2,
            })

    df = pd.DataFrame(records).dropna()
    print(f">> Successfully extracted {len(df):,d} valid directional shock observations (|Z| >= 1.0).\n")

    # Define Abs(Z) bins
    bins = [1.0, 1.5, 1.85, 2.20, 2.60, 5.0]
    labels = ["1.00-1.50", "1.50-1.85", "1.85-2.20", "2.20-2.60", ">= 2.60"]
    df["z_bin"] = pd.cut(df["abs_z"], bins=bins, labels=labels, right=False)

    print("=" * 85)
    print("TABLE 1: FORWARD RETURN DISTRIBUTION CONDITIONAL ON SHOCK MAGNITUDE (|Z|)")
    print("=" * 85)
    print(f"{'Z-Bin':<11} | {'Count':<7} | {'WinRate':<8} | {'T+1 Open Mean (bps)':<19} | {'T+1 Open Median':<16} | {'T+1 Open P75':<12} | {'T+2 Open Mean':<13}")
    print("-" * 85)

    for b in labels:
        sub = df[df["z_bin"] == b]
        if len(sub) == 0:
            continue
        cnt = len(sub)
        wr = (sub["ret_overnight_t1"] > 0).mean() * 100
        mean_on = sub["ret_overnight_t1"].mean() * 10000
        med_on = sub["ret_overnight_t1"].median() * 10000
        p75_on = sub["ret_overnight_t1"].quantile(0.75) * 10000
        mean_o2 = sub["ret_open_t2"].mean() * 10000

        print(f"{b:<11} | {cnt:<7d} | {wr:6.2f}%  | {mean_on:+10.2f} bps      | {med_on:+9.2f} bps    | {p75_on:+8.2f} bps  | {mean_o2:+9.2f} bps")

    print("\n" + "=" * 85)
    print("TABLE 2: EMPIRICAL RESIDUAL REPAIR RATIO (Signed Return / |S_entry|)")
    print("  -> Measures what fraction of the 2-day dislocation is repaired at Market Open")
    print("=" * 85)
    print(f"{'Z-Bin':<11} | {'T+1 Open Median Repair':<24} | {'T+1 Open P75 Repair':<20} | {'T+2 Open Median Repair':<24}")
    print("-" * 85)

    for b in labels:
        sub = df[df["z_bin"] == b]
        if len(sub) == 0:
            continue
        med_rep_t1 = sub["repair_ratio_t1_open"].median() * 100
        p75_rep_t1 = sub["repair_ratio_t1_open"].quantile(0.75) * 100
        med_rep_t2 = sub["repair_ratio_t2_open"].median() * 100

        print(f"{b:<11} | {med_rep_t1:18.2f}%       | {p75_rep_t1:16.2f}%     | {med_rep_t2:18.2f}%")

    print("=" * 85)

if __name__ == "__main__":
    main()