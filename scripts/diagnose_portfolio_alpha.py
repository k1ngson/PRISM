# table 3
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
    print("=" * 80)
    print("  PRISM: Clean Portfolio Long-Short Alpha Diagnostic (With 4-Layer Risk Gates)")
    print("=" * 80)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    close_prices = pd.read_parquet(processed_dir / "clean_close.parquet").dropna(how="all")
    open_prices = pd.read_parquet(processed_dir / "clean_open.parquet").dropna(how="all")
    volumes = pd.read_parquet(processed_dir / "clean_volume.parquet")
    adv20 = pd.read_parquet(processed_dir / "adv20.parquet")
    pit_mask = pd.read_parquet(processed_dir / "pit_universe_mask.parquet")
    gate_risk_mask = pd.read_parquet(processed_dir / "risk_mask.parquet") if (processed_dir / "risk_mask.parquet").exists() else pd.DataFrame(True, index=close_prices.index, columns=close_prices.columns)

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
    volumes = volumes.loc[aligned_dates].fillna(0.0)
    adv20 = adv20.loc[aligned_dates].ffill().bfill().fillna(1e6)

    aligned_pit = pit_mask.reindex(index=aligned_dates, columns=stock_returns.columns).fillna(False)
    aligned_gate = gate_risk_mask.reindex(index=aligned_dates, columns=stock_returns.columns).fillna(True)
    effective_mask = aligned_pit & aligned_gate

    extractor = OrthogonalResidualExtractor(lookback_days=60, ewma_half_life=30)
    residuals, _ = extractor.extract_residuals(
        stock_returns=stock_returns,
        market_returns=etf_returns["SPY"],
        sector_returns=etf_returns[[c for c in etf_returns.columns if c != "SPY"]],
        stock_sector_map=stock_sector_map,
    )

    cum_res = residuals.rolling(window=2, min_periods=2).sum()
    res_std = residuals.rolling(window=60, min_periods=20).std(ddof=1).replace(0.0, np.nan)
    avr = (volumes / adv20.replace(0.0, np.nan)).fillna(1.0)
    vol_mult = np.sqrt(np.maximum(avr, 0.0)).clip(upper=1.5).fillna(1.0)
    z_scores = (cum_res / res_std) * vol_mult

    # Forward returns
    ret_on_t1 = (open_prices.shift(-1) / close_prices) - 1.0
    ret_cc_t1 = (close_prices.shift(-1) / close_prices) - 1.0
    ret_on_t2 = (open_prices.shift(-2) / close_prices) - 1.0
    ret_cc_t2 = (close_prices.shift(-2) / close_prices) - 1.0

    eval_dates = aligned_dates[65:-2]

    # Test across different Z thresholds
    thresholds = [1.50, 1.85, 2.00, 2.20, 2.40, 2.60]
    results = []

    for z_th in thresholds:
        long_t1_on, short_t1_on = [], []
        long_t2_on, short_t2_on = [], []
        traded_days = 0

        for dt in eval_dates:
            z_row = z_scores.loc[dt]
            mask_row = effective_mask.loc[dt]
            valid_idx = z_row.index[mask_row & z_row.notna()]
            if len(valid_idx) < 4:
                continue

            z_valid = z_row[valid_idx]
            long_cands = z_valid[z_valid <= -z_th].nsmallest(2).index
            short_cands = z_valid[z_valid >= z_th].nlargest(2).index

            if len(long_cands) > 0 and len(short_cands) > 0:
                traded_days += 1
                long_t1_on.append(ret_on_t1.loc[dt, long_cands].mean())
                short_t1_on.append(ret_on_t1.loc[dt, short_cands].mean())
                long_t2_on.append(ret_on_t2.loc[dt, long_cands].mean())
                short_t2_on.append(ret_on_t2.loc[dt, short_cands].mean())

        if traded_days > 0:
            ls_t1 = np.array(long_t1_on) - np.array(short_t1_on)
            ls_t2 = np.array(long_t2_on) - np.array(short_t2_on)

            results.append({
                "Z_Threshold": z_th,
                "Traded_Days": traded_days,
                "Trade_Pct": traded_days / len(eval_dates) * 100,
                "T1_MOO_Spread_bps": np.mean(ls_t1) * 10000,
                "T1_MOO_WinRate": (ls_t1 > 0).mean() * 100,
                "T2_MOO_Spread_bps": np.mean(ls_t2) * 10000,
                "T2_MOO_WinRate": (ls_t2 > 0).mean() * 100,
            })

    res_df = pd.DataFrame(results)
    print("\nTABLE 3: MARKET-NEUTRAL PORTFOLIO ALPHA WITH 4-LAYER RISK GATES")
    print("-" * 80)
    print(f"{'|Z| Thresh':<11} | {'Traded Days':<12} | {'Active %':<9} | {'T+1 Open Spread':<16} | {'T+1 Win%':<9} | {'T+2 Open Spread':<16} | {'T+2 Win%':<9}")
    print("-" * 80)
    for _, row in res_df.iterrows():
        print(f"{row['Z_Threshold']:<11.2f} | {int(row['Traded_Days']):<12d} | {row['Trade_Pct']:<8.1f}% | {row['T1_MOO_Spread_bps']:+11.2f} bps   | {row['T1_MOO_WinRate']:6.1f}%  | {row['T2_MOO_Spread_bps']:+11.2f} bps   | {row['T2_MOO_WinRate']:6.1f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()