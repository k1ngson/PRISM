"""
PRISM: Definitive Market Data Patching
Injects authentic BNY history into BK and sanitizes PARA rebranding noise.
File Path: scripts/patch_active_stocks.py
"""
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

RAW_EQUITIES_PATH = Path("data/raw/raw_equities.parquet")


def patch_missing_and_sanitize() -> None:
    print("=" * 70)
    print("PRISM: Definitive Market Data Patching")
    print("=" * 70)

    if not RAW_EQUITIES_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_EQUITIES_PATH}")

    raw_df = pd.read_parquet(RAW_EQUITIES_PATH)
    raw_df.index = pd.to_datetime(raw_df.index)

    # 1. 注入紐約梅隆銀行真實數據 (以 BNY 注入 BK)
    print("1. Injecting true BNY history into BK column...")
    url = "https://query2.finance.yahoo.com/v8/finance/chart/BNY?range=5y&interval=1d&includeAdjustedClose=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode())

    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    indicators = result["indicators"]["quote"][0]
    adj_close = result["indicators"]["adjclose"][0]["adjclose"]

    dates = pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d")
    df_bny = pd.DataFrame(
        {
            "Open": indicators["open"],
            "High": indicators["high"],
            "Low": indicators["low"],
            "Close": indicators["close"],
            "Adj Close": adj_close,
            "Volume": indicators["volume"],
        },
        index=pd.to_datetime(dates),
    )
    df_bny = df_bny[~df_bny.index.duplicated(keep="first")]

    # 寫入 raw_df 中的 BK 欄位
    for field in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        reindexed_series = df_bny[field].reindex(raw_df.index)
        raw_df[(field, "BK")] = reindexed_series.astype(np.float64)
    print(f"   [SUCCESS] BK patched with {len(df_bny)} authentic sessions from BNY!")

    # 2. 清洗 PARA：消除 2022-02-16 更名前的 OTC 雜訊
    print("2. Sanitizing PARA pre-rebranding OTC placeholder noise...")
    viac_rebrand_date = pd.Timestamp("2022-02-16")
    for field in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if (field, "PARA") in raw_df.columns:
            mask_pre_rebrand = raw_df.index < viac_rebrand_date
            raw_df.loc[mask_pre_rebrand, (field, "PARA")] = np.nan
    print("   [OK] PARA pre-2022 noise cleared.")

    # 3. 儲存覆蓋
    raw_df.to_parquet(RAW_EQUITIES_PATH, engine="pyarrow", compression="snappy")
    print("=" * 70)
    print("RAW EQUITIES PATCH COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    patch_missing_and_sanitize()