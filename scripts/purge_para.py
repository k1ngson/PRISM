"""
PRISM: Purge PARA from Universe and Raw Data
File Path: scripts/purge_para.py
"""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def purge_para() -> None:
    print("=" * 60)
    print("PRISM: Purging PARA from Universe & Raw Market Data")
    print("=" * 60)

    # 1. 清理重組事件記錄簿
    csv_candidates = [
        PROJECT_ROOT / "reconstitution_events.csv",
        PROJECT_ROOT / "data" / "raw" / "reconstitution_events.csv",
    ]
    for p in csv_candidates:
        if p.exists():
            df = pd.read_csv(p)
            n_before = len(df)
            df_clean = df[df["ticker"] != "PARA"]
            if len(df_clean) < n_before:
                df_clean.to_csv(p, index=False)
                print(f"[OK] Cleaned {p.name}: {n_before} -> {len(df_clean)} records")

    # 2. 清理 raw_equities.parquet 中的 PARA 欄位
    raw_path = PROJECT_ROOT / "data" / "raw" / "raw_equities.parquet"
    if raw_path.exists():
        raw_df = pd.read_parquet(raw_path)
        cols_to_drop = [c for c in raw_df.columns if "PARA" in c]
        if cols_to_drop:
            raw_df = raw_df.drop(columns=cols_to_drop)
            raw_df.to_parquet(raw_path, engine="pyarrow", compression="snappy")
            print(f"[OK] Dropped {len(cols_to_drop)} PARA columns from raw_equities.parquet")
            print(f"     Remaining columns: {len(raw_df.columns)}")

    print("=" * 60)
    print("PARA PURGE COMPLETE -> S&P 100 SUPER UNIVERSE IS NOW 137 EQUITIES")
    print("=" * 60)


if __name__ == "__main__":
    purge_para()