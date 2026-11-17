"""
PRISM: SEC Submissions Patch for High-Frequency Issuers & Mapped Tickers
File Path: scripts/patch_sec_remaining.py
"""
import gzip
import json
import logging
from pathlib import Path
import time
import urllib.request
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("prism.sec_patch")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
SEC_PATH = OUTPUT_DIR / "sec_8k_events.parquet"
EARN_PATH = OUTPUT_DIR / "earnings_calendar.parquet"

SEC_HEADERS = {
    "User-Agent": "PolyU_Quant_PRISM kingson@polyu.edu.hk",
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov",
}

# 修正精確的主體 CIK
TARGET_CIKS = {
    "JPM": "0000019617",  # JPMorgan Chase
    "BAC": "0000070858",  # Bank of America
    "GS": "0000886982",   # Goldman Sachs
    "MS": "0000895421",   # Morgan Stanley
    "C": "0000831001",    # Citigroup
    "WFC": "0000072971",  # Wells Fargo
    "BLK": "0001364742",  # BlackRock
    "XOM": "0000034088",  # Exxon Mobil
    "TWX": "0001105705",  # Time Warner (Historical)
}


def _fetch_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
                if raw.startswith(b"\x1f\x8b"):
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def patch_remaining_tickers() -> None:
    print("=" * 70)
    print("PRISM: Patching 9 Remaining Tickers via SEC Pagination")
    print("=" * 70)

    start_date = pd.Timestamp("2020-01-01")
    end_date = pd.Timestamp("2024-12-31")

    new_8k = []
    new_earn = []

    for ticker, cik in TARGET_CIKS.items():
        base_url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
        meta = _fetch_json(base_url)
        time.sleep(0.12)

        if not meta or "filings" not in meta:
            continue

        containers = []
        if "recent" in meta["filings"]:
            containers.append(meta["filings"]["recent"])

        # 檢索歷史分頁檔案
        files = meta["filings"].get("files", [])
        for f_meta in files:
            fname = f_meta.get("name")
            if fname:
                page_url = f"https://data.sec.gov/submissions/{fname}"
                pdata = _fetch_json(page_url)
                time.sleep(0.12)
                if pdata:
                    containers.append(pdata)

        count_8k = 0
        count_earn = 0

        for container in containers:
            forms = container.get("form", [])
            filing_dates = container.get("filingDate", [])
            accept_dts = container.get("acceptanceDateTime", [])
            items_list = container.get("items", [])

            for form, f_str, a_dt, raw_it in zip(forms, filing_dates, accept_dts, items_list):
                if form not in {"8-K", "8-K/A"}:
                    continue
                try:
                    f_date = pd.Timestamp(f_str)
                except Exception:
                    continue
                if not (start_date <= f_date <= end_date):
                    continue

                items_clean = [it.strip() for it in str(raw_it).split(",") if it.strip()]

                new_8k.append({
                    "ticker": ticker,
                    "filing_datetime": a_dt,
                    "items": items_clean,
                })
                count_8k += 1

                if "2.02" in items_clean:
                    new_earn.append({
                        "ticker": ticker,
                        "earnings_date": a_dt,
                    })
                    count_earn += 1

        logger.info("Patched %-4s (CIK %s) -> Found %d 8-Ks (%d Earnings 2.02)", ticker, cik, count_8k, count_earn)

    # 讀取現有事件並合併去重
    if SEC_PATH.exists():
        df_sec = pd.read_parquet(SEC_PATH)
        df_sec_combined = pd.concat([df_sec, pd.DataFrame(new_8k)], ignore_index=True)
        df_sec_combined.drop_duplicates(subset=["ticker", "filing_datetime"], inplace=True)
        df_sec_combined.to_parquet(SEC_PATH, engine="pyarrow", compression="snappy")
        logger.info("Updated %s: total records = %d", SEC_PATH.name, len(df_sec_combined))

    if EARN_PATH.exists():
        df_earn = pd.read_parquet(EARN_PATH)
        df_earn_combined = pd.concat([df_earn, pd.DataFrame(new_earn)], ignore_index=True)
        df_earn_combined.drop_duplicates(subset=["ticker", "earnings_date"], inplace=True)
        df_earn_combined.to_parquet(EARN_PATH, engine="pyarrow", compression="snappy")
        logger.info("Updated %s: total records = %d", EARN_PATH.name, len(df_earn_combined))

    print("=" * 70)
    print("REMAINING TICKERS PATCH COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    patch_remaining_tickers()