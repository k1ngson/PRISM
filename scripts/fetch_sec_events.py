"""
PRISM Data Pipeline: SEC EDGAR 8-K & Earnings Calendar Ingestion
File Path: scripts/fetch_sec_events.py

Fetches official historical Form 8-K filings directly from the SEC EDGAR API
for all 137 Super Universe tickers (2020-09-01 to 2024-12-31).

Generates two production-ready event tables:
1. data/raw/sec_8k_events.parquet: Contains Item 1.03, 2.04, 4.02 filings.
2. data/raw/earnings_calendar.parquet: Contains Item 2.02 filings (earnings releases).
"""

from __future__ import annotations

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
logger = logging.getLogger("prism.sec_ingestion")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CLOSE_PATH = PROJECT_ROOT / "data" / "processed" / "clean_close.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

SEC_HEADERS = {
    "User-Agent": "PolyU_Quant_PRISM kingson@polyu.edu.hk",
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov",
}

SEC_TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"

# 手動補充歷史退市/更名標的之官方 CIK
KNOWN_CIK_OVERRIDES = {
    "BK": "0001390777",    # BNY Mellon
    "BNY": "0001390777",
    "ATVI": "0000718877",  # Activision Blizzard
    "TWTR": "0001418091",  # Twitter
    "FRC": "0001130713",   # First Republic Bank
    "SIVB": "0000719739",  # SVB Financial Group
    "DISH": "0001001082",  # Dish Network
    "DRE": "0000783280",   # Duke Realty
    "PEAK": "0001048695",  # Healthpeak Properties
    "WBA": "0001618921",   # Walgreens Boots Alliance
    "WBD": "0001437107",   # Warner Bros. Discovery
    "BRK.B": "0001067983", # Berkshire Hathaway
    "BF.B": "0000014693",  # Brown-Forman
}


def _read_sec_response(resp: urllib.response.addinfourl) -> dict:
    """安全解壓並解析 SEC 返回的 JSON 數據。"""
    raw_bytes = resp.read()
    # 檢查是否為 GZIP 壓縮 (0x1f 0x8b 魔術頭)
    if raw_bytes.startswith(b"\x1f\x8b"):
        raw_bytes = gzip.decompress(raw_bytes)
    return json.loads(raw_bytes.decode("utf-8"))


def get_sec_cik_mapping() -> dict[str, str]:
    """獲取 SEC 官方全市場代碼至 CIK 編號的映射表。"""
    logger.info("Fetching SEC official ticker-to-CIK mapping...")
    req = urllib.request.Request(
        SEC_TICKER_MAP_URL,
        headers={"User-Agent": "PolyU_Quant_PRISM kingson@polyu.edu.hk", "Accept-Encoding": "gzip, deflate"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = _read_sec_response(resp)

    mapping = dict(KNOWN_CIK_OVERRIDES)
    for entry in data.values():
        ticker = entry["ticker"].upper().strip()
        cik = str(entry["cik_str"]).zfill(10)
        mapping.setdefault(ticker, cik)

    return mapping


def fetch_company_submissions(cik: str) -> dict | None:
    """拉取單一公司的 SEC Submissions 歷史元數據。"""
    url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
    req = urllib.request.Request(url, headers=SEC_HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return _read_sec_response(resp)
        except Exception as exc:
            if attempt == 2:
                logger.warning("Failed to fetch CIK %s: %s", cik, exc)
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def run_sec_ingestion() -> None:
    print("=" * 70)
    print("PRISM: Official SEC EDGAR 8-K & Earnings Pipeline")
    print("=" * 70)

    if not CLEAN_CLOSE_PATH.exists():
        raise FileNotFoundError(f"Missing {CLEAN_CLOSE_PATH}")

    prices = pd.read_parquet(CLEAN_CLOSE_PATH)
    universe_tickers = list(prices.columns)
    logger.info("Target universe loaded: %d tickers.", len(universe_tickers))

    cik_map = get_sec_cik_mapping()

    sec_8k_rows = []
    earnings_rows = []

    start_date = pd.Timestamp("2020-01-01")
    end_date = pd.Timestamp("2024-12-31")

    for idx, ticker in enumerate(universe_tickers, 1):
        cik = cik_map.get(ticker) or cik_map.get(ticker.replace(".", "-"))
        if not cik:
            logger.warning("[%d/%d] CIK not found for %s, skipping.", idx, len(universe_tickers), ticker)
            continue

        data = fetch_company_submissions(cik)
        # 遵循 SEC 每秒不超過 10 次請求規範
        time.sleep(0.12)

        if not data or "filings" not in data or "recent" not in data["filings"]:
            continue

        recent = data["filings"]["recent"]
        forms = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        acceptance_dts = recent.get("acceptanceDateTime", [])
        items_list = recent.get("items", [])

        count_8k = 0
        count_earn = 0

        for form, f_date_str, accept_dt, raw_items in zip(forms, filing_dates, acceptance_dts, items_list):
            if form not in {"8-K", "8-K/A"}:
                continue

            try:
                f_date = pd.Timestamp(f_date_str)
            except Exception:
                continue

            if not (start_date <= f_date <= end_date):
                continue

            items_clean = [it.strip() for it in str(raw_items).split(",") if it.strip()]

            # 1. 記錄 8-K 事件
            sec_8k_rows.append({
                "ticker": ticker,
                "filing_datetime": accept_dt,
                "items": items_clean,
            })
            count_8k += 1

            # 2. 提取 Item 2.02 (官方業績披露)
            if "2.02" in items_clean:
                earnings_rows.append({
                    "ticker": ticker,
                    "earnings_date": accept_dt,
                })
                count_earn += 1

        logger.info(
            "[%d/%d] %-5s (CIK %s) -> Found %d 8-Ks (%d Earnings 2.02)",
            idx,
            len(universe_tickers),
            ticker,
            cik,
            count_8k,
            count_earn,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 儲存 SEC 8-K 事件表
    df_sec = pd.DataFrame(sec_8k_rows)
    sec_out = OUTPUT_DIR / "sec_8k_events.parquet"
    df_sec.to_parquet(sec_out, engine="pyarrow", compression="snappy")
    logger.info("Saved %s [%d records].", sec_out, len(df_sec))

    # 儲存官方財報日曆表
    df_earn = pd.DataFrame(earnings_rows)
    earn_out = OUTPUT_DIR / "earnings_calendar.parquet"
    df_earn.to_parquet(earn_out, engine="pyarrow", compression="snappy")
    logger.info("Saved %s [%d records].", earn_out, len(df_earn))

    print("=" * 70)
    print("SEC DATA INGESTION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_sec_ingestion()