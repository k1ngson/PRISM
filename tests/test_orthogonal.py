"""
Unit Test: tests/test_orthogonal.py
Validates numerical stability and mathematical properties of the orthogonal extractor.
"""

import numpy as np
import pandas as pd
from prism.signals.orthogonal import OrthogonalResidualExtractor


def test_orthogonal_residual_properties():
    # 1. Setup mock environment: 100 days, 10 stocks, 2 sectors
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    tickers = [f"STK_{i}" for i in range(10)]
    sector_etfs = ["XLK", "XLF"]

    market_returns = pd.Series(np.random.normal(0.0005, 0.012, size=100), index=dates)
    sector_returns = pd.DataFrame(
        np.random.normal(0.0004, 0.015, size=(100, 2)),
        index=dates,
        columns=sector_etfs,
    )
    stock_returns = pd.DataFrame(
        np.random.normal(0.0003, 0.020, size=(100, 10)),
        index=dates,
        columns=tickers,
    )
    stock_sector_map = {f"STK_{i}": ("XLK" if i < 5 else "XLF") for i in range(10)}

    # 2. Run extraction
    extractor = OrthogonalResidualExtractor(lookback_days=60, ewma_half_life=30)
    residuals, betas = extractor.extract_residuals(
        stock_returns, market_returns, sector_returns, stock_sector_map
    )

    # 3. Assertions
    # Property A: First 60 rows must be strictly NaN (warm-up phase)
    assert residuals.iloc[:60].isna().all().all(), "Lookback window must not contain residuals"
    assert betas.iloc[:60].isna().all().all(), "Lookback window must not contain betas"

    # Property B: Subsequent days must be valid finite floats
    assert not residuals.iloc[60:].isna().any().any(), "Valid periods should not contain NaNs"
    assert not betas.iloc[60:].isna().any().any(), "Valid periods should not contain NaNs"

    # Property C: Shape alignment
    assert residuals.shape == stock_returns.shape
    assert betas.shape == stock_returns.shape
    print("All mathematical validation checks passed successfully.")


if __name__ == "__main__":
    test_orthogonal_residual_properties()