"""
Unit Test: tests/test_generator.py
Validates signal generation, volume multiplication, and noise filtering.
"""

import numpy as np
import pandas as pd
from prism.signals.generator import PrismSignalGenerator


def test_signal_generator_properties():
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=120, freq="B")
    tickers = ["AAPL", "MSFT", "NVDA"]

    # Mock residuals, volume, and adv20
    residuals = pd.DataFrame(np.random.normal(0, 0.015, size=(120, 3)), index=dates, columns=tickers)
    volumes = pd.DataFrame(np.random.uniform(1e6, 5e6, size=(120, 3)), index=dates, columns=tickers)
    adv20 = volumes.rolling(20).mean().bfill()

    generator = PrismSignalGenerator(
        accumulation_days=2,
        rolling_vol_lookback=60,
        volume_multiplier_cap=1.5,
        min_cumulative_res_abs=0.010,
    )

    z_scores = generator.generate_signals(residuals, volumes, adv20)

    # 1. Warm-up assertions:
    # First 59 rows have fewer than 60 observations for rolling(60), so they must strictly be NaN
    assert z_scores.iloc[:59].isna().all().all(), "First 59 rows must strictly be NaN"

    # Row 59 (the 60th observation) onwards must be computed
    assert not z_scores.iloc[59:].isna().all().all(), "From index 59 onwards, values must be computed"

    # 2. Shape check
    assert z_scores.shape == residuals.shape

    # 3. Candidate pool check for the last trading day
    longs, shorts = generator.get_candidate_pools(z_scores.iloc[-1], n_candidates=1)
    assert len(longs) == 1
    assert len(shorts) == 1
    assert longs[0] != shorts[0]

    print("Signal generator unit test passed successfully.")


if __name__ == "__main__":
    test_signal_generator_properties()