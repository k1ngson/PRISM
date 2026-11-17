"""
Unit Test: tests/test_optimizer.py
Validates convex QP optimization constraints:
- Dollar neutrality (sum == 0)
- Beta neutrality (betas @ w == 0)
- Single stock bounds (|w_i| <= 5%)
- Gross leverage (|w|_1 <= 100%)
- Risk mask hard zeroing
"""

import numpy as np
import pandas as pd
from prism.optimization.optimizer import PrismOptimizer


def test_optimizer_constraints():
    np.random.seed(42)
    tickers = [f"STK_{i}" for i in range(20)]
    sectors = ["XLK", "XLF", "XLV", "XLY"]
    stock_sector_map = {tk: sectors[i % len(sectors)] for i, tk in enumerate(tickers)}

    # Mock historical residuals (60 days, 20 stocks)
    hist_residuals = pd.DataFrame(
        np.random.normal(0, 0.015, size=(60, 20)),
        columns=tickers
    )

    # Mock Z-scores: half oversold (-), half overbought (+)
    z_values = np.linspace(-2.5, 2.5, 20)
    z_scores = pd.Series(z_values, index=tickers)

    # Mock betas centered around 1.0
    betas = pd.Series(np.random.uniform(0.8, 1.2, size=20), index=tickers)

    # Mock Risk Mask: Disqualify the first stock (STK_0)
    risk_mask = pd.Series(True, index=tickers)
    risk_mask.iloc[0] = False

    optimizer = PrismOptimizer(
        risk_aversion=0.75,
        turnover_penalty=0.0002,
        single_stock_cap=0.05,
        sector_cap=0.05,
        gross_leverage_max=1.00
    )

    opt_weights = optimizer.optimize_cross_section(
        z_scores=z_scores,
        market_betas=betas,
        historical_residuals=hist_residuals,
        stock_sector_map=stock_sector_map,
        prev_weights=None,
        risk_mask=risk_mask
    )

    w_arr = opt_weights.to_numpy()

    # 1. Check Risk Mask hard purge
    assert opt_weights.iloc[0] == 0.0, "Disqualified asset must have exactly 0.0 weight"

    # 2. Check Dollar Neutrality: sum(w) == 0
    assert np.isclose(np.sum(w_arr), 0.0, atol=1e-4), f"Dollar neutrality violated: {np.sum(w_arr)}"

    # 3. Check Beta Neutrality: beta @ w == 0
    beta_exposure = betas.to_numpy() @ w_arr
    assert np.isclose(beta_exposure, 0.0, atol=1e-4), f"Beta neutrality violated: {beta_exposure}"

    # 4. Check Single Stock Cap: |w_i| <= 5%
    assert np.all(np.abs(w_arr) <= 0.05 + 1e-5), "Single stock cap violated"

    # 5. Check Gross Leverage: sum(|w_i|) <= 100%
    assert np.sum(np.abs(w_arr)) <= 1.00 + 1e-4, "Gross leverage cap violated"

    print("Convex QP Optimizer unit test passed successfully.")


if __name__ == "__main__":
    test_optimizer_constraints()