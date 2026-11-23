# PRISM: Pure Residual Idiosyncratic StatArb Model

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Solver: Clarabel](https://img.shields.io/badge/Solver-Clarabel%20SOCP-green.svg)](https://oxfordcontrol.github.io/ClarabelDocs/)
[![Universe: S&P 100](https://img.shields.io/badge/Universe-S%26P%20100%20(PIT)-orange.svg)]()
[![PIT Violations: 0](https://img.shields.io/badge/Lookahead%20Bias-0%20Violations-brightgreen.svg)]()

**PRISM** is an institutional-grade, market-neutral statistical arbitrage engine engineered for modern mega-cap U.S. equities (S&P 100). Evaluated across **1,088 trading sessions (September 2020 – December 2024; 141,592 stock-days)** under strict zero-lookahead Point-in-Time (PIT) controls, PRISM isolates transient, non-informational liquidity dislocations from permanent fundamental repricing using factor orthogonalization, a four-layer bidirectional event risk gatekeeper, dimensionally-aligned convex quadratic programming, and discrete exchange auction execution.

---

## 1. Empirical Performance & Risk Gatekeeper Attribution

To isolate the economic value of fundamental risk filtering, PRISM (**Config B Production**) is benchmarked against an **Unconstrained Baseline** (identical alpha signals, QP optimizer, and execution frictions, but with all four risk gates bypassed). Both models deduct full institutional execution costs (clearing fees, $1.5\,\text{bps}$ effective half-spread, $35\,\text{bps}$ short borrow rate, and Almgren-Chriss square-root market impact).

| Quantitative Metric | Unconstrained Baseline | PRISM Production (Config B) | Delta ($\Delta$) | Economic & Microstructural Attribution |
| :--- | :---: | :---: | :---: | :--- |
| **Annualized Return (CAGR)** | $-4.40\%$ | **$+0.26\%$** | $+4.66\%$ | Converts friction-eroded deficit into positive net alpha |
| **Annualized Volatility** | $3.65\%$ | **$2.00\%$** | $-1.65\%$ | Variance compressed by $45.2\%$ via tail-event filtering |
| **Raw Sharpe Ratio (0% Rf)** | $-1.21$ | **$+0.14$** | $+1.35$ | Surpasses real-world institutional execution hurdle |
| **Maximum Drawdown (MDD)** | $18.33\%$ | **$4.20\%$** | **$-14.13\%$** | **Drawdown compressed by $77.1\%$** across 2021–2022 tightening |
| **Sortino / Calmar Ratio** | $-1.24$ / $-0.24$ | **$+0.16$** / **$+0.06$** | $+1.40$ / $+0.30$ | Truncation of left-tail corporate collapse risk |
| **Total Closed Trades** | $2,118$ | **$1,819$** | $-299$ | Eliminates $299$ toxic corporate-action & earnings traps |
| **Trade Win Rate** | $51.42\%$ | **$53.71\%$** | $+2.29\%$ | Pure liquidity-reversion accuracy above $53\%$ |
| **Total Execution Friction** | $\$821,119.93$ | **$\$677,924.81$** | $-\$143,195.12$ | Direct friction savings via turnover & trap reduction |
| **Gross Idiosyncratic Alpha** | $-\$944,560.36$ | **$+\$790,663.87$** | $+\$1,735,224.22$ | Rescues gross edge from informed adverse momentum |
| **Estimated Net PnL** | $-\$1,765,680.29$ | **$+\$112,739.06$** | **$+\$1,878,419.34$** | **Net capital preserved by 4-layer risk gatekeeper** |
| **Stationary MC 99% MDD** | $23.32\%$ | **$8.07\%$** | $-15.25\%$ | $10,000$ block-bootstrap resamples ($B=5$ trades) |
| **PIT Bias Violations** | $0$ | **$0$** | $0$ | Strict dynamic constituent & timestamp compliance |

> **Sub-Period Monetary Regime Dynamics:** Under Nagel's (2012) cost-of-capital framework, PRISM weathered the 2020–2022 zero-rate & aggressive tightening cycle with a bounded $4.20\%$ MDD, before accelerating during the 2023–2024 restrictive rate regime ($>5.25\%$) to achieve a **$+2.78\%$ CAGR**, **$+1.38$ Sharpe ratio**, and **$1.22\%$ MDD**.

---

## 2. Visual Diagnostics

<p align="center">
  <img src="reports/paper_assets/figures/fig2_production_vs_baseline.png" width="85%" alt="Cumulative Equity and Drawdown Profile">
  <br>
  <em><b>Figure 1:</b> Cumulative normalized equity and underwater drawdown trajectories comparing PRISM Production (Config B) against the Unconstrained Baseline across 2020–2024.</em>
</p>

<p align="center">
  <img src="reports/tearsheet.png" width="85%" alt="PRISM Master Verification Tearsheet">
  <br>
  <em><b>Figure 2:</b> Four-panel production verification tearsheet: NAV curve, underwater drawdown, 10,000-path Stationary Block Bootstrap MDD distribution, and dynamic gross/net leverage audit.</em>
</p>

---

## 3. System Architecture (Four Core Pillars)

1. **Two-Step EWMA WLS Orthogonalization ($\mathrm{VIF} \equiv 1.0$):**
   * Purges systematic market (`SPY`) and 11 GICS sector ETF exposures via sequential Gram-Schmidt weighted least squares ($L_{\text{reg}} = 60$ days, half-life $= 30$ days), preventing macro sector rotations from contaminating single-stock residuals.
   * Signals are volume-scaled and standardized into 2-day cumulative dislocation scores ($`\tilde{Z}_{i,t}`$), targeting the empirical $T+2$ reversion peak at $`\vert{}\tilde{Z}_{i,t}\vert{} \ge 2.40`$ ($+4.95\,\text{bps}$ spread).
2. **Four-Layer Bidirectional Risk Gatekeeper & The Invariance Property:**
   * Evaluated strictly at **15:45 EST** prior to order generation across **141,592 stock-days** (137 historical constituents), achieving an **82.89% net clearance rate** (17.11% toxic purge) with **2,645 cross-layer synergistic activations**:
     * **Layer 1 (Overnight Gap Gate):** Suspends assets with $`\vert{}\text{Open}_t / \text{Close}_{t-1} - 1\vert{} \ge 0.035`$ (6.25% excluded).
     * **Layer 2 (Earnings Blackout):** Enforces a $[T-2, T+1]$ quarantine around 2,558 official SEC 8-K Item 2.02 disclosures to avoid PEAD drift (7.66% excluded).
     * **Layer 3 (SEC Form 8-K Distress & M&A):** Blocks bankruptcy/restatements (Items 1.03, 2.04, 4.02, 8.01) on the long leg and cash buyout squeezes (Items 1.01, 5.01) on the short leg with a 20-day cooldown (0.17% excluded).
     * **Layer 4 (Institutional Sentiment Cutoff):** Anchors news sentiment at **15:30 EST** (same-day cutoff) and filters operational distress at $\text{Score} \le -0.60$ (4.80% excluded).
3. **Dimensionally-Aligned Convex QP Optimization (Clarabel SOCP):**
   * Maps dimensionless $Z$-scores into physical expected basis-point returns ($`\mu_{i,t} = -\kappa \cdot \sigma_{e,i,t} \cdot \tilde{Z}_{i,t}`$, $\kappa=0.35$) to match $L_1$ turnover penalties ($\gamma = 2\,\text{bps}$) and Ledoit-Wolf shrinkage covariance ($\boldsymbol{\Sigma}_t$).
   * Enforces six institutional constraints: Dollar Neutrality ($\vert{}\sum w_i\vert{} \le 0.02$), Beta Neutrality ($\vert{}\boldsymbol{\beta}^T \boldsymbol{w}\vert{} \le 0.03$), GICS Sector Cap ($\le 12$%), Gross Leverage ($\le 100$%), Single-Stock Cap ($\le 8$%), and a Hard Candidate Mask ($w_i = 0$ for non-qualified assets) to eliminate ghost hedging.
4. **Discrete Dual-Auction Lifecycle State Machine:**
   * Eliminates continuous intraday algorithmic slicing drag (*intraday bleed* of $-220\,\text{bps}$) by executing exclusively in official exchange auctions: **16:00 EST Market-on-Close (MOC)** entry, adaptive **$T+1$ 09:30 EST Market-on-Open (MOO)** early profit-taking ($\ge \max(0.20\vert{}S_{\text{entry}}\vert{}, 40\,\text{bps})$), and unconditional **$T+2$ 09:30 EST MOO** terminal exit.

---

## 4. Repository Structure

```text
PRISM/
├── src/
│   └── prism/
│       ├── data/
│       │   ├── loader.py            # Point-in-time universe & market data ingestion
│       │   └── preprocessor.py      # Corporate action alignment & causal safety locks
│       ├── signals/
│       │   ├── orthogonal.py        # Two-step EWMA WLS factor decomposition (VIF=1.0)
│       │   └── generator.py         # Volume-scaled cumulative Z-score signal engine
│       ├── risk/
│       │   ├── gap_detector.py      # Layer 1: Overnight microstructural gap filter
│       │   ├── earnings.py          # Layer 2: SEC 8-K Item 2.02 blackout window
│       │   ├── sec_8k.py            # Layer 3: Insolvency & M&A squeeze circuit breaker
│       │   ├── nlp_sentiment.py     # Layer 4: 15:30 EST causal sentiment & FinBERT pipeline
│       │   └── filter.py            # Master bidirectional gatekeeper & audit aggregator
│       ├── optimization/
│       │   └── optimizer.py         # Clarabel SOCP solver with 6 neutrality constraints
│       ├── backtest/
│       │   ├── execution.py         # MOC/MOO auction pricing & Almgren-Chriss impact model
│       │   └── engine.py            # Event-driven backtest state machine & NAV ledger
│       └── analytics/
│           ├── metrics.py           # DSR, Stationary Block Bootstrap MC & regime metrics
│           └── visualizer.py        # Tearsheet & diagnostic figure generation
├── notesbooks/
│   └── 02_prototype_sandbox.ipynb   # Empirical diagnostics & threshold calibration sandbox
├── reports/
│   └── paper_assets/                # Publication-ready figures and empirical tables
├── requirements.txt                 # Reproducible Python environment dependencies
└── .gitignore                       # Strict exclusion of proprietary/commercial datasets
```

---

## 5. Disclaimer

This repository and accompanying research manuscript are provided strictly for academic and quantitative research purposes. Nothing herein constitutes investment advice, solicitation, or an offer to buy or sell any financial instrument.
