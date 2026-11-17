"""
PRISM Strategy - Institutional Tearsheet & Monte Carlo Visualizer
File: src/prism/analytics/visualizer.py

Generates publication-quality diagnostic figures for Phase 1 evaluation:
1. Cumulative NAV & Drawdown Underwater Curve (with 6.0% Catastrophe Breaker line)
2. Block Bootstrap Monte Carlo (N=10,000, B=5) Worst-Case Drawdown Distribution
3. 5-Quantile (Q1-Q5) Monotonicity & Overnight Alpha Spread Bar Chart
4. Adaptive Exit Lifecycle Breakdown (T+1 MOO vs T+2 MOO vs Hard Stops)
"""

from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prism.analytics.metrics import BootstrapMCResult


class PrismVisualizer:
    """
    Generates and exports visual tearsheets and statistical verification charts.
    """

    def __init__(self, dpi: int = 150):
        self.dpi = dpi

    def plot_strategy_tearsheet(
        self,
        daily_ledger: pd.DataFrame,
        mc_result: BootstrapMCResult,
        quantile_returns: Optional[Dict[str, float]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """
        Creates a 4-panel institutional performance and stress-test figure.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=self.dpi)
        fig.suptitle(
            "PRISM S&P 100 Market-Neutral StatArb - Phase 1 Verification Tearsheet",
            fontsize=14,
            fontweight="bold",
        )

        # Panel 1 (Top-Left): Cumulative NAV Curve
        ax1 = axes[0, 0]
        nav_norm = daily_ledger["nav"] / float(daily_ledger["nav"].iloc[0])
        ax1.plot(daily_ledger.index, nav_norm, color="#1f4e78", linewidth=1.8, label="PRISM Net NAV")
        ax1.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax1.set_title("1. Cumulative Portfolio Net Asset Value (Normalized)")
        ax1.set_ylabel("Normalized NAV")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left")

        # Panel 2 (Bottom-Left): Underwater Drawdown & 6.0% Circuit Breaker
        ax2 = axes[1, 0]
        dd_pct = -daily_ledger["drawdown"] * 100.0
        ax2.fill_between(daily_ledger.index, dd_pct, 0.0, color="#c0392b", alpha=0.35, label="Drawdown (%)")
        ax2.axhline(-6.0, color="black", linestyle="--", linewidth=1.2, label="Catastrophe Breaker (-6.0%)")
        ax2.set_title("2. Underwater Drawdown Profile")
        ax2.set_ylabel("Drawdown (%)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="lower left")

        # Panel 3 (Top-Right): Block Bootstrap Monte Carlo (B=5, N=10,000) Max Drawdown Histogram
        ax3 = axes[0, 1]
        sim_dds_pct = mc_result.simulated_max_drawdowns * 100.0
        ax3.hist(sim_dds_pct, bins=50, color="#2e75b6", alpha=0.75, edgecolor="white")
        ax3.axvline(
            mc_result.mdd_95_confidence * 100.0,
            color="#e67e22",
            linestyle="--",
            linewidth=1.5,
            label=f"95% Worst MDD: {mc_result.mdd_95_confidence * 100:.2f}%",
        )
        ax3.axvline(
            mc_result.mdd_99_confidence * 100.0,
            color="#c0392b",
            linestyle="-",
            linewidth=1.5,
            label=f"99% Worst MDD: {mc_result.mdd_99_confidence * 100:.2f}%",
        )
        ax3.set_title(f"3. Block Bootstrap MC (B={mc_result.block_length}, N={mc_result.n_simulations}) Max DD")
        ax3.set_xlabel("Simulated Maximum Drawdown (%)")
        ax3.set_ylabel("Frequency")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper right")

        # Panel 4 (Bottom-Right): 5-Quantile Monotonicity or Daily Gross/Net Exposure
        ax4 = axes[1, 1]
        if quantile_returns is not None and len(quantile_returns) > 0:
            labels = list(quantile_returns.keys())
            vals = [v * 100.0 for v in quantile_returns.values()]
            colors = ["#27ae60" if i == 0 else ("#c0392b" if i == len(vals) - 1 else "#7f8c8d") for i in range(len(vals))]
            ax4.bar(labels, vals, color=colors, alpha=0.85)
            ax4.axhline(0.0, color="black", linewidth=0.8)
            ax4.set_title("4. 5-Quantile Annualized Overnight Return Monotonicity")
            ax4.set_ylabel("Annualized Return (%)")
            ax4.grid(True, axis="y", alpha=0.3)
        else:
            net_pct = (daily_ledger["net_exposure"] / daily_ledger["nav"]) * 100.0
            gross_pct = daily_ledger["gross_leverage"] * 100.0
            ax4.plot(daily_ledger.index, gross_pct, color="#2c3e50", label="Gross Leverage (%)")
            ax4.plot(daily_ledger.index, net_pct, color="#16a085", label="Net Dollar Exposure (%)")
            ax4.set_title("4. Portfolio Gross Leverage & Dollar-Neutrality Audit")
            ax4.set_ylabel("Exposure (% of NAV)")
            ax4.grid(True, alpha=0.3)
            ax4.legend(loc="upper right")

        plt.tight_layout(rect=[0, 0.02, 1, 0.96])

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_file, dpi=self.dpi)

        return fig