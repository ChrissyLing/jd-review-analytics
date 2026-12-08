"""Plotting helpers for JD.com review rating distortion analysis.

Keeps styling, curve helpers, and annotations modular so the 2-page PDF
stays readable at large font sizes.
"""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_interaction_and_style(
    fig: plt.Figure,
    ax1: plt.Axes,
    ax2: plt.Axes,
    df: pd.DataFrame,
    coefs: pd.Series,
    scalers: Dict[str, float],
    cutoff: float = 0.35,
) -> None:
    """Draw marginal OLS curves on ax2 and style both panels cleanly."""
    pct5 = 100.0 * df.loc[df["rating_int"] == 5, "flagged"].mean()
    ax1.axhline(cutoff, color="#C44E52", ls="--", lw=1.1)
    ax1.axhspan(0, cutoff, color="#C44E52", alpha=0.07)
    ax1.annotate(
        f"Score < {cutoff:.2f}\n({pct5:.1f}% of 5-star)",
        xy=(3.96, 0.16),
        xytext=(2.18, 0.50),
        arrowprops=dict(
            arrowstyle="->", color="#C44E52", lw=1.0, connectionstyle="arc3,rad=0.16"
        ),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C44E52", lw=0.8),
        fontsize=8.2,
        fontweight="bold",
        color="#9E2A2B",
    )
    ax1.set(
        title=f"A. {pct5:.1f}% of 5-star reviews score below {cutoff:.2f}",
        xlabel="Star rating",
        ylabel="SnowNLP sentiment [0, 1]",
        ylim=(-0.02, 1.04),
    )

    grid = np.linspace(0.05, 0.98, 100)
    b0, b1, b2, b3 = coefs.astype(float).values
    for name, pct, lval, col, ls in [
        ("Short", "P25", scalers["p25"], "#2A9D8F", "-"),
        ("Long", "P75", scalers["p75"], "#E76F51", "--"),
    ]:
        z_s = (grid - scalers["mu_s"]) / scalers["sd_s"]
        z_l = (lval - scalers["mu_l"]) / scalers["sd_l"]
        ax2.plot(
            grid,
            b0 + b1 * grid + b2 * lval + b3 * (z_s * z_l),
            label=f"{name} ({pct} = {lval:.0f} chars)",
            color=col,
            ls=ls,
            lw=2.0,
        )
    ax2.set(
        title="B. Longer reviews predict slightly lower ratings",
        xlabel="Sentiment score",
        ylabel="Predicted star rating",
        ylim=(3.15, 4.75),
    )
    ax2.legend(frameon=True, fontsize=8.2, loc="lower right")
    sns.despine(fig)
    fig.tight_layout()
