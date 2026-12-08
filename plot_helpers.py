"""Plotting helpers for JD.com review rating distortion analysis.

Keeps styling, callout annotations, and axis formatting modular while the
main notebook PDF displays the core data, modeling, and plotting logic.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


def style_panels(
    fig: plt.Figure,
    ax1: plt.Axes,
    ax2: plt.Axes,
    pct5: float,
    cutoff: float = 0.35,
) -> None:
    """Apply labels, 5-star callout box, legend, and clean framing to both panels."""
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
    ax2.set(
        title="B. Longer reviews predict slightly lower ratings",
        xlabel="Sentiment score",
        ylabel="Predicted star rating",
        ylim=(3.15, 4.75),
    )
    ax2.legend(frameon=True, fontsize=8.2, loc="lower right")
    sns.despine(fig)
    fig.tight_layout()
