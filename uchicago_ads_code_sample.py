# JD.com consumer review analysis (Python)
# Source: Hugging Face dirtycomputer/JD_review (pre-scored with SnowNLP)
# Repo: https://github.com/ChrissyLing/jd-review-analytics
# Demo: https://jd-review-analytics-fw3f.vercel.app

from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "jd_reviews_scored.csv"
FIG_PATH = BASE_DIR / "outputs" / "review_distortion.svg"
SENTIMENT_CUTOFF = 0.35


def load_and_wrangle(
    csv_path: Path, sent_cutoff: float = SENTIMENT_CUTOFF
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Load CSV, clean anomalies, downcast dtypes, and scale on primary split."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset missing: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]

    # Parse Unix timestamps and numeric columns before domain filtering
    df["review_id"] = df["review_id"].astype("string")
    df["review_date"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    df["review_text"] = df["review_text"].astype("string").str.strip()
    df["review_length"] = df["review_text"].str.len()

    # Drop duplicates, invalid values, and 42 corrupted pre-2004 timestamps
    clean = (
        df.drop_duplicates(subset=["review_id"])
        .dropna(subset=["rating", "sentiment_score", "review_length", "review_date"])
        .query("1 <= rating <= 5 and 0 <= sentiment_score <= 1 and review_length >= 2")
        .loc[lambda d: d["review_date"] >= "2004-01-01"]
        .copy()
    )
    # Trim top 1% lengths using primary split only (fixed 30k/40k random split)
    p99 = float(clean.loc[clean["split"] == "primary", "review_length"].quantile(0.99))
    clean = clean[clean["review_length"] <= p99].copy()

    # Verify integer ratings, then downcast dtypes to reduce memory (~16 MB)
    assert (clean["rating"] % 1 == 0).all(), "Non-integer rating detected."
    star_dtype = pd.CategoricalDtype(categories=[1, 2, 3, 4, 5], ordered=True)
    clean["rating_int"] = clean["rating"].astype("int8")
    clean["rating_cat"] = clean["rating_int"].astype(star_dtype)
    clean["sentiment_score"] = clean["sentiment_score"].astype("float32")
    clean["review_length"] = clean["review_length"].astype("float32")
    clean["split"] = clean["split"].astype("category")
    clean["hidden_complaint"] = (clean["rating_int"] == 5) & (
        clean["sentiment_score"] < sent_cutoff
    )

    prim = clean[clean["split"] == "primary"]
    scalers = {
        "p99": p99,
        "mu_s": float(prim["sentiment_score"].mean()),
        "sd_s": float(prim["sentiment_score"].std()),
        "mu_l": float(prim["review_length"].mean()),
        "sd_l": float(prim["review_length"].std()),
        "p25_l": float(prim["review_length"].quantile(0.25)),
        "p75_l": float(prim["review_length"].quantile(0.75)),
    }
    sent_z = (clean["sentiment_score"] - scalers["mu_s"]) / scalers["sd_s"]
    len_z = (clean["review_length"] - scalers["mu_l"]) / scalers["sd_l"]
    clean["interaction_z"] = (sent_z * len_z).astype("float32")
    return clean.reset_index(drop=True), scalers


def fit_hc3_and_validate(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Fit HC3 robust OLS with centered VIFs on primary; validate on holdout."""
    feats = ["sentiment_score", "review_length", "interaction_z"]
    if train.empty or holdout.empty:
        raise ValueError("Train and holdout splits must both be non-empty.")

    X_tr = sm.add_constant(train[feats].astype(float))
    X_ho = sm.add_constant(holdout[feats].astype(float))
    fit = sm.OLS(train["rating_int"].astype(float), X_tr).fit(cov_type="HC3")
    # Pass full X_tr (including const) so VIFs are properly centered
    vifs = [variance_inflation_factor(X_tr.values, i) for i in range(1, X_tr.shape[1])]
    p_fmt = ["<0.0001" if p < 1e-4 else f"{p:.4f}" for p in fit.pvalues]
    summary = pd.DataFrame(
        {"Coef": fit.params, "HC3_SE": fit.bse, "t_stat": fit.tvalues,
         "p_val": p_fmt, "VIF": [np.nan] + vifs},
        index=["const"] + feats,
    )
    preds, y_ho = fit.predict(X_ho), holdout["rating_int"].astype(float)
    rmse = float(np.sqrt(np.mean((y_ho - preds) ** 2)))
    ho_r2 = float(1.0 - np.sum((y_ho - preds) ** 2) / np.sum((y_ho - y_ho.mean()) ** 2))
    return summary, {"train_r2": float(fit.rsquared), "holdout_r2": ho_r2, "rmse": rmse}


def quantify_rating_distortion(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize share and length of flagged 5-star reviews by split."""
    five = df[df["rating_int"] == 5]
    flag = five["hidden_complaint"]
    return five.groupby("split", observed=True).agg(
        n_5star=("review_id", "count"),
        distorted_pct=("hidden_complaint", lambda s: 100.0 * s.mean()),
        avg_len_normal=("review_length", lambda s: s[~flag.loc[s.index]].mean()),
        avg_len_distorted=("review_length", lambda s: s[flag.loc[s.index]].mean()),
    ).round(2)


def plot_results(
    df: pd.DataFrame, coefs: pd.DataFrame, scalers: Dict[str, float],
    out_path: Path, cutoff: float = SENTIMENT_CUTOFF,
) -> None:
    """Save vector SVG figure: sentiment distribution and length interaction."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.02)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.45), dpi=300)

    pct5 = 100.0 * df.loc[df["rating_int"] == 5, "hidden_complaint"].mean()
    sns.violinplot(data=df, x="rating_cat", y="sentiment_score", ax=ax1,
                   inner="quartile", cut=0, color="#4C72B0", alpha=0.75, linewidth=0.9)
    ax1.axhline(cutoff, color="#C44E52", ls="--", lw=1.2)
    ax1.axhspan(0, cutoff, color="#C44E52", alpha=0.07)
    ax1.annotate(
        f"Score < {cutoff:.2f}\n({pct5:.1f}% of 5-star)",
        xy=(3.96, 0.16), xytext=(2.18, 0.50),
        arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.1,
                        connectionstyle="arc3,rad=0.16"),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C44E52", lw=0.8),
        fontsize=8.1, fontweight="bold", color="#9E2A2B",
    )
    ax1.set(title=f"A. {pct5:.1f}% of 5-star reviews score below {cutoff:.2f}",
            xlabel="Star rating", ylabel="SnowNLP sentiment [0, 1]", ylim=(-0.02, 1.04))

    grid = np.linspace(0.05, 0.98, 100)
    b0, b1, b2, b3 = coefs["Coef"].astype(float).values
    curves = [
        ("Short", "P25", scalers["p25_l"], "#2A9D8F", "-"),
        ("Long", "P75", scalers["p75_l"], "#E76F51", "--"),
    ]
    for name, pct, lval, color, ls in curves:
        z_s = (grid - scalers["mu_s"]) / scalers["sd_s"]
        z_l = (lval - scalers["mu_l"]) / scalers["sd_l"]
        y_hat = b0 + b1 * grid + b2 * lval + b3 * (z_s * z_l)
        ax2.plot(grid, y_hat, label=f"{name} ({pct} = {lval:.0f} chars)",
                 color=color, ls=ls, lw=2.0)
    ax2.set(title="B. Longer reviews predict slightly lower ratings",
            xlabel="Sentiment score", ylabel="Predicted star rating", ylim=(3.15, 4.75))
    ax2.legend(frameon=True, fontsize=8.3, loc="lower right")
    sns.despine(fig)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    reviews, scalers = load_and_wrangle(DATA_PATH, SENTIMENT_CUTOFF)
    mem_mb = reviews.memory_usage(deep=True).sum() / (1024 ** 2)
    dmin, dmax = reviews["review_date"].min().date(), reviews["review_date"].max().date()
    counts = reviews["split"].value_counts().to_dict()
    print(f"Cleaned N = {len(reviews):,} | Splits: {counts} | RAM: {mem_mb:.1f} MB")
    print(f"Date range: {dmin} to {dmax} | Primary P99 trim <= {scalers['p99']:.0f} chars")

    primary = reviews[reviews["split"] == "primary"]
    holdout = reviews[reviews["split"] == "holdout"]
    ols_tbl, perf = fit_hc3_and_validate(primary, holdout)
    dist_tbl = quantify_rating_distortion(reviews)
    plot_results(reviews, ols_tbl, scalers, FIG_PATH, SENTIMENT_CUTOFF)

    print("\n[Table 1] OLS with HC3 SE (Primary fit -> Holdout validation)")
    print(ols_tbl.to_string(float_format=lambda x: f"{x:8.4f}"))
    print(
        f"Primary R2 = {perf['train_r2']:.4f} | "
        f"Holdout R2 = {perf['holdout_r2']:.4f} | Holdout RMSE = {perf['rmse']:.4f}"
    )
    print(f"\n[Table 2] 5-star reviews with sentiment < {SENTIMENT_CUTOFF:.2f}")
    print(dist_tbl.to_string(float_format=lambda x: f"{x:6.2f}"))
