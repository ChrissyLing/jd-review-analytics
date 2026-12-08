"""Export real summary statistics and curated examples from jd_reviews_scored.csv for the interactive demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_CSV = BASE_DIR / "data" / "jd_reviews_scored.csv"
OUT_JSON = BASE_DIR / "demo" / "data.json"

CURATED_EXAMPLES = [
    {
        "review_id": "TRAIN_28585",
        "tag": "True rating distortion",
        "en": "Even posting a review needs approval—negative reviews get deleted and only good ones stay. Delivery is never on time. Either push back the promised date or ship on time. Never buying here again.",
    },
    {
        "review_id": "TRAIN_19798",
        "tag": "Logistics complaint in 5-star",
        "en": "The package arrived torn, one corner of the book was wet with black smudges on it... really disappointed in the delivery.",
    },
    {
        "review_id": "TRAIN_1",
        "tag": "Missing promotion in 5-star",
        "en": "However, this book did not include any voucher. It lacks the online learning coupon that genuine editions used to come with.",
    },
    {
        "review_id": "TRAIN_18814",
        "tag": "Mixed feedback (product + flaw)",
        "en": "Phone is decent and sealed, worked fine for one evening, except it heats up during longer use and battery drains a bit fast. Updating now; seller service is good.",
    },
    {
        "review_id": "TRAIN_39528",
        "tag": "Mixed feedback (minor defects)",
        "en": "Not bad overall, except the shell isn't black, gets glossy and collects fingerprints easily. Quality is okay, though it burns through fuel a bit fast.",
    },
    {
        "review_id": "TRAIN_53110",
        "tag": "Lexicon edge case (SnowNLP limit)",
        "en": "Saw other buyers mention broken seals—mine is intact, just slightly crooked, probably shifted during transit. Sharing for reference.",
    },
]


def main() -> None:
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    df["review_id"] = df["review_id"].astype("string")
    df["review_date"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    df["review_text"] = df["review_text"].astype("string").str.strip()
    df["review_length"] = df["review_text"].str.len()

    clean = (
        df.drop_duplicates(subset=["review_id"])
        .dropna(subset=["rating", "sentiment_score", "review_length", "review_date"])
        .query("1 <= rating <= 5 and 0 <= sentiment_score <= 1 and review_length >= 2")
        .loc[lambda d: d["review_date"] >= "2004-01-01"]
        .copy()
    )
    prim_mask = clean["split"] == "primary"
    p99 = float(clean.loc[prim_mask, "review_length"].quantile(0.99))
    clean = clean[clean["review_length"] <= p99].copy()
    clean["rating_int"] = clean["rating"].astype(int)

    prim_ref = clean[clean["split"] == "primary"]
    mu_s, sd_s = float(prim_ref["sentiment_score"].mean()), float(prim_ref["sentiment_score"].std())
    mu_l, sd_l = float(prim_ref["review_length"].mean()), float(prim_ref["review_length"].std())
    clean["sent_z"] = (clean["sentiment_score"] - mu_s) / sd_s
    clean["len_z"] = (clean["review_length"] - mu_l) / sd_l
    clean["interaction_z"] = clean["sent_z"] * clean["len_z"]

    primary = clean[clean["split"] == "primary"]
    holdout = clean[clean["split"] == "holdout"]
    feats = ["sentiment_score", "review_length", "interaction_z"]
    X_tr = sm.add_constant(primary[feats].astype(float))
    X_ho = sm.add_constant(holdout[feats].astype(float))
    rob = sm.OLS(primary["rating_int"].astype(float), X_tr).fit(cov_type="HC3")
    vifs = [float(variance_inflation_factor(X_tr.values, i)) for i in range(1, X_tr.shape[1])]
    preds = rob.predict(X_ho)
    y_ho = holdout["rating_int"].astype(float)
    rmse = float(np.sqrt(np.mean((y_ho - preds) ** 2)))
    ho_r2 = float(1.0 - np.sum((y_ho - preds) ** 2) / np.sum((y_ho - y_ho.mean()) ** 2))

    # Threshold curve from 0.05 to 0.50 in 0.01 increments
    five_p = primary[primary["rating_int"] == 5]
    five_h = holdout[holdout["rating_int"] == 5]
    thresholds = []
    for t in np.round(np.arange(0.05, 0.51, 0.01), 2):
        mp = five_p["sentiment_score"] < t
        mh = five_h["sentiment_score"] < t
        thresholds.append({
            "t": float(t),
            "primary_n": int(mp.sum()),
            "primary_pct": round(float(100.0 * mp.mean()), 2),
            "primary_len_norm": round(float(five_p.loc[~mp, "review_length"].mean()), 2),
            "primary_len_dist": round(float(five_p.loc[mp, "review_length"].mean()), 2),
            "holdout_n": int(mh.sum()),
            "holdout_pct": round(float(100.0 * mh.mean()), 2),
            "holdout_len_norm": round(float(five_h.loc[~mh, "review_length"].mean()), 2),
            "holdout_len_dist": round(float(five_h.loc[mh, "review_length"].mean()), 2),
        })

    # Star-level sentiment summary
    stars_summary = []
    for star in [1, 2, 3, 4, 5]:
        s = clean.loc[clean["rating_int"] == star, "sentiment_score"]
        stars_summary.append({
            "star": star,
            "n": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "q25": round(float(s.quantile(0.25)), 3),
            "median": round(float(s.median()), 3),
            "q75": round(float(s.quantile(0.75)), 3),
            "below_035_pct": round(float(100.0 * (s < 0.35).mean()), 2),
        })

    # Hydrate curated real examples directly from dataset
    indexed = clean.set_index("review_id")
    samples = []
    for item in CURATED_EXAMPLES:
        rid = item["review_id"]
        if rid in indexed.index:
            row = indexed.loc[rid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            samples.append({
                "review_id": rid,
                "split": str(row["split"]),
                "rating": int(row["rating_int"]),
                "sentiment": round(float(row["sentiment_score"]), 3),
                "length": int(row["review_length"]),
                "tag": item["tag"],
                "zh": str(row["review_text"]),
                "en": item["en"],
            })

    payload = {
        "meta": {
            "total_n": int(len(clean)),
            "primary_n": int(len(primary)),
            "holdout_n": int(len(holdout)),
            "five_star_primary_n": int(len(five_p)),
            "five_star_holdout_n": int(len(five_h)),
            "sent_mean": mu_s,
            "sent_std": sd_s,
            "len_mean": mu_l,
            "len_std": sd_l,
            "len_p25": float(primary["review_length"].quantile(0.25)),
            "len_p50": float(primary["review_length"].quantile(0.50)),
            "len_p75": float(primary["review_length"].quantile(0.75)),
        },
        "ols": {
            "params": {
                "const": round(float(rob.params.iloc[0]), 6),
                "sentiment_score": round(float(rob.params.iloc[1]), 6),
                "review_length": round(float(rob.params.iloc[2]), 6),
                "interaction_z": round(float(rob.params.iloc[3]), 6),
            },
            "se": [round(float(x), 4) for x in rob.bse],
            "t": [round(float(x), 2) for x in rob.tvalues],
            "vif": [None] + [round(v, 4) for v in vifs],
            "train_r2": round(float(rob.rsquared), 4),
            "holdout_r2": round(ho_r2, 4),
            "rmse": round(rmse, 4),
        },
        "thresholds": thresholds,
        "stars": stars_summary,
        "samples": samples,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {OUT_JSON} ({len(samples)} samples, {len(thresholds)} thresholds)")


if __name__ == "__main__":
    main()
